from __future__ import annotations

import asyncio
import json
import logging
import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from llm_inference_core.conversation_store import (
    ConversationMessage,
    ConversationStore,
    ConversationStoreType,
    InMemoryLRUConversationStore,
    ReMeConversationStore,
    ZepCloudConversationStore,
    text_message,
)
from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.observability import run_with_langfuse_trace
from llm_inference_core.project_context import (
    ProjectContext,
    resolve_langfuse_client,
)

logger = logging.getLogger(__name__)
SENSITIVE_METADATA_KEYWORDS = ("api_key", "apikey", "token", "secret", "password", "authorization")


class _ConversationRequestState(BaseModel):
    conversation_id: str
    common_input: list[ConversationMessage]
    user_message: ConversationMessage
    user_name: str | None = None
    max_history_messages: int | None = None


class InferenceProvider(ABC):
    """Base provider with shared infer/tracing/capture behavior."""

    def __init__(
        self,
        *,
        provider_name: str,
        langfuse: Any = None,
        settings: InferenceCoreSettings | None = None,
        project_context: ProjectContext | None = None,
        conversation_store: ConversationStore | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.settings = settings or InferenceCoreSettings()
        self.project_context = project_context or ProjectContext.from_settings(settings=self.settings)
        self.langfuse = resolve_langfuse_client(
            langfuse=langfuse,
            project_context=self.project_context,
            settings=self.settings,
        )
        self.conversation_store = conversation_store or self._build_conversation_store_from_settings()

    @abstractmethod
    def format_request(
        self,
        payload: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]], type[BaseModel] | None, dict[str, Any], list[dict[str, Any]]]:
        """Normalize provider input to model, messages, format, and params."""

    @abstractmethod
    async def _run_provider_infer_with_response(
        self,
        *,
        model_name: str,
        common_input: list[dict[str, Any]],
        output_format: type[BaseModel] | None,
        model_parameters: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> tuple[BaseModel, Any]:
        """Run provider inference and return (parsed_output, provider_response)."""

    async def infer(self, payload: dict[str, Any]) -> BaseModel:
        prepared_payload, conversation_state = self._prepare_payload_for_conversation(payload)
        model_name, common_input, output_format, model_parameters, tools = self.format_request(prepared_payload)
        trace_input = self._build_generation_trace_input(
            common_input=common_input,
            tools=tools,
            model_name=model_name,
            model_parameters=model_parameters,
        )
        resolved_trace_name = str(payload.get("trace_name") or "generation")
        langfuse_type = str(payload.get("langfuse_type") or "generation")
        trace_id = self._normalize_optional_str(payload.get("trace_id"))
        parent_span_id = self._normalize_optional_str(
            payload.get("parent_span_id") or payload.get("parent_observation_id")
        )
        incoming_metadata_raw = payload.get("metadata")
        incoming_metadata = incoming_metadata_raw if isinstance(incoming_metadata_raw, dict) else {}
        sanitized_request_metadata = self._sanitize_metadata(incoming_metadata)
        metadata = {
            "provider_name": self.provider_name,
            "model_parameters": model_parameters,
            **sanitized_request_metadata,
        }
        if self.project_context is not None:
            metadata.update(self.project_context.trace_metadata())
        metadata = self._sanitize_metadata({k: v for k, v in metadata.items() if v not in (None, "")})

        def _on_trace_success(run_result: Any, observation: Any) -> None:
            parsed, response = run_result
            observation.update(output=self._build_generation_trace_output(parsed))
            usage = self._extract_usage(response)
            if usage:
                observation.update(usage_details=usage)
                
            self._log_generation_success(
                usage=usage,
                request_metadata=sanitized_request_metadata,
                model_name=model_name,
            )
        
        result = await run_with_langfuse_trace(
            langfuse=self.langfuse,
            langfuse_type=langfuse_type,
            trace_name=resolved_trace_name,
            trace_input=trace_input,
            runner=lambda: self._run_provider_infer_with_response(
                model_name=model_name,
                common_input=common_input,
                output_format=output_format,
                model_parameters=model_parameters,
                tools=tools,
            ),
            metadata=metadata,
            model_name=model_name,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            on_success=_on_trace_success,
        )

        parsed, _ = result
        if conversation_state is not None:
            self._persist_conversation_state(conversation_state=conversation_state, parsed_output=parsed)
            
        return parsed

    def _build_generation_trace_input(
        self,
        *,
        common_input: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model_name: str,
        model_parameters: dict[str, Any],
    ) -> dict[str, Any]:
        trace_payload: dict[str, Any] = {
            "input": common_input,
            "model": model_name,
        }
        if model_parameters:
            trace_payload["model_parameters"] = self._sanitize_metadata(dict(model_parameters))
        if tools:
            trace_payload["tools"] = self._build_generation_trace_tools(tools)
        return trace_payload

    @staticmethod
    def _build_generation_trace_tools(tools: list[dict[str, Any]]) -> list[dict[str, str]]:
        trace_tools: list[dict[str, str]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            raw_name = tool.get("name")
            if not isinstance(raw_name, str):
                continue
            name = raw_name.strip()
            if not name:
                continue
            trace_tool: dict[str, str] = {"name": name}
            raw_type = tool.get("type")
            if isinstance(raw_type, str) and raw_type.strip():
                trace_tool["type"] = raw_type.strip()
            trace_tools.append(trace_tool)
        return trace_tools

    @staticmethod
    def _build_generation_trace_output(parsed: BaseModel) -> dict[str, Any]:
        payload = parsed.model_dump(mode="json")
        if not isinstance(payload, dict):
            return {"value": str(payload)}

        trace_output: dict[str, Any] = {}
        text = payload.get("text")
        if isinstance(text, str):
            trace_output["text"] = text

        raw_tool_calls = payload.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            compact_tool_calls: list[dict[str, str]] = []
            for item in raw_tool_calls:
                if not isinstance(item, dict):
                    continue
                raw_name = item.get("name")
                if not isinstance(raw_name, str):
                    continue
                name = raw_name.strip()
                if not name:
                    continue
                compact_item: dict[str, str] = {"name": name}
                raw_id = item.get("id")
                if isinstance(raw_id, str) and raw_id.strip():
                    compact_item["id"] = raw_id.strip()
                compact_tool_calls.append(compact_item)
            if compact_tool_calls:
                trace_output["tool_calls"] = compact_tool_calls

        if trace_output:
            return trace_output
        return payload

    def _extract_usage(self, response: Any) -> dict[str, int] | None:
        del response
        return None

    def _log_generation_success(
        self,
        *,
        usage: dict[str, int] | None,
        request_metadata: dict[str, Any],
        model_name: str,
    ) -> None:
        total_tokens = usage.get("total") if usage else None
        project_name = (
            self.project_context.project_name if self.project_context is not None else "unknown-project"
        )
        logger.info(
            "project=%s model usage tokens total=%s input=%s output=%s",
            project_name,
            total_tokens if total_tokens is not None else "(unknown)",
            usage.get("input") if usage else "(unknown)",
            usage.get("output") if usage else "(unknown)",
        )
        logger.debug(
            "generation debug project=%s conversation_id=%s model=%s",
            project_name,
            request_metadata.get("conversation_id", "(none)"),
            model_name,
        )

    async def _capture_conversation_example(
        self,
        *,
        trace_name: str,
        model_name: str,
        common_input: list[dict[str, Any]],
        common_output: dict[str, Any] | None,
        model_parameters: dict[str, Any],
        output_format: type[BaseModel] | None,
        target_path: Path,
    ) -> None:
        payload: dict[str, Any] = {
            "captured_at": datetime.now(UTC).isoformat(),
            "trace_name": trace_name,
            "model_name": model_name,
            "model_parameters": model_parameters,
            "common_input": common_input,
        }
        if common_output is not None:
            payload["common_output"] = common_output
        if output_format is not None:
            payload["output_format"] = output_format.__name__
        try:
            await asyncio.to_thread(self._write_capture_file, target_path=target_path, payload=payload)
        except Exception as exc:
            logger.warning("failed to write conversation capture example: %s", str(exc))
            return
        logger.info("saved conversation capture example to %s", str(target_path))

    @staticmethod
    def _serialize_capture_output(output: Any) -> dict[str, Any]:
        if isinstance(output, BaseModel):
            return output.model_dump(mode="json")
        if isinstance(output, dict):
            return output
        return {"value": str(output)}

    def _build_capture_target_path(
        self,
        *,
        trace_name: str,
        capture_root_override: str | None = None,
    ) -> Path:
        capture_root = capture_root_override or self.settings.log_config.capture_conversation_examples_path
        root = Path(capture_root)
        safe_trace_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", trace_name).strip("._") or "generation"
        filename = f"{safe_trace_name}_{uuid4().hex}.json"
        return root / filename

    @staticmethod
    def _write_capture_file(*, target_path: Path, payload: dict[str, Any]) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)

    @staticmethod
    def _sanitize_metadata(data: dict[str, Any]) -> dict[str, Any]:
        def sanitize_value(key: str, value: Any) -> Any:
            lowered_key = key.lower()
            if any(keyword in lowered_key for keyword in SENSITIVE_METADATA_KEYWORDS):
                return "[REDACTED]"
            if isinstance(value, dict):
                return {str(k): sanitize_value(str(k), v) for k, v in value.items()}
            if isinstance(value, list):
                return [sanitize_value("", item) for item in value]
            if isinstance(value, tuple):
                return [sanitize_value("", item) for item in value]
            return value

        return {str(k): sanitize_value(str(k), v) for k, v in data.items()}

    @staticmethod
    def _normalize_optional_str(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        return stripped or None

    @staticmethod
    def _normalize_optional_positive_int(value: Any) -> int | None:
        if value is None:
            return None
        if not isinstance(value, int) or value <= 0:
            raise ValueError("max_history_messages must be a positive integer when provided.")
        return value

    def _prepare_payload_for_conversation(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], _ConversationRequestState | None]:
        conversation_id = self._normalize_optional_str(payload.get("conversation_id"))
        if conversation_id is None:
            return payload, None

        user_message = self._normalize_optional_str(payload.get("user_message"))
        if user_message is None:
            raise ValueError("user_message is required when conversation_id is provided.")

        max_history_messages = self._normalize_optional_positive_int(payload.get("max_history_messages"))

        if bool(payload.get("reset_conversation")):
            self.conversation_store.reset(conversation_id)

        history = self.conversation_store.get_messages(conversation_id)
        working_input = self._build_conversation_input(
            history=history,
            system_prompt=payload.get("system_prompt"),
            user_message=user_message,
            max_history_messages=max_history_messages,
        )

        user_name = self._normalize_optional_str(payload.get("user_name"))
        prepared_payload = dict(payload)
        prepared_payload["common_input"] = working_input
        return (
            prepared_payload,
            _ConversationRequestState(
                conversation_id=conversation_id,
                common_input=working_input,
                user_message=text_message(role="user", text=user_message),
                user_name=user_name,
                max_history_messages=max_history_messages,
            ),
        )

    def _build_conversation_input(
        self,
        *,
        history: list[ConversationMessage],
        system_prompt: Any,
        user_message: str,
        max_history_messages: int | None,
    ) -> list[ConversationMessage]:
        working_input: list[ConversationMessage] = [
            {
                "role": message["role"],
                "content": [dict(content_item) for content_item in message.get("content", [])],
            }
            for message in history
        ]

        if isinstance(system_prompt, str) and system_prompt.strip():
            system_message = text_message(role="system", text=system_prompt)
            if working_input and working_input[0]["role"] == "system":
                working_input[0] = system_message
            else:
                working_input.insert(0, system_message)

        working_input.append(text_message(role="user", text=user_message))
        if max_history_messages is None:
            return working_input
        return self._cap_messages(working_input, max_history_messages)

    def _persist_conversation_state(
        self,
        *,
        conversation_state: _ConversationRequestState,
        parsed_output: BaseModel,
    ) -> None:
        assistant_text = self._extract_assistant_text(parsed_output)
        assistant_message = text_message(role="assistant", text=assistant_text)
        self.conversation_store.append_turn(
            conversation_id=conversation_state.conversation_id,
            user_message=conversation_state.user_message,
            assistant_message=assistant_message,
            user_name=conversation_state.user_name,
            max_messages=conversation_state.max_history_messages,
        )

    @staticmethod
    def _extract_assistant_text(parsed_output: BaseModel) -> str:
        direct_text = getattr(parsed_output, "text", None)
        if isinstance(direct_text, str) and direct_text.strip():
            return direct_text.strip()

        dumped = parsed_output.model_dump(mode="json")
        if isinstance(dumped, dict):
            dict_text = dumped.get("text")
            if isinstance(dict_text, str) and dict_text.strip():
                return dict_text.strip()
        return json.dumps(dumped, ensure_ascii=True, separators=(",", ":"))

    @staticmethod
    def _cap_messages(messages: list[ConversationMessage], limit: int) -> list[ConversationMessage]:
        if len(messages) <= limit:
            return messages
        has_system = bool(messages) and messages[0].get("role") == "system"
        if not has_system:
            return messages[-limit:]
        if limit <= 1:
            return [messages[0]]
        return [messages[0], *messages[-(limit - 1) :]]

    def _build_conversation_store_from_settings(self) -> ConversationStore:
        store_config = self.settings.conversation_store_config
        if store_config.type == ConversationStoreType.LRU:
            return InMemoryLRUConversationStore(
                max_conversations=store_config.max_conversations,
                max_messages_per_conversation=store_config.max_messages_per_conversation,
            )
        if store_config.type == ConversationStoreType.ZEP_CLOUD:
            return ZepCloudConversationStore(
                api_key=store_config.api_key,
                thread_id=store_config.thread_id,
                structure=store_config.zep_structure,
            )
        if store_config.type == ConversationStoreType.REME:
            return ReMeConversationStore(
                structure=store_config.reme_structure,
                max_conversations=store_config.max_conversations,
                max_messages_per_conversation=store_config.max_messages_per_conversation,
            )
        raise ValueError(f"Unsupported conversation_store_type: {store_config.type!r}")

    async def close(self) -> None:
        """Close provider resources when needed."""
