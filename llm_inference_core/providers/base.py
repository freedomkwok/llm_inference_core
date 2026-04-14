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

from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.observability import run_with_langfuse_trace
from llm_inference_core.project_context import (
    ProjectContext,
    resolve_langfuse_client,
)

logger = logging.getLogger(__name__)
SENSITIVE_METADATA_KEYWORDS = ("api_key", "apikey", "token", "secret", "password", "authorization")


class InferenceProvider(ABC):
    """Base provider with shared infer/tracing/capture behavior."""

    def __init__(
        self,
        *,
        provider_name: str,
        langfuse: Any = None,
        settings: InferenceCoreSettings | None = None,
        project_context: ProjectContext | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.settings = settings or InferenceCoreSettings()
        self.project_context = project_context or ProjectContext.from_settings(settings=self.settings)
        self.langfuse = resolve_langfuse_client(
            langfuse=langfuse,
            project_context=self.project_context,
            settings=self.settings,
        )

    @abstractmethod
    def format_request(
        self,
        payload: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]], type[BaseModel] | None, dict[str, Any]]:
        """Normalize provider input to model, messages, format, and params."""

    @abstractmethod
    async def _run_provider_infer_with_response(
        self,
        *,
        model_name: str,
        common_input: list[dict[str, Any]],
        output_format: type[BaseModel] | None,
        model_parameters: dict[str, Any],
    ) -> tuple[BaseModel, Any]:
        """Run provider inference and return (parsed_output, provider_response)."""

    async def infer(self, payload: dict[str, Any]) -> BaseModel:
        model_name, common_input, output_format, model_parameters = self.format_request(payload)
        resolved_trace_name = str(payload.get("trace_name") or "generation")
        langfuse_type = str(payload.get("langfuse_type") or "generation")
        trace_id = self._normalize_optional_str(payload.get("trace_id"))
        parent_span_id = self._normalize_optional_str(
            payload.get("parent_span_id") or payload.get("parent_observation_id")
        )
        capture_examples_enabled = bool(
            payload.get("capture_examples", self.settings.example_capture_inputs)
        )
        capture_root_override = payload.get("capture_conversation_examples_path")
        capture_target_path: Path | None = None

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

        if capture_examples_enabled:
            capture_target_path = self._build_capture_target_path(
                trace_name=resolved_trace_name,
                capture_root_override=capture_root_override,
            )
            await self._capture_conversation_example(
                trace_name=resolved_trace_name,
                model_name=model_name,
                common_input=common_input,
                common_output=None,
                model_parameters=model_parameters,
                output_format=output_format,
                target_path=capture_target_path,
            )

        def _on_trace_success(run_result: Any, observation: Any) -> None:
            parsed, response = run_result
            observation.update(output=parsed.model_dump(mode="json"))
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
            trace_input=common_input,
            runner=lambda: self._run_provider_infer_with_response(
                model_name=model_name,
                common_input=common_input,
                output_format=output_format,
                model_parameters=model_parameters,
            ),
            metadata=metadata,
            model_name=model_name,
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            on_success=_on_trace_success,
        )

        parsed, _ = result
        if capture_examples_enabled and capture_target_path is not None:
            await self._capture_conversation_example(
                trace_name=resolved_trace_name,
                model_name=model_name,
                common_input=common_input,
                common_output=self._serialize_capture_output(parsed),
                model_parameters=model_parameters,
                output_format=output_format,
                target_path=capture_target_path,
            )
        return parsed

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
        capture_root = capture_root_override or self.settings.capture_conversation_examples_path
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

    async def close(self) -> None:
        """Close provider resources when needed."""
