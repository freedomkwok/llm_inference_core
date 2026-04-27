from __future__ import annotations

import json
import logging
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel
from pydantic import Field

from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.conversation_store import ConversationStore
from llm_inference_core.project_context import ProjectContext
from llm_inference_core.providers.base import InferenceProvider
from llm_inference_core.providers.utils.chatgpt_utils import openai_retry
from llm_inference_core.providers.utils.inference_utils import (
    build_openai_common_input,
    extract_usage,
    normalize_model_parameters,
)

logger = logging.getLogger(__name__)


class FreeformOutput(BaseModel):
    text: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)


class ChatGPTClient(InferenceProvider):
    """OpenAI Responses API wrapper with optional Langfuse tracing."""

    def __init__(
        self,
        provider_name: str = "openai",
        langfuse: Any = None,
        settings: InferenceCoreSettings | None = None,
        project_context: ProjectContext | None = None,
        conversation_store: ConversationStore | None = None,
        client: AsyncOpenAI | None = None,
        **_: Any,
    ) -> None:
        super().__init__(
            provider_name=provider_name,
            langfuse=langfuse,
            settings=settings,
            project_context=project_context,
            conversation_store=conversation_store,
        )
        api_key = self.settings.inference_config.openai_api_key or None
        self.client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=self.settings.inference_config.openai_base_url or "https://api.openai.com/v1",
        )

    def format_request(
        self,
        payload: dict[str, Any],
    ) -> tuple[
        str,
        list[dict[str, Any]],
        type[BaseModel] | None,
        dict[str, Any],
        list[dict[str, Any]],
        str | None,
    ]:
        model_name = str(payload.get("model_name") or self.settings.inference_config.openai_model)
        model_parameters = normalize_model_parameters(payload.get("model_parameters") or {})
        raw_tools = payload.get("tools")
        tools: list[dict[str, Any]]
        if isinstance(raw_tools, list):
            tools = [item for item in raw_tools if isinstance(item, dict)]
        else:
            tools = []

        raw_output_format = payload.get("output_format")
        if raw_output_format is None:
            output_format: type[BaseModel] | None = None
        elif isinstance(raw_output_format, type) and issubclass(raw_output_format, BaseModel):
            output_format = raw_output_format
        else:
            raise TypeError("output_format must be a Pydantic BaseModel type or None.")

        raw_common_input = payload.get("common_input")
        if isinstance(raw_common_input, list):
            common_input = raw_common_input
        else:
            common_input = build_openai_common_input(
                system_prompt=payload.get("system_prompt"),
                inputs=payload.get("inputs", payload.get("inputs")),
                user_request_prompt=payload.get("user_request_prompt", payload.get("user_prompt")),
            )

        if not common_input:
            raise ValueError("No valid conversation input found for OpenAI request.")

        raw_instructions = payload.get("instructions")
        instructions = raw_instructions.strip() if isinstance(raw_instructions, str) else None
        if instructions == "":
            instructions = None

        return model_name, common_input, output_format, model_parameters, tools, instructions

    @openai_retry(logger)
    async def _run_provider_infer_with_response(
        self,
        *,
        model_name: str,
        common_input: list[dict[str, Any]],
        output_format: type[BaseModel] | None,
        model_parameters: dict[str, Any],
        tools: list[dict[str, Any]],
        instructions: str | None,
    ) -> tuple[BaseModel, Any]:
        request_kwargs: dict[str, Any] = {
            "model": model_name,
            "input": common_input,
            **model_parameters,
        }
        if instructions is not None:
            request_kwargs["instructions"] = instructions
        if tools:
            request_kwargs["tools"] = tools

        if output_format is None:
            response = await self.client.responses.create(**request_kwargs)
            parsed: BaseModel = FreeformOutput.model_validate(
                {
                    "text": response.output_text or "",
                    "tool_calls": self._extract_tool_calls(response),
                }
            )
            return parsed, response

        parse_kwargs = dict(request_kwargs)
        parse_kwargs["text_format"] = output_format
        response = await self.client.responses.parse(
            **parse_kwargs,
        )
        parsed = response.output_parsed
        if parsed is None:
            raise ValueError("OpenAI response was not parseable to requested format.")
        return parsed, response

    def _extract_usage(self, response: Any) -> dict[str, int] | None:
        return extract_usage(response)

    async def close(self) -> None:
        await self.client.close()

    @staticmethod
    def _extract_tool_calls(response: Any) -> list[dict[str, Any]]:
        output_items = getattr(response, "output", None)
        if not isinstance(output_items, list):
            return []
        tool_calls: list[dict[str, Any]] = []
        for item in output_items:
            item_type = getattr(item, "type", None)
            if item_type != "function_call":
                continue
            name = getattr(item, "name", None)
            if not isinstance(name, str) or not name:
                continue
            call_id = getattr(item, "call_id", None) or getattr(item, "id", None)
            arguments_raw = getattr(item, "arguments", None)
            arguments: dict[str, Any] = {}
            if isinstance(arguments_raw, str) and arguments_raw.strip():
                try:
                    parsed_arguments = json.loads(arguments_raw)
                except json.JSONDecodeError:
                    parsed_arguments = {}
                if isinstance(parsed_arguments, dict):
                    arguments = parsed_arguments
            elif isinstance(arguments_raw, dict):
                arguments = arguments_raw
            tool_calls.append(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": arguments,
                }
            )
        return tool_calls
