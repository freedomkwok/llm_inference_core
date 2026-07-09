from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel

from llm_inference_core.providers.base import InferenceProvider


class _FakeParsedOutput(BaseModel):
    text: str


class _FakeParsedToolCallOutput(BaseModel):
    text: str = ""
    tool_calls: list[dict[str, Any]]


class _FakeObservation:
    def __init__(self, *, start_kwargs: dict[str, Any]) -> None:
        self.start_kwargs = start_kwargs
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _FakeObservationCtx:
    def __init__(self, observation: _FakeObservation) -> None:
        self.observation = observation

    def __enter__(self) -> _FakeObservation:
        return self.observation

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _FakeLangfuse:
    def __init__(self) -> None:
        self.observations: list[_FakeObservation] = []
        self.flush_calls = 0

    def start_as_current_observation(self, **kwargs: Any) -> _FakeObservationCtx:
        observation = _FakeObservation(start_kwargs=kwargs)
        self.observations.append(observation)
        return _FakeObservationCtx(observation)

    def flush(self) -> None:
        self.flush_calls += 1


class _TracePayloadProvider(InferenceProvider):
    def __init__(self, *, langfuse: Any = None, parsed_output: BaseModel | None = None) -> None:
        super().__init__(provider_name="fake", langfuse=langfuse)
        self.calls: list[dict[str, Any]] = []
        self.parsed_output = parsed_output or _FakeParsedOutput(text="ok")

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
        return (
            str(payload.get("model_name") or "gpt-test"),
            list(payload.get("common_input") or []),
            None,
            dict(payload.get("model_parameters") or {}),
            [item for item in payload.get("tools", []) if isinstance(item, dict)],
            payload.get("instructions") if isinstance(payload.get("instructions"), str) else None,
        )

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
        self.calls.append(
            {
                "model_name": model_name,
                "common_input": common_input,
                "output_format": output_format,
                "model_parameters": model_parameters,
                "tools": tools,
                "instructions": instructions,
            }
        )
        return self.parsed_output, object()


def test_infer_trace_input_records_compact_tools_with_sanitization() -> None:
    fake_langfuse = _FakeLangfuse()
    provider = _TracePayloadProvider(langfuse=fake_langfuse)
    payload = {
        "trace_name": "generation_with_tools",
        "trace_id": "trace-123",
        "parent_span_id": "span-123",
        "instructions": "Classify the request before tool usage.",
        "model_name": "gpt-5.4",
        "common_input": [{"role": "user", "content": [{"type": "input_text", "text": "route this"}]}],
        "model_parameters": {"temperature": 0.2, "api_key": "super-secret"},
        "tools": [
            {
                "type": "function",
                "name": "search_nodes",
                "description": "Search skill nodes by semantic intent",
                "metadata": {"authorization": "Bearer secret-token"},
            }
        ],
    }

    result = asyncio.run(provider.infer(payload))

    assert result.text == "ok"
    assert len(fake_langfuse.observations) == 1
    started = fake_langfuse.observations[0].start_kwargs
    assert started["input"] == payload["common_input"]
    assert started["metadata"]["model_name"] == "gpt-5.4"
    assert started["metadata"]["model_parameters"]["temperature"] == 0.2
    assert started["metadata"]["model_parameters"]["api_key"] == "[REDACTED]"
    assert started["metadata"]["tools"][0]["name"] == "search_nodes"
    assert started["metadata"]["tools"][0]["type"] == "function"
    assert "description" not in started["metadata"]["tools"][0]
    assert "metadata" not in started["metadata"]["tools"][0]
    assert started["trace_context"] == {"trace_id": "trace-123", "parent_span_id": "span-123"}
    updates = fake_langfuse.observations[0].updates
    assert updates[0]["output"] == {"text": "ok"}

    assert len(provider.calls) == 1
    runtime_call = provider.calls[0]
    assert runtime_call["model_parameters"]["api_key"] == "super-secret"
    assert runtime_call["tools"][0]["metadata"]["authorization"] == "Bearer secret-token"
    assert runtime_call["instructions"] == "Classify the request before tool usage."


def test_infer_trace_output_keeps_tool_call_arguments() -> None:
    fake_langfuse = _FakeLangfuse()
    provider = _TracePayloadProvider(
        langfuse=fake_langfuse,
        parsed_output=_FakeParsedToolCallOutput(
            text="",
            tool_calls=[
                {
                    "id": "call_123",
                    "name": "search_nodes",
                    "arguments": {"query": "payments"},
                }
            ],
        ),
    )
    payload = {
        "trace_name": "generation_tool_call_status",
        "model_name": "gpt-5.4",
        "common_input": [{"role": "user", "content": [{"type": "input_text", "text": "route this"}]}],
        "tools": [
            {"type": "function", "name": "search_nodes", "parameters": {"type": "object"}},
            {"type": "function", "name": "search_edges", "parameters": {"type": "object"}},
        ],
    }

    asyncio.run(provider.infer(payload))

    updates = fake_langfuse.observations[0].updates
    assert updates[0]["output"]["tool_calls"] == [
        {"name": "search_nodes", "id": "call_123", "arguments": {"query": "payments"}}
    ]
    assert updates[0]["output"]["text"] == ""


def test_infer_trace_input_uses_langfuse_input_override_when_provided() -> None:
    fake_langfuse = _FakeLangfuse()
    provider = _TracePayloadProvider(langfuse=fake_langfuse)
    compact_evidence = {
        "current": {"spend": "$10.00", "hourly_traffic": '{"hour":"09:00:00","spend":"$1.00"}'},
        "last_7_days": {"rows": '{"report_date":"2026-07-01","spend":"$5.00"}'},
        "peer_adsets": '{"adset_id":"654","spend":"$8.00"}',
    }
    payload = {
        "trace_name": "generation_with_override",
        "model_name": "gpt-5.4",
        "common_input": [{"role": "user", "content": [{"type": "input_text", "text": "full pretty prompt"}]}],
        "langfuse_input": compact_evidence,
    }

    asyncio.run(provider.infer(payload))

    started = fake_langfuse.observations[0].start_kwargs
    assert started["input"] == compact_evidence
    assert started["input"] != payload["common_input"]


def test_infer_trace_input_omits_tools_when_not_provided() -> None:
    fake_langfuse = _FakeLangfuse()
    provider = _TracePayloadProvider(langfuse=fake_langfuse)
    payload = {
        "trace_name": "generation_no_tools",
        "model_name": "gpt-4.1-mini",
        "common_input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
        "model_parameters": {"temperature": 0.1},
    }

    asyncio.run(provider.infer(payload))

    started = fake_langfuse.observations[0].start_kwargs
    assert started["input"] == payload["common_input"]
    assert started["metadata"]["model_name"] == "gpt-4.1-mini"
    assert started["metadata"]["model_parameters"]["temperature"] == 0.1
    assert "tools" not in started["metadata"]
