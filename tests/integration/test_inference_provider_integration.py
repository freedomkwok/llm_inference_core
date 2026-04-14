from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.project_context import ProjectContext
from llm_inference_core.providers.chatgpt_client import ChatGPTClient


class _FakeUsage:
    input_tokens = 12
    output_tokens = 5
    total_tokens = 17


class _FakeResponse:
    output_text = "integration-ok"
    usage = _FakeUsage()
    model = "gpt-integration"
    cost = None


class _FakeResponsesApi:
    async def create(self, **_: Any) -> _FakeResponse:
        return _FakeResponse()

    async def parse(self, **_: Any) -> _FakeResponse:
        return _FakeResponse()


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.responses = _FakeResponsesApi()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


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


def _write_env_file(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "OPENAI_MODEL=gpt-4.1-mini",
                "INFERENCE_PROJECT_NAME=shared-backend-a",
                "LANGFUSE_PUBLIC_KEY=pk-test",
                "LANGFUSE_SECRET_KEY=sk-test",
                "LANGFUSE_BASE_URL=http://localhost:3000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_integration_load_env_into_project_context(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    _write_env_file(env_path)

    settings = InferenceCoreSettings(_env_file=str(env_path))
    context = ProjectContext.from_settings(
        settings=settings,
        metadata={"project_stage": "integration"},
    )

    assert settings.openai_model == "gpt-4.1-mini"
    assert context.project_name == "shared-backend-a"
    assert context.langfuse_public_key == "pk-test"
    assert context.trace_metadata()["project_stage"] == "integration"


def test_integration_infer_uses_project_context_for_trace_and_logs(
    tmp_path: Path,
    caplog: Any,
) -> None:
    env_path = tmp_path / ".env"
    _write_env_file(env_path)

    settings = InferenceCoreSettings(_env_file=str(env_path))
    context = ProjectContext.from_settings(
        settings=settings,
        metadata={"project_stage": "integration"},
    )
    fake_langfuse = _FakeLangfuse()
    fake_openai_client = _FakeOpenAIClient()

    provider = ChatGPTClient(
        settings=settings,
        project_context=context,
        langfuse=fake_langfuse,
        client=fake_openai_client,
    )
    caplog.set_level(logging.INFO)

    result = asyncio.run(
        provider.infer(
            {
                "trace_name": "integration_generation",
                "system_prompt": "You are concise.",
                "inputs": [{"type": "text", "content": "hi"}],
                "model_parameters": {"temperature": 0.2},
                "metadata": {"conversation_id": "abc-123"},
            }
        )
    )

    assert result.text == "integration-ok"
    assert fake_langfuse.flush_calls == 1
    assert len(fake_langfuse.observations) == 1

    started = fake_langfuse.observations[0].start_kwargs
    started_metadata = started["metadata"]
    assert started_metadata["project_name"] == "shared-backend-a"
    assert started_metadata["project_stage"] == "integration"
    assert started_metadata["conversation_id"] == "abc-123"

    updates = fake_langfuse.observations[0].updates
    assert updates
    assert updates[-1]["usage_details"]["total"] == 17
    assert "project=shared-backend-a model usage tokens total=17" in caplog.text
