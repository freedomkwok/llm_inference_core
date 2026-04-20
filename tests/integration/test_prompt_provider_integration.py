from __future__ import annotations

from pathlib import Path
from typing import Any

from llm_inference_core.config import InferenceCoreSettings, PromptLabelConfig
from llm_inference_core.project_context import ProjectContext
from llm_inference_core.prompts.prompt_provider import (
    FallbackPromptProvider,
    LangfusePromptProvider,
    invalidate_langfuse_prompt_cache,
    make_prompt_provider,
)
from llm_inference_core.prompts.retrieval_policy import (
    DefaultPromptRetrievalPolicy,
    PromptCacheLookupInput,
    PromptLookupCandidate,
)


class _FakePrompt:
    def __init__(self, content: str) -> None:
        self._content = content
        self.id = "prompt-id"
        self.labels = ["production"]
        self.version = 1

    def compile(self, **_: Any) -> str:
        return self._content


class _FakeLangfuseClient:
    def __init__(self, responses: dict[tuple[str, str | None], str]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str | None, int | None]] = []

    def get_prompt(
        self,
        name: str,
        *,
        version: int | None = None,
        label: str | None = None,
    ) -> _FakePrompt:
        self.calls.append((name, label, version))
        key = (name, label)
        if key not in self.responses:
            raise RuntimeError("prompt not found")
        return _FakePrompt(self.responses[key])


class _ProjectScopedPolicy(DefaultPromptRetrievalPolicy):
    def build_remote_lookup_candidates(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[PromptLookupCandidate]:
        normalized_name = self.normalize_prompt_name(prompt_name)
        if not normalized_name:
            return []

        labels = (label, "production", None)
        candidates: list[PromptLookupCandidate] = []
        if project_id:
            candidates.append(
                PromptLookupCandidate(
                    prompt_name=f"{project_id}/{normalized_name}",
                    label_candidates=labels,
                )
            )
        candidates.append(
            PromptLookupCandidate(
                prompt_name=normalized_name,
                label_candidates=labels,
            )
        )
        return candidates

    def build_cache_lookup_inputs(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[PromptCacheLookupInput]:
        normalized_name = self.normalize_prompt_name(prompt_name)
        normalized_project_id = self.normalize_project_id(project_id)
        cache_inputs = super().build_cache_lookup_inputs(
            prompt_name=normalized_name,
            label=label,
            project_id=normalized_project_id,
        )
        if normalized_project_id:
            cache_inputs.append(
                PromptCacheLookupInput(
                    prompt_name=f"{normalized_project_id}/{normalized_name}",
                    label=label,
                    project_id=normalized_project_id,
                )
            )
        return cache_inputs

    def build_project_probe_prompt_name(
        self,
        *,
        prompt_name: str,
        project_id: str | None,
    ) -> str | None:
        normalized_project_id = self.normalize_project_id(project_id)
        if not normalized_project_id:
            return None
        return f"{normalized_project_id}/{self.normalize_prompt_name(prompt_name)}"

    def build_lookup_after_project_probe(
        self,
        *,
        prompt_name: str,
        project_id: str | None,
    ) -> tuple[str, str | None]:
        del project_id
        return self.normalize_prompt_name(prompt_name), None


def test_langfuse_provider_project_scope_falls_back_to_global() -> None:
    client = _FakeLangfuseClient(
        {
            ("ontology_section/labels/ENTITY_EXAMPLES_IN_SYSTEM_PROMPT", "production"): "resolved",
        }
    )
    settings = InferenceCoreSettings(
        prompt_label_config=PromptLabelConfig(
            prompt_backend="langfuse",
            prompt_label="medical",
            prompt_cache_ttl_seconds=0,
        ),
    )
    context = ProjectContext(
        project_name="demo-project",
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
        langfuse_base_url="http://localhost:3000",
    )
    provider = LangfusePromptProvider(
        client=client,
        settings=settings,
        project_context=context,
        policy=_ProjectScopedPolicy(),
    )

    value = provider.get(
        "ontology_section/labels/ENTITY_EXAMPLES_IN_SYSTEM_PROMPT",
        label="medical",
    )

    assert value == "resolved"
    assert any(call_name.startswith("demo-project/") for call_name, _, _ in client.calls)
    assert (
        "ontology_section/labels/ENTITY_EXAMPLES_IN_SYSTEM_PROMPT",
        "production",
        None,
    ) in client.calls


def test_make_prompt_provider_uses_file_fallback_when_langfuse_misses(tmp_path: Path) -> None:
    (tmp_path / "my_prompt").write_text("local-fallback", encoding="utf-8")

    settings = InferenceCoreSettings(
        prompt_label_config=PromptLabelConfig(
            prompt_backend="langfuse",
            prompt_base_dir=str(tmp_path),
            prompt_label="production",
            prompt_cache_ttl_seconds=0,
        ),
    )
    context = ProjectContext(
        project_name="demo-project",
        langfuse_public_key="pk",
        langfuse_secret_key="sk",
        langfuse_base_url="http://localhost:3000",
    )
    provider = make_prompt_provider(
        client=_FakeLangfuseClient({}),
        settings=settings,
        project_context=context,
    )

    assert isinstance(provider, FallbackPromptProvider)
    assert provider.get("my_prompt") == "local-fallback"


def test_invalidate_langfuse_prompt_cache_returns_count() -> None:
    removed = invalidate_langfuse_prompt_cache()
    assert isinstance(removed, int)
    assert removed >= 0
