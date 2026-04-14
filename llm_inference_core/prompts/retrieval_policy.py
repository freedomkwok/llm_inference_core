from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from llm_inference_core.prompts.langfuse_label_retriever import (
    PRODUCTION_LABEL,
    build_label_fallback_candidates,
    normalize_label,
)


@dataclass(frozen=True)
class PromptLookupCandidate:
    """A single prompt lookup target and the labels to probe."""

    prompt_name: str
    label_candidates: tuple[str | None, ...]


@dataclass(frozen=True)
class PromptCacheLookupInput:
    """A normalized cache lookup alias used by the retriever cache."""

    prompt_name: str
    label: str | None
    project_id: str | None


class PromptRetrievalPolicy(ABC):
    """Policy hooks for project-specific prompt naming/path conventions."""

    def normalize_prompt_name(self, value: str) -> str:
        return str(value or "").strip().strip("/")

    def normalize_project_id(self, value: str | None) -> str | None:
        normalized = str(value or "").strip()
        return normalized or None

    @abstractmethod
    def build_local_path_candidates(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def build_remote_lookup_candidates(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[PromptLookupCandidate]:
        raise NotImplementedError

    @abstractmethod
    def build_cache_lookup_inputs(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[PromptCacheLookupInput]:
        raise NotImplementedError

    def build_project_probe_prompt_name(
        self,
        *,
        prompt_name: str,
        project_id: str | None,
    ) -> str | None:
        del prompt_name, project_id
        return None

    def build_lookup_after_project_probe(
        self,
        *,
        prompt_name: str,
        project_id: str | None,
    ) -> tuple[str, str | None]:
        return prompt_name, project_id


class DefaultPromptRetrievalPolicy(PromptRetrievalPolicy):
    """Generic policy for projects that use simple prompt naming."""

    def build_local_path_candidates(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[str]:
        del label, project_id
        normalized_name = self.normalize_prompt_name(prompt_name)
        return [normalized_name] if normalized_name else []

    def build_remote_lookup_candidates(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[PromptLookupCandidate]:
        del project_id
        normalized_name = self.normalize_prompt_name(prompt_name)
        if not normalized_name:
            return []
        labels = tuple(
            build_label_fallback_candidates(
                requested_label=label,
                default_label=PRODUCTION_LABEL,
            )
        )
        return [PromptLookupCandidate(prompt_name=normalized_name, label_candidates=labels)]

    def build_cache_lookup_inputs(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
    ) -> list[PromptCacheLookupInput]:
        normalized_name = self.normalize_prompt_name(prompt_name)
        normalized_project_id = self.normalize_project_id(project_id)
        normalized_label = normalize_label(label)
        if not normalized_name:
            return []

        cache_inputs: list[PromptCacheLookupInput] = []

        def add_input(next_name: str, next_label: str | None, next_project_id: str | None) -> None:
            candidate = PromptCacheLookupInput(
                prompt_name=next_name,
                label=next_label,
                project_id=next_project_id,
            )
            if candidate not in cache_inputs:
                cache_inputs.append(candidate)

        add_input(normalized_name, normalized_label, normalized_project_id)
        if normalized_project_id:
            for fallback_label in build_label_fallback_candidates(
                requested_label=normalized_label,
                default_label=PRODUCTION_LABEL,
            ):
                add_input(normalized_name, fallback_label, None)
        return cache_inputs
