from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_inference_core.config import InferenceCoreSettings


@dataclass(frozen=True)
class ProjectContext:
    """Per-project context for shared inference library usage."""

    project_name: str
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://localhost:3000"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_settings(
        cls,
        *,
        settings: InferenceCoreSettings,
        project_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProjectContext:
        resolved_name = (project_name or settings.inference_config.inference_project_name).strip()
        if not resolved_name:
            resolved_name = "default-project"
        return cls(
            project_name=resolved_name,
            langfuse_public_key=settings.langfuse_config.langfuse_public_key,
            langfuse_secret_key=settings.langfuse_config.langfuse_secret_key,
            langfuse_base_url=settings.langfuse_config.langfuse_base_url,
            metadata=dict(metadata or {}),
        )

    def has_langfuse_credentials(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    def build_langfuse_client(self, *, langfuse: Any | None = None) -> Any | None:
        if langfuse is not None:
            return langfuse
        if not self.has_langfuse_credentials():
            return None
        from langfuse import Langfuse

        return Langfuse(
            public_key=self.langfuse_public_key,
            secret_key=self.langfuse_secret_key,
            host=self.langfuse_base_url,
        )

    def trace_metadata(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            **dict(self.metadata),
        }


def resolve_langfuse_client(
    *,
    langfuse: Any | None,
    project_context: ProjectContext | None,
    settings: InferenceCoreSettings,
) -> Any | None:
    """Resolve client with precedence: explicit > project_context > settings."""
    if langfuse is False:
        return None
    if langfuse is not None:
        return langfuse

    if project_context is not None:
        context_client = project_context.build_langfuse_client(langfuse=langfuse)
        if context_client is not None:
            return context_client

    if settings.langfuse_config.langfuse_public_key and settings.langfuse_config.langfuse_secret_key:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_config.langfuse_public_key,
            secret_key=settings.langfuse_config.langfuse_secret_key,
            host=settings.langfuse_config.langfuse_base_url,
        )
    return None
