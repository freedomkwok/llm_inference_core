from __future__ import annotations

import logging
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.project_context import ProjectContext, resolve_langfuse_client
from llm_inference_core.prompts.langfuse_label_retriever import (
    PRODUCTION_LABEL,
    build_label_fallback_candidates,
    normalize_label,
)
from llm_inference_core.prompts.langfuse_prompt_retriever import (
    LangfusePromptRetriever,
    invalidate_langfuse_prompt_cache,
)
from llm_inference_core.prompts.retrieval_policy import (
    DefaultPromptRetrievalPolicy,
    PromptRetrievalPolicy,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _default_settings() -> InferenceCoreSettings:
    return InferenceCoreSettings()


def _resolve_settings(settings: InferenceCoreSettings | None) -> InferenceCoreSettings:
    return settings or _default_settings()


def _normalize_backend(value: str | None) -> str:
    return (value or "file").strip().lower()


def _normalize_project_id(value: str | None) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def is_prompt_versioning(*, settings: InferenceCoreSettings | None = None) -> bool:
    resolved_settings = _resolve_settings(settings)
    backend = _normalize_backend(resolved_settings.prompt_label_config.prompt_backend)
    return backend in {"langfuse", "lanfuse"}


@dataclass(frozen=True)
class PromptFetchResult:
    content: str
    name: str
    source: str
    label: str | None = None
    version: int | None = None
    prompt_id: str | None = None


class PromptProvider(ABC):
    @abstractmethod
    def get(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> str:
        raise NotImplementedError

    def get_with_meta(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> PromptFetchResult:
        return PromptFetchResult(
            content=self.get(name, label=label, project_id=project_id, version=version, **vars),
            name=name,
            source="provider",
            label=label,
            version=version,
            prompt_id=None,
        )


_PROMPT_PROVIDER_CACHE: dict[tuple[str, str, int | None, int, int | None, int], PromptProvider] = {}
_PROMPT_PROVIDER_CACHE_LOCK = threading.RLock()


class FilePromptProvider(PromptProvider):
    def __init__(
        self,
        prompt_dir: Path | str,
        *,
        policy: PromptRetrievalPolicy | None = None,
    ) -> None:
        self.prompt_dir = Path(prompt_dir)
        self.policy = policy or DefaultPromptRetrievalPolicy()

    @lru_cache(maxsize=256)
    def _load_raw_by_path(self, relative_path: str) -> str:
        path = self.prompt_dir / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path.as_posix()}")
        return path.read_text(encoding="utf-8")

    def get(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> str:
        del version
        last_exc: FileNotFoundError | None = None
        normalized_name = self.policy.normalize_prompt_name(name)
        normalized_project_id = self.policy.normalize_project_id(project_id)
        normalized_label = normalize_label(label)
        for relative_path in self.policy.build_local_path_candidates(
            prompt_name=normalized_name,
            label=normalized_label,
            project_id=normalized_project_id,
        ):
            try:
                template = self._load_raw_by_path(relative_path)
                return self._render_template(template, vars)
            except FileNotFoundError as exc:
                last_exc = exc
                continue

        if last_exc is not None:
            raise last_exc
        raise FileNotFoundError(f"Prompt template not found: {name}")

    def get_with_meta(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> PromptFetchResult:
        rendered = self.get(
            name,
            label=label,
            project_id=project_id,
            version=version,
            **vars,
        )
        return PromptFetchResult(
            content=rendered,
            name=name,
            source="file",
            label=normalize_label(label),
            version=version,
            prompt_id=None,
        )

    @staticmethod
    def _render_template(template: str, vars: dict[str, Any]) -> str:
        rendered = template
        for key, value in vars.items():
            rendered = rendered.replace(f"{{{{{key}}}}}", str(value))
        return rendered


class LangfusePromptProvider(PromptProvider):
    def __init__(
        self,
        client: Any | None = None,
        *,
        settings: InferenceCoreSettings | None = None,
        project_context: ProjectContext | None = None,
        policy: PromptRetrievalPolicy | None = None,
    ) -> None:
        self.settings = _resolve_settings(settings)
        self.project_context = project_context or ProjectContext.from_settings(settings=self.settings)
        self.policy = policy or DefaultPromptRetrievalPolicy()
        self._configured = True

        if client is None:
            client = resolve_langfuse_client(
                langfuse=None,
                project_context=self.project_context,
                settings=self.settings,
            )

        if client is None:
            public_key = os.getenv("LANGFUSE_PUBLIC_KEY", self.settings.langfuse_config.langfuse_public_key)
            secret_key = os.getenv("LANGFUSE_SECRET_KEY", self.settings.langfuse_config.langfuse_secret_key)
            host = os.getenv("LANGFUSE_BASE_URL", self.settings.langfuse_config.langfuse_base_url)
            parsed = urlparse(host or "")
            has_valid_host = bool(parsed.scheme in {"http", "https"} and parsed.netloc)
            self._configured = bool(public_key and secret_key and has_valid_host)
            if not self._configured:
                self.client = None
                self.retriever = None
                return

            from langfuse import Langfuse

            client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
            )

        self.client = client
        self.retriever = LangfusePromptRetriever(
            client=self.client,
            logger=logger,
            policy=self.policy,
        )

    def _effective_project_id(self, project_id: str | None) -> str | None:
        return self.policy.normalize_project_id(project_id) or self.policy.normalize_project_id(
            self.project_context.project_name
        )

    def get(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> str:
        if not self._configured or self.client is None or self.retriever is None:
            raise RuntimeError("Langfuse prompt provider is not configured")

        cache_ttl_seconds = int(self.settings.prompt_label_config.prompt_cache_ttl_seconds)
        project_miss_ttl_seconds = int(
            getattr(self.settings.prompt_label_config, "prompt_project_miss_ttl_seconds", 1800)
        )
        effective_label = normalize_label(label or self.settings.prompt_label_config.prompt_label)
        effective_project_id = self._effective_project_id(project_id)
        return self.retriever.get(
            name=name,
            label=effective_label,
            project_id=effective_project_id,
            version=version,
            vars=vars,
            cache_ttl_seconds=cache_ttl_seconds,
            project_miss_ttl_seconds=project_miss_ttl_seconds,
        )

    def get_with_meta(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> PromptFetchResult:
        prompt_name = name.replace(".md", "").strip("/")
        effective_label = normalize_label(label or self.settings.prompt_label_config.prompt_label)
        content = self.get(
            name,
            label=label,
            project_id=project_id,
            version=version,
            **vars,
        )
        prompt_id: str | None = None
        resolved_label: str | None = effective_label
        resolved_version: int | None = version
        try:
            prompt = self.client.get_prompt(
                prompt_name,
                version=version,
                label=effective_label,
            )
            prompt_id = _safe_str(getattr(prompt, "id", None))
            prompt_labels = getattr(prompt, "labels", None)
            if isinstance(prompt_labels, list):
                for candidate in prompt_labels:
                    if isinstance(candidate, str) and candidate:
                        resolved_label = candidate
                        break
            prompt_version = getattr(prompt, "version", None)
            if isinstance(prompt_version, int):
                resolved_version = prompt_version
            elif isinstance(prompt_version, str) and prompt_version.isdigit():
                resolved_version = int(prompt_version)
        except Exception:
            pass
        return PromptFetchResult(
            content=content,
            name=prompt_name,
            source="langfuse",
            label=resolved_label,
            version=resolved_version,
            prompt_id=prompt_id,
        )


class FallbackPromptProvider(PromptProvider):
    def __init__(self, primary: PromptProvider, fallback: PromptProvider) -> None:
        self.primary = primary
        self.fallback = fallback

    @staticmethod
    def _is_invalid_prompt_result(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            normalized = value.strip().lower()
            return normalized in {"", "none"}
        return False

    def get(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> str:
        return self.get_with_meta(
            name,
            label=label,
            project_id=project_id,
            version=version,
            **vars,
        ).content

    def get_with_meta(
        self,
        name: str,
        *,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        **vars: Any,
    ) -> PromptFetchResult:
        requested_label = normalize_label(label)
        primary_settings = getattr(self.primary, "settings", None)
        default_label = PRODUCTION_LABEL
        if primary_settings is not None and hasattr(primary_settings, "prompt_label_config"):
            default_label = normalize_label(
                getattr(primary_settings.prompt_label_config, "prompt_label", PRODUCTION_LABEL)
            )
        label_candidates = build_label_fallback_candidates(
            requested_label=requested_label,
            default_label=default_label,
        )

        last_exc: Exception | None = None
        for candidate in label_candidates:
            try:
                result = self.primary.get_with_meta(
                    name,
                    label=candidate,
                    project_id=project_id,
                    version=version,
                    **vars,
                )
                if self._is_invalid_prompt_result(result.content):
                    raise RuntimeError(
                        f"Primary prompt provider returned empty content for '{name}'"
                    )
                return result
            except Exception as exc:
                last_exc = exc
                continue

        logger.warning(
            "Primary prompt provider failed for '%s' (labels=%s), fallback to local file: %s",
            name,
            ",".join(str(item) for item in label_candidates),
            str(last_exc),
        )

        fallback_last_exc: Exception | None = None
        for fallback_label in label_candidates:
            try:
                result = self.fallback.get_with_meta(
                    name,
                    label=fallback_label,
                    project_id=project_id,
                    version=version,
                    **vars,
                )
                if self._is_invalid_prompt_result(result.content):
                    continue
                return result
            except Exception as exc:
                fallback_last_exc = exc
                continue

        if fallback_last_exc is not None:
            raise fallback_last_exc

        return self.fallback.get_with_meta(
            name,
            label=PRODUCTION_LABEL,
            project_id=project_id,
            version=version,
            **vars,
        )


def _safe_str(value: Any) -> str | None:
    if isinstance(value, str):
        normalized = value.strip()
        return normalized or None
    return None


def make_prompt_provider(
    *,
    client: Any | None = None,
    prompts_dir: Path | str | None = None,
    settings: InferenceCoreSettings | None = None,
    project_context: ProjectContext | None = None,
    policy: PromptRetrievalPolicy | None = None,
) -> PromptProvider:
    resolved_settings = _resolve_settings(settings)
    resolved_project_context = project_context or ProjectContext.from_settings(settings=resolved_settings)
    resolved_policy = policy or DefaultPromptRetrievalPolicy()
    backend = _normalize_backend(resolved_settings.prompt_label_config.prompt_backend)
    prompts_root = str(prompts_dir or resolved_settings.prompt_label_config.prompt_base_dir)
    cache_key = _build_provider_cache_key(
        backend=backend,
        prompts_root=prompts_root,
        client=client,
        settings_id=id(resolved_settings),
        project_context=resolved_project_context,
        policy_id=id(resolved_policy),
    )
    with _PROMPT_PROVIDER_CACHE_LOCK:
        cached_provider = _PROMPT_PROVIDER_CACHE.get(cache_key)
        if cached_provider is not None:
            return cached_provider

        file_provider = FilePromptProvider(prompts_root, policy=resolved_policy)
        if backend in {"langfuse", "lanfuse"}:
            try:
                provider = LangfusePromptProvider(
                    client=client,
                    settings=resolved_settings,
                    project_context=resolved_project_context,
                    policy=resolved_policy,
                )
            except Exception as exc:
                logger.warning("Prompt provider unavailable, using local files only: %s", str(exc))
                provider = file_provider
            else:
                provider = FallbackPromptProvider(primary=provider, fallback=file_provider)
        else:
            provider = file_provider

        _PROMPT_PROVIDER_CACHE[cache_key] = provider
        return provider


def _build_provider_cache_key(
    *,
    backend: str,
    prompts_root: str,
    client: Any | None,
    settings_id: int,
    project_context: ProjectContext | None,
    policy_id: int,
) -> tuple[str, str, int | None, int, int | None, int]:
    project_context_id = id(project_context) if project_context is not None else None
    if backend in {"langfuse", "lanfuse"} and client is not None:
        return (backend, prompts_root, id(client), settings_id, project_context_id, policy_id)
    return (backend, prompts_root, None, settings_id, project_context_id, policy_id)
