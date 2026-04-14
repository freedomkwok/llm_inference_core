from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from llm_inference_core.prompts.langfuse_label_retriever import (
    build_label_fallback_candidates,
    normalize_label,
)
from llm_inference_core.prompts.retrieval_policy import (
    DefaultPromptRetrievalPolicy,
    PromptCacheLookupInput,
    PromptLookupCandidate,
    PromptRetrievalPolicy,
)


def _build_prompt_cache_key(
    *,
    prompt_name: str,
    label: str | None,
    project_id: str | None,
    version: int | None,
    vars: dict[str, Any],
) -> tuple[Any, ...]:
    vars_signature = tuple(sorted((key, repr(value)) for key, value in vars.items()))
    return (prompt_name, label, project_id, version, vars_signature)


def _looks_like_not_found_error(exc: Exception) -> bool:
    message = str(exc or "").lower()
    return "not found" in message or "404" in message


class _PromptCache:
    def __init__(self) -> None:
        self._entries: dict[tuple[Any, ...], tuple[str, datetime]] = {}
        self._lock = threading.RLock()

    def get_fresh(self, key: tuple[Any, ...], now: datetime) -> str | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if now < expires_at:
                return value
            return None

    def get_stale(self, key: tuple[Any, ...]) -> str | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            return entry[0]

    def set(self, key: tuple[Any, ...], value: str, now: datetime, ttl_seconds: int) -> None:
        with self._lock:
            self._entries[key] = (value, now + timedelta(seconds=max(ttl_seconds, 1)))

    def invalidate(
        self,
        matcher: Callable[[tuple[Any, ...]], bool] | None = None,
    ) -> int:
        with self._lock:
            if matcher is None:
                removed = len(self._entries)
                self._entries.clear()
                return removed

            keys_to_remove = [key for key in self._entries if matcher(key)]
            for key in keys_to_remove:
                self._entries.pop(key, None)
            return len(keys_to_remove)


_LANGFUSE_PROMPT_CACHE = _PromptCache()
_DEFAULT_PROJECT_MISS_TTL_SECONDS = 1800


class _PromptMissCache:
    def __init__(self) -> None:
        self._entries: dict[tuple[Any, ...], datetime] = {}
        self._lock = threading.RLock()

    def has_fresh(self, key: tuple[Any, ...], now: datetime) -> bool:
        with self._lock:
            expires_at = self._entries.get(key)
            if expires_at is None:
                return False
            if now < expires_at:
                return True
            self._entries.pop(key, None)
            return False

    def set(self, key: tuple[Any, ...], now: datetime, ttl_seconds: int) -> None:
        with self._lock:
            self._entries[key] = now + timedelta(seconds=max(ttl_seconds, 1))

    def invalidate(
        self,
        matcher: Callable[[tuple[Any, ...]], bool] | None = None,
    ) -> int:
        with self._lock:
            if matcher is None:
                removed = len(self._entries)
                self._entries.clear()
                return removed
            keys_to_remove = [key for key in self._entries if matcher(key)]
            for key in keys_to_remove:
                self._entries.pop(key, None)
            return len(keys_to_remove)


_LANGFUSE_PROJECT_MISS_CACHE = _PromptMissCache()
_DEFAULT_POLICY = DefaultPromptRetrievalPolicy()


def _build_project_probe_key(
    *,
    prompt_name: str,
    label: str | None,
    project_id: str | None,
    version: int | None,
) -> tuple[Any, ...]:
    return (prompt_name, label, project_id, version)


def build_local_path_candidates(
    name: str,
    label: str | None,
    *,
    project_id: str | None = None,
    policy: PromptRetrievalPolicy | None = None,
) -> list[str]:
    active_policy = policy or _DEFAULT_POLICY
    normalized_name = active_policy.normalize_prompt_name(name)
    if not normalized_name:
        return []
    return active_policy.build_local_path_candidates(
        prompt_name=normalized_name,
        label=normalize_label(label),
        project_id=active_policy.normalize_project_id(project_id),
    )


def invalidate_langfuse_prompt_cache(
    *,
    prompt_name: str | None = None,
    label: str | None = None,
    project_id: str | None = None,
    policy: PromptRetrievalPolicy | None = None,
) -> int:
    active_policy = policy or _DEFAULT_POLICY
    normalized_prompt_name = active_policy.normalize_prompt_name(prompt_name or "")
    normalized_label = normalize_label(label)
    normalized_project_id = active_policy.normalize_project_id(project_id)

    if not normalized_prompt_name and normalized_label is None and normalized_project_id is None:
        return _LANGFUSE_PROMPT_CACHE.invalidate() + _LANGFUSE_PROJECT_MISS_CACHE.invalidate()

    def _matches(key: tuple[Any, ...]) -> bool:
        key_prompt_name, key_label, key_project_id, _, _ = key
        if normalized_prompt_name and str(key_prompt_name or "") != normalized_prompt_name:
            return False
        if normalized_label is not None and key_label != normalized_label:
            return False
        if normalized_project_id is not None and key_project_id != normalized_project_id:
            return False
        return True

    removed_prompt_cache = _LANGFUSE_PROMPT_CACHE.invalidate(_matches)

    def _matches_project_probe(key: tuple[Any, ...]) -> bool:
        key_prompt_name, key_label, key_project_id, _ = key
        if normalized_prompt_name and str(key_prompt_name or "") != normalized_prompt_name:
            return False
        if normalized_label is not None and key_label != normalized_label:
            return False
        if normalized_project_id is not None and key_project_id != normalized_project_id:
            return False
        return True

    removed_miss_cache = _LANGFUSE_PROJECT_MISS_CACHE.invalidate(_matches_project_probe)
    return removed_prompt_cache + removed_miss_cache


class LangfusePromptRetriever:
    def __init__(
        self,
        client: Any,
        *,
        logger: logging.Logger | None = None,
        policy: PromptRetrievalPolicy | None = None,
    ) -> None:
        self.client = client
        self.logger = logger or logging.getLogger(__name__)
        self.policy = policy or DefaultPromptRetrievalPolicy()

    @staticmethod
    def _format_cache_key(key: tuple[Any, ...]) -> str:
        prompt_name, label, project_id, version, _ = key
        return (
            f"name={prompt_name}, label={label or 'none'}, "
            f"project_id={project_id or 'none'}, version={version or 'latest'}"
        )

    @staticmethod
    def _format_cache_keys_multiline(keys: list[tuple[Any, ...]]) -> str:
        return "\n".join(f"  - {LangfusePromptRetriever._format_cache_key(key)}" for key in keys)

    def get(
        self,
        *,
        name: str,
        label: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        vars: dict[str, Any] | None = None,
        cache_ttl_seconds: int = 300,
        project_miss_ttl_seconds: int = _DEFAULT_PROJECT_MISS_TTL_SECONDS,
    ) -> str:
        prompt_name = self.policy.normalize_prompt_name(name.replace(".md", ""))
        effective_label = normalize_label(label)
        effective_project_id = self.policy.normalize_project_id(project_id)
        variables = vars or {}
        cache_key = _build_prompt_cache_key(
            prompt_name=prompt_name,
            label=effective_label,
            project_id=effective_project_id,
            version=version,
            vars=variables,
        )
        now = datetime.now(UTC)
        ttl_seconds = int(cache_ttl_seconds)

        cache_lookup_keys = self._build_cache_lookup_keys(
            prompt_name=prompt_name,
            label=effective_label,
            project_id=effective_project_id,
            version=version,
            vars=variables,
        )
        fallback_cache_lookup_keys = [key for key in cache_lookup_keys if key != cache_key]
        if ttl_seconds > 0:
            cached = _LANGFUSE_PROMPT_CACHE.get_fresh(cache_key, now)
            if cached is not None:
                self.logger.info(
                    "[PromptCacheDebug] fresh primary cache hit -> %s",
                    self._format_cache_key(cache_key),
                )
                return cached

        project_prompt_candidate = self.policy.build_project_probe_prompt_name(
            prompt_name=prompt_name,
            project_id=effective_project_id,
        )
        project_prompt_candidate = self.policy.normalize_prompt_name(project_prompt_candidate or "")
        should_try_project_once = bool(effective_project_id and project_prompt_candidate)
        project_probe_key = _build_project_probe_key(
            prompt_name=prompt_name,
            label=effective_label,
            project_id=effective_project_id,
            version=version,
        )
        has_recent_project_miss = _LANGFUSE_PROJECT_MISS_CACHE.has_fresh(project_probe_key, now)
        if should_try_project_once and has_recent_project_miss:
            self.logger.info(
                "[PromptCacheDebug] skip project scoped probe due recent miss marker -> "
                "name=%s, label=%s, project_id=%s",
                prompt_name,
                effective_label or "none",
                effective_project_id or "none",
            )

        if should_try_project_once and not has_recent_project_miss:
            try:
                rendered_project = self._load_prompt_with_candidates(
                    prompt_name=project_prompt_candidate,
                    version=version,
                    label=effective_label,
                    project_id=None,
                    vars=variables,
                )
                if ttl_seconds > 0:
                    _LANGFUSE_PROMPT_CACHE.set(cache_key, rendered_project, now, ttl_seconds)
                    self.logger.info(
                        "[PromptCacheDebug] set project cache after scoped fetch -> %s",
                        self._format_cache_key(cache_key),
                    )
                return rendered_project
            except Exception as exc:
                if _looks_like_not_found_error(exc):
                    _LANGFUSE_PROJECT_MISS_CACHE.set(
                        project_probe_key,
                        now,
                        int(project_miss_ttl_seconds),
                    )
                    self.logger.info(
                        "[PromptCacheDebug] set project miss marker ttl=%ss -> "
                        "name=%s, label=%s, project_id=%s",
                        int(project_miss_ttl_seconds),
                        prompt_name,
                        effective_label or "none",
                        effective_project_id or "none",
                    )
                else:
                    stale_primary = _LANGFUSE_PROMPT_CACHE.get_stale(cache_key) if ttl_seconds > 0 else None
                    if stale_primary is not None:
                        self.logger.warning(
                            "Using stale project cache for '%s' after scoped lookup failure.",
                            prompt_name,
                        )
                        return stale_primary

        stale_value = None
        stale_key: tuple[Any, ...] | None = None
        if ttl_seconds > 0:
            for key in [cache_key, *fallback_cache_lookup_keys]:
                stale = _LANGFUSE_PROMPT_CACHE.get_stale(key)
                if stale is not None:
                    stale_value = stale
                    stale_key = key
                    break

        if ttl_seconds > 0:
            for key in fallback_cache_lookup_keys:
                cached_fallback = _LANGFUSE_PROMPT_CACHE.get_fresh(key, now)
                if cached_fallback is not None:
                    self.logger.info(
                        "[PromptCacheDebug] fresh fallback cache hit -> %s",
                        self._format_cache_key(key),
                    )
                    return cached_fallback

        try:
            lookup_prompt_name = prompt_name
            lookup_project_id = effective_project_id
            if should_try_project_once:
                lookup_prompt_name, lookup_project_id = self.policy.build_lookup_after_project_probe(
                    prompt_name=prompt_name,
                    project_id=effective_project_id,
                )
            lookup_prompt_name = self.policy.normalize_prompt_name(lookup_prompt_name)
            lookup_project_id = self.policy.normalize_project_id(lookup_project_id)
            rendered = self._load_prompt_with_candidates(
                prompt_name=lookup_prompt_name,
                version=version,
                label=effective_label,
                project_id=lookup_project_id,
                vars=variables,
            )
        except Exception as exc:
            if stale_value is not None and not _looks_like_not_found_error(exc):
                self.logger.warning(
                    "Using stale prompt cache for '%s' after provider failure. key=%s",
                    prompt_name,
                    self._format_cache_key(stale_key) if stale_key else "unknown",
                )
                return stale_value
            raise

        if ttl_seconds > 0:
            keys_to_set = cache_lookup_keys if not should_try_project_once else fallback_cache_lookup_keys
            for key in keys_to_set:
                _LANGFUSE_PROMPT_CACHE.set(key, rendered, now, ttl_seconds)
            if keys_to_set:
                self.logger.info(
                    "[PromptCacheDebug] set prompt cache keys:\n%s",
                    self._format_cache_keys_multiline(keys_to_set),
                )
            if not should_try_project_once and cache_key not in keys_to_set:
                _LANGFUSE_PROMPT_CACHE.set(cache_key, rendered, now, ttl_seconds)
                self.logger.info(
                    "[PromptCacheDebug] set prompt cache extra key -> %s",
                    self._format_cache_key(cache_key),
                )
        return rendered

    def _build_cache_lookup_keys(
        self,
        *,
        prompt_name: str,
        label: str | None,
        project_id: str | None,
        version: int | None,
        vars: dict[str, Any],
    ) -> list[tuple[Any, ...]]:
        cache_inputs = self.policy.build_cache_lookup_inputs(
            prompt_name=prompt_name,
            label=label,
            project_id=project_id,
        )
        if not cache_inputs:
            cache_inputs = [PromptCacheLookupInput(prompt_name=prompt_name, label=label, project_id=project_id)]
        keys: list[tuple[Any, ...]] = []
        for item in cache_inputs:
            next_key = _build_prompt_cache_key(
                prompt_name=self.policy.normalize_prompt_name(item.prompt_name),
                label=normalize_label(item.label),
                project_id=self.policy.normalize_project_id(item.project_id),
                version=version,
                vars=vars,
            )
            if next_key not in keys:
                keys.append(next_key)
        return keys

    def _load_prompt_with_candidates(
        self,
        *,
        prompt_name: str,
        version: int | None,
        label: str | None,
        project_id: str | None,
        vars: dict[str, Any],
    ) -> str:
        last_exc: Exception | None = None
        candidates = self.policy.build_remote_lookup_candidates(
            prompt_name=prompt_name,
            label=label,
            project_id=project_id,
        )
        if not candidates:
            normalized_name = self.policy.normalize_prompt_name(prompt_name)
            candidates = [
                PromptLookupCandidate(
                    prompt_name=normalized_name,
                    label_candidates=tuple(build_label_fallback_candidates(label)),
                )
            ]

        for candidate in candidates:
            normalized_candidate_name = self.policy.normalize_prompt_name(candidate.prompt_name)
            label_candidates = list(candidate.label_candidates)
            if not label_candidates:
                label_candidates = build_label_fallback_candidates(label)

            for candidate_label in label_candidates:
                try:
                    prompt = self.client.get_prompt(
                        normalized_candidate_name,
                        version=version,
                        label=candidate_label,
                    )
                    if prompt is None:
                        raise RuntimeError(f"Prompt '{normalized_candidate_name}' returned no content")
                    if hasattr(prompt, "compile"):
                        rendered = prompt.compile(**vars)
                        if rendered is None:
                            raise RuntimeError(
                                f"Prompt '{normalized_candidate_name}' compiled to empty content"
                            )
                        return str(rendered)
                    return str(prompt)
                except Exception as exc:
                    last_exc = exc
                    continue

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Unable to resolve prompt '{prompt_name}' from provider")
