"""Project-specific rules for Langfuse pull/push sync CLIs.

Runtime prompt retrieval uses :class:`PromptRetrievalPolicy`. Sync scripts use
:class:`LangfuseSyncPolicy` so each repo can define local directory layout,
allowed paths, and naming without forking the sync implementation.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from re import Pattern


class LangfuseSyncPolicy(ABC):
    """Layout and validation rules shared by ``sync_from_langfuse`` / ``sync_to_langfuse`` style tools."""

    @property
    @abstractmethod
    def supported_categories(self) -> frozenset[str]:
        """Top-level prompt name segments accepted when listing/pulling from Langfuse."""

    @property
    @abstractmethod
    def default_output_relative(self) -> str:
        """Directory under repo root where pull writes (e.g. ``app/core/langfuse_versioning``)."""

    @property
    @abstractmethod
    def default_source_directories(self) -> tuple[str, ...]:
        """Roots to scan for push (``.md`` / ``.json``), relative to repo root."""

    @property
    @abstractmethod
    def langfuse_versioning_prefix(self) -> str:
        """Prefix stripped when resolving relative paths during push; must end with ``/``."""

    @property
    @abstractmethod
    def sync_path_allowlist(self) -> tuple[Pattern[str], ...]:
        """Compiled regexes for allowed relative paths on push (after prefix strip)."""

    @property
    @abstractmethod
    def prompt_stem_aliases(self) -> dict[str, str]:
        """Optional filename-stem rewrites before building Langfuse prompt names."""

    @property
    def langfuse_list_keys(self) -> tuple[str, ...]:
        """JSON keys tried when parsing Langfuse prompt list API responses."""
        return ("data", "prompts", "items", "result")

    @property
    def label_pattern(self) -> Pattern[str]:
        return re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")

    @property
    def project_scope_pattern(self) -> Pattern[str]:
        return re.compile(r"^proj_[a-f0-9]{12}$")

    @abstractmethod
    def build_pull_target_relative_path(self, prompt_name: str, label: str | None) -> Path:
        """Map Langfuse prompt name + label to a path under the pull output root."""
