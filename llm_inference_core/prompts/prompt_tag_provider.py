from __future__ import annotations

import json
from pathlib import Path
from functools import lru_cache

from llm_inference_core.config import InferenceCoreSettings


@lru_cache(maxsize=1)
def _default_settings() -> InferenceCoreSettings:
    return InferenceCoreSettings()


class PromptTagProvider:
    def __init__(
        self,
        tag_file: str | None = None,
        *,
        settings: InferenceCoreSettings | None = None,
    ) -> None:
        self.settings = settings or _default_settings()
        self.tag_file = Path(tag_file or self.settings.prompt_label_config.prompt_tag_file)

    def get_tag_id(self, intent: str) -> str:
        if self.settings.prompt_label_config.prompt_tag_source != "local":
            return f"mock-tag-{intent}"
        if not self.tag_file.exists():
            return "mock-tag-v1"
        try:
            data = json.loads(self.tag_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return "mock-tag-v1"
        return data.get(intent, data.get("default", "mock-tag-v1"))
