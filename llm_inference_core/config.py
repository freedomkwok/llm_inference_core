import os

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from llm_inference_core.conversation_store.config import (
    ConversationStoreConfig,
    ConversationStoreType,
    ReMeStructureConfig,
)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _default_openai_base_url() -> str:
    return os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL") or DEFAULT_OPENAI_BASE_URL


class InferenceConfig(BaseModel):
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str = Field(default_factory=_default_openai_base_url)
    inference_provider: str = "openai"
    inference_project_name: str = "default-project"


class PromptLabelConfig(BaseModel):
    prompt_tag_source: str = "local"
    prompt_tag_file: str = "local_prompt_tags.json"
    prompt_backend: str = "file"
    prompt_base_dir: str = "app/prompts"
    prompt_label: str = "production"
    prompt_cache_ttl_seconds: int = 60
    prompt_project_miss_ttl_seconds: int = 1800


class LangfuseConfig(BaseModel):
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://localhost:3000"


class LogConfig(BaseModel):
    example_capture_inputs: bool = False
    capture_conversation_examples_path: str = "examples/conversations"


class InferenceCoreSettings(BaseSettings):
    """Runtime settings for the inference core package."""

    inference_config: InferenceConfig = Field(default_factory=InferenceConfig)
    prompt_label_config: PromptLabelConfig = Field(default_factory=PromptLabelConfig)
    langfuse_config: LangfuseConfig = Field(default_factory=LangfuseConfig)
    log_config: LogConfig = Field(default_factory=LogConfig)
    conversation_store_config: ConversationStoreConfig = Field(default_factory=ConversationStoreConfig)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
        env_nested_delimiter="__",
    )


__all__ = [
    "ConversationStoreConfig",
    "ConversationStoreType",
    "InferenceConfig",
    "InferenceCoreSettings",
    "LangfuseConfig",
    "LogConfig",
    "PromptLabelConfig",
    "ReMeStructureConfig",
]
