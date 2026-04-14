from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceCoreSettings(BaseSettings):
    """Runtime settings for the inference core package."""

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str = "https://api.openai.com/v1"
    inference_provider: str = "openai"
    inference_project_name: str = "default-project"
    prompt_tag_source: str = "local"
    prompt_tag_file: str = "local_prompt_tags.json"
    prompt_backend: str = "file"
    prompt_base_dir: str = "app/prompts"
    prompt_label: str = "production"
    prompt_cache_ttl_seconds: int = 60
    prompt_project_miss_ttl_seconds: int = 1800
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://localhost:3000"
    example_capture_inputs: bool = False
    capture_conversation_examples_path: str = "examples/conversations"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        case_sensitive=False,
    )
