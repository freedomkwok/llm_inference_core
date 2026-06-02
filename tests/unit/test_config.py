from llm_inference_core.config import DEFAULT_OPENAI_BASE_URL, InferenceCoreSettings


def test_inference_config_uses_llm_base_url_alias(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://llm-gateway.test/v1")

    settings = InferenceCoreSettings(_env_file=None)

    assert settings.inference_config.openai_base_url == "https://llm-gateway.test/v1"


def test_openai_base_url_takes_precedence_over_llm_base_url(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-compatible.test/v1")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm-gateway.test/v1")

    settings = InferenceCoreSettings(_env_file=None)

    assert settings.inference_config.openai_base_url == "https://openai-compatible.test/v1"


def test_inference_config_defaults_to_openai_base_url(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = InferenceCoreSettings(_env_file=None)

    assert settings.inference_config.openai_base_url == DEFAULT_OPENAI_BASE_URL
