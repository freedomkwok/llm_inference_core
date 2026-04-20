from __future__ import annotations

from typing import Any

from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.conversation_store import ConversationStore
from llm_inference_core.project_context import ProjectContext
from llm_inference_core.providers.base import InferenceProvider
from llm_inference_core.providers.chatgpt_client import ChatGPTClient


class InferenceProviderFactory:
    """Create inference providers by provider name."""

    @staticmethod
    def create(
        provider_name: str,
        *,
        langfuse: Any = None,
        settings: InferenceCoreSettings | None = None,
        project_context: ProjectContext | None = None,
        conversation_store: ConversationStore | None = None,
    ) -> InferenceProvider:
        if provider_name != "openai":
            raise ValueError(f"Unsupported inference provider: {provider_name}")
        return ChatGPTClient(
            provider_name=provider_name,
            langfuse=langfuse,
            settings=settings,
            project_context=project_context,
            conversation_store=conversation_store,
        )
