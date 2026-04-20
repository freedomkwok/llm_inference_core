from __future__ import annotations

import logging
from typing import Any

from llm_inference_core.conversation_store.base import (
    ConversationMessage,
    ConversationStore,
    text_message,
)
from llm_inference_core.conversation_store.config import ZepStructureConfig


logger = logging.getLogger(__name__)


class ZepCloudConversationStore(ConversationStore):
    """Zep Cloud-backed conversation store.

    Zep maintains its own memory and returns a summarized ``context_block``
    via ``thread.get_user_context`` instead of raw chat history. We therefore:

    * On read: fetch the context block and expose it as a single synthetic
      system message so downstream inference can consume it uniformly.
    * On write: push only the latest user/assistant turn (delta) via
      ``thread.add_messages``; Zep handles summarization internally.
    """

    def __init__(
        self,
        *,
        api_key: str,
        thread_id: str,
        structure: ZepStructureConfig | None = None,
        client: Any | None = None,
    ) -> None:
        normalized_api_key = api_key.strip()
        normalized_thread_id = thread_id.strip()
        if not normalized_api_key and client is None:
            raise ValueError("conversation_store_api_key is required for zep_cloud store.")
        self.api_key = normalized_api_key
        self.thread_id = normalized_thread_id
        self.structure = structure or ZepStructureConfig()
        self._client = client
        self._message_cls: Any | None = None

    def get_messages(self, conversation_id: str) -> list[ConversationMessage]:
        thread_id = self._resolve_thread_id(conversation_id)
        client = self._get_client()
        try:
            user_context = client.thread.get_user_context(thread_id=thread_id)
        except Exception as exc:  # noqa: BLE001 - surface as empty history, log for ops
            logger.warning("zep_cloud: failed to fetch user context for %s: %s", thread_id, exc)
            return []

        context_block = getattr(user_context, "context", None)
        if not isinstance(context_block, str) or not context_block.strip():
            return []

        rendered = self.structure.context_template.format(context=context_block.strip())
        role = self.structure.context_role if self.structure.context_role in {
            "system",
            "user",
            "assistant",
        } else "system"
        return [text_message(role=role, text=rendered)]  # type: ignore[arg-type]

    def set_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ConversationMessage],
        max_messages: int | None = None,
    ) -> None:
        del max_messages
        if not messages:
            return

        turn_messages = self._extract_latest_turn(messages)
        if not turn_messages:
            logger.debug(
                "zep_cloud: no user/assistant turn to persist for conversation %s",
                conversation_id,
            )
            return

        user_message, assistant_message = turn_messages
        self.append_turn(
            conversation_id=conversation_id,
            user_message=user_message,
            assistant_message=assistant_message,
        )

    def append_turn(
        self,
        *,
        conversation_id: str,
        user_message: ConversationMessage,
        assistant_message: ConversationMessage,
        user_name: str | None = None,
        max_messages: int | None = None,
    ) -> None:
        del max_messages
        thread_id = self._resolve_thread_id(conversation_id)
        client = self._get_client()
        message_cls = self._get_message_cls()

        resolved_user_name = (user_name or self.structure.default_user_name).strip() or "user"
        agent_name = self.structure.agent_name.strip() or "assistant"

        payload = [
            message_cls(
                name=resolved_user_name,
                role="user",
                content=_extract_text(user_message),
            ),
            message_cls(
                name=agent_name,
                role="assistant",
                content=_extract_text(assistant_message),
            ),
        ]

        try:
            client.thread.add_messages(thread_id, messages=payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "zep_cloud: failed to append messages to thread %s: %s", thread_id, exc
            )

    def reset(self, conversation_id: str) -> None:
        thread_id = self._resolve_thread_id(conversation_id)
        client = self._get_client()
        delete_fn = getattr(getattr(client, "thread", None), "delete", None)
        if not callable(delete_fn):
            logger.info(
                "zep_cloud: thread.delete not available; skipping reset for %s", thread_id
            )
            return
        try:
            delete_fn(thread_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("zep_cloud: failed to delete thread %s: %s", thread_id, exc)

    def _resolve_thread_id(self, conversation_id: str) -> str:
        candidate = (conversation_id or "").strip() or self.thread_id
        if not candidate:
            raise ValueError(
                "A conversation_id or conversation_store_thread_id is required for zep_cloud store."
            )
        return candidate

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from zep_cloud.client import Zep  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "zep-cloud package is required to use the zep_cloud conversation store. "
                "Install with `pip install zep-cloud` or `pip install 'llm-inference-core[zep]'`."
            ) from exc
        self._client = Zep(api_key=self.api_key)
        return self._client

    def _get_message_cls(self) -> Any:
        if self._message_cls is not None:
            return self._message_cls
        try:
            from zep_cloud.types import Message  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "zep-cloud package is required to use the zep_cloud conversation store."
            ) from exc
        self._message_cls = Message
        return Message

    @staticmethod
    def _extract_latest_turn(
        messages: list[ConversationMessage],
    ) -> tuple[ConversationMessage, ConversationMessage] | None:
        user_idx = None
        assistant_idx = None
        for idx in range(len(messages) - 1, -1, -1):
            role = messages[idx].get("role")
            if assistant_idx is None and role == "assistant":
                assistant_idx = idx
                continue
            if assistant_idx is not None and role == "user":
                user_idx = idx
                break
        if user_idx is None or assistant_idx is None or user_idx >= assistant_idx:
            return None
        return messages[user_idx], messages[assistant_idx]


def _extract_text(message: ConversationMessage) -> str:
    parts: list[str] = []
    for item in message.get("content", []):
        text = item.get("text") if isinstance(item, dict) else None
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts)
