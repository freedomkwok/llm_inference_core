from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import Any

from llm_inference_core.conversation_store.base import ConversationMessage, ConversationStore
from llm_inference_core.conversation_store.config import ReMeStructureConfig


class ReMeConversationStore(ConversationStore):
    """In-memory store with customizable ReMe field mappings."""

    def __init__(
        self,
        *,
        structure: ReMeStructureConfig,
        max_conversations: int = 256,
        max_messages_per_conversation: int = 50,
    ) -> None:
        if max_conversations <= 0:
            raise ValueError("max_conversations must be > 0")
        if max_messages_per_conversation <= 0:
            raise ValueError("max_messages_per_conversation must be > 0")
        self.structure = structure
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation
        self._store: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._lock = Lock()

    def get_messages(self, conversation_id: str) -> list[ConversationMessage]:
        with self._lock:
            raw_history = self._store.get(conversation_id, [])
            if conversation_id in self._store:
                self._store.move_to_end(conversation_id)
            return [self._decode_message(item) for item in raw_history]

    def set_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ConversationMessage],
        max_messages: int | None = None,
    ) -> None:
        limit = max_messages if isinstance(max_messages, int) and max_messages > 0 else None
        normalized_messages = _cap_messages(
            [self._encode_message(message) for message in messages],
            limit=limit or self.max_messages_per_conversation,
            role_key=self.structure.role_key,
        )
        with self._lock:
            self._store[conversation_id] = normalized_messages
            self._store.move_to_end(conversation_id)
            while len(self._store) > self.max_conversations:
                self._store.popitem(last=False)

    def reset(self, conversation_id: str) -> None:
        with self._lock:
            self._store.pop(conversation_id, None)

    def _encode_message(self, message: ConversationMessage) -> dict[str, Any]:
        content_items = []
        for content_item in message.get("content", []):
            content_items.append(
                {
                    self.structure.content_type_key: content_item.get("type"),
                    self.structure.content_text_key: content_item.get("text"),
                }
            )
        return {
            self.structure.role_key: message["role"],
            self.structure.content_key: content_items,
        }

    def _decode_message(self, raw_message: dict[str, Any]) -> ConversationMessage:
        role = str(raw_message.get(self.structure.role_key, "user"))
        raw_content = raw_message.get(self.structure.content_key, [])
        content: list[dict[str, Any]] = []
        if isinstance(raw_content, list):
            for item in raw_content:
                if not isinstance(item, dict):
                    continue
                text = item.get(self.structure.content_text_key)
                if not isinstance(text, str):
                    continue
                content.append(
                    {
                        "type": str(item.get(self.structure.content_type_key, "input_text")),
                        "text": text,
                    }
                )
        if role not in {"system", "user", "assistant"}:
            role = "user"
        return {"role": role, "content": content}


def _cap_messages(
    messages: list[dict[str, Any]],
    *,
    limit: int,
    role_key: str,
) -> list[dict[str, Any]]:
    if len(messages) <= limit:
        return messages

    has_system = bool(messages) and messages[0].get(role_key) == "system"
    if not has_system:
        return messages[-limit:]

    if limit <= 1:
        return [messages[0]]
    return [messages[0], *messages[-(limit - 1) :]]
