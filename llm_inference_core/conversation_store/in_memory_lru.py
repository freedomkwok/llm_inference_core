from __future__ import annotations

from collections import OrderedDict
from threading import Lock

from llm_inference_core.conversation_store.base import ConversationMessage, ConversationStore


class InMemoryLRUConversationStore(ConversationStore):
    """In-memory LRU conversation store with per-conversation message caps."""

    def __init__(self, *, max_conversations: int = 256, max_messages_per_conversation: int = 50) -> None:
        if max_conversations <= 0:
            raise ValueError("max_conversations must be > 0")
        if max_messages_per_conversation <= 0:
            raise ValueError("max_messages_per_conversation must be > 0")
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation
        self._store: OrderedDict[str, list[ConversationMessage]] = OrderedDict()
        self._lock = Lock()

    def get_messages(self, conversation_id: str) -> list[ConversationMessage]:
        with self._lock:
            history = self._store.get(conversation_id, [])
            if conversation_id in self._store:
                self._store.move_to_end(conversation_id)
            return _clone_messages(history)

    def set_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ConversationMessage],
        max_messages: int | None = None,
    ) -> None:
        limit = max_messages if isinstance(max_messages, int) and max_messages > 0 else None
        capped = self._cap_messages(
            _clone_messages(messages),
            limit=limit or self.max_messages_per_conversation,
        )
        with self._lock:
            self._store[conversation_id] = capped
            self._store.move_to_end(conversation_id)
            while len(self._store) > self.max_conversations:
                self._store.popitem(last=False)

    def reset(self, conversation_id: str) -> None:
        with self._lock:
            self._store.pop(conversation_id, None)

    @staticmethod
    def _cap_messages(messages: list[ConversationMessage], *, limit: int) -> list[ConversationMessage]:
        if len(messages) <= limit:
            return messages

        has_system = bool(messages) and messages[0].get("role") == "system"
        if not has_system:
            return messages[-limit:]

        if limit <= 1:
            return [messages[0]]

        return [messages[0], *messages[-(limit - 1) :]]


def _clone_messages(messages: list[ConversationMessage]) -> list[ConversationMessage]:
    return [
        {
            "role": message["role"],
            "content": [dict(item) for item in message.get("content", [])],
        }
        for message in messages
    ]
