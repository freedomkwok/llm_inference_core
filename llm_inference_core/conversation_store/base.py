from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from typing_extensions import TypedDict


ConversationRole = Literal["system", "user", "assistant"]


class ConversationMessage(TypedDict):
    role: ConversationRole
    content: list[dict[str, Any]]


class ConversationStore(ABC):
    """Abstraction for conversation history persistence."""

    @abstractmethod
    def get_messages(self, conversation_id: str) -> list[ConversationMessage]:
        """Return normalized messages for the given conversation id."""

    @abstractmethod
    def set_messages(
        self,
        *,
        conversation_id: str,
        messages: list[ConversationMessage],
        max_messages: int | None = None,
    ) -> None:
        """Persist messages for the conversation id."""

    @abstractmethod
    def reset(self, conversation_id: str) -> None:
        """Delete all persisted messages for the conversation id."""

    def append_turn(
        self,
        *,
        conversation_id: str,
        user_message: ConversationMessage,
        assistant_message: ConversationMessage,
        user_name: str | None = None,
        max_messages: int | None = None,
    ) -> None:
        """Append a single user/assistant turn.

        Default implementation reads existing history and calls ``set_messages``
        with the concatenated list. Backends that support delta writes (e.g.
        Zep Cloud) should override this to avoid re-uploading full history.
        """
        del user_name
        existing = self.get_messages(conversation_id)
        updated = [*existing, user_message, assistant_message]
        self.set_messages(
            conversation_id=conversation_id,
            messages=updated,
            max_messages=max_messages,
        )


def text_message(*, role: ConversationRole, text: str) -> ConversationMessage:
    """Build a normalized OpenAI Responses text message."""
    normalized_text = text.strip()
    if not normalized_text:
        raise ValueError("text must be non-empty after stripping")
    return {
        "role": role,
        "content": [{"type": "input_text", "text": normalized_text}],
    }
