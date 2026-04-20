from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ConversationStoreType(str, Enum):
    LRU = "lru"
    ZEP_CLOUD = "zep_cloud"
    REME = "reme"


class ReMeStructureConfig(BaseModel):
    """Field mapping for ReMe conversation payload structure."""

    role_key: str = "role"
    content_key: str = "content"
    content_type_key: str = "type"
    content_text_key: str = "text"


class ZepStructureConfig(BaseModel):
    """Structural options for the Zep Cloud conversation backend."""

    agent_name: str = "assistant"
    default_user_name: str = "user"
    context_role: str = "system"
    context_template: str = "Conversation context:\n{context}"


class ConversationStoreConfig(BaseModel):
    """Configuration for provider-level conversation history storage."""

    type: ConversationStoreType = ConversationStoreType.LRU
    api_key: str = ""
    thread_id: str = ""
    max_conversations: int = 256
    max_messages_per_conversation: int = 50
    reme_structure: ReMeStructureConfig = Field(default_factory=ReMeStructureConfig)
    zep_structure: ZepStructureConfig = Field(default_factory=ZepStructureConfig)
