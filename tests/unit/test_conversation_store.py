from __future__ import annotations

import pytest

from llm_inference_core.config import InferenceCoreSettings
from llm_inference_core.conversation_store import (
    InMemoryLRUConversationStore,
    ConversationStoreConfig,
    ConversationStoreType,
    ReMeConversationStore,
    ReMeStructureConfig,
    ZepCloudConversationStore,
    ZepStructureConfig,
    text_message,
)
from llm_inference_core.providers.chatgpt_client import ChatGPTClient


class _FakeResponsesApi:
    async def create(self, **_: object) -> object:
        raise AssertionError("create should not be called in this unit test")

    async def parse(self, **_: object) -> object:
        raise AssertionError("parse should not be called in this unit test")


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.responses = _FakeResponsesApi()

    async def close(self) -> None:
        return None


def test_in_memory_lru_store_caps_messages_and_keeps_system() -> None:
    store = InMemoryLRUConversationStore(max_conversations=4, max_messages_per_conversation=3)
    store.set_messages(
        conversation_id="conv-1",
        messages=[
            text_message(role="system", text="You are concise."),
            text_message(role="user", text="One"),
            text_message(role="assistant", text="Two"),
            text_message(role="user", text="Three"),
        ],
    )

    messages = store.get_messages("conv-1")
    assert [message["role"] for message in messages] == ["system", "assistant", "user"]
    assert messages[0]["content"][0]["text"] == "You are concise."
    assert messages[-1]["content"][0]["text"] == "Three"


def test_in_memory_lru_store_eviction_respects_recent_access() -> None:
    store = InMemoryLRUConversationStore(max_conversations=2, max_messages_per_conversation=5)
    store.set_messages(conversation_id="conv-1", messages=[text_message(role="user", text="One")])
    store.set_messages(conversation_id="conv-2", messages=[text_message(role="user", text="Two")])

    _ = store.get_messages("conv-1")
    store.set_messages(conversation_id="conv-3", messages=[text_message(role="user", text="Three")])

    assert store.get_messages("conv-1")
    assert not store.get_messages("conv-2")
    assert store.get_messages("conv-3")


def test_in_memory_lru_store_reset_clears_conversation() -> None:
    store = InMemoryLRUConversationStore(max_conversations=2, max_messages_per_conversation=5)
    store.set_messages(conversation_id="conv-reset", messages=[text_message(role="user", text="Hello")])
    assert store.get_messages("conv-reset")

    store.reset("conv-reset")

    assert store.get_messages("conv-reset") == []


def test_provider_uses_lru_store_from_settings() -> None:
    settings = InferenceCoreSettings(
        conversation_store_config=ConversationStoreConfig(
            type=ConversationStoreType.LRU,
            max_conversations=12,
            max_messages_per_conversation=9,
        ),
        _env_file=None,
    )
    provider = ChatGPTClient(settings=settings, client=_FakeOpenAIClient())
    assert isinstance(provider.conversation_store, InMemoryLRUConversationStore)
    assert provider.conversation_store.max_conversations == 12
    assert provider.conversation_store.max_messages_per_conversation == 9


def test_provider_uses_zep_cloud_store_from_settings() -> None:
    settings = InferenceCoreSettings(
        conversation_store_config=ConversationStoreConfig(
            type=ConversationStoreType.ZEP_CLOUD,
            api_key="z_test_key",
            thread_id="thread_123",
            zep_structure=ZepStructureConfig(
                agent_name="Nova",
                default_user_name="Jane",
            ),
        ),
        _env_file=None,
    )
    provider = ChatGPTClient(settings=settings, client=_FakeOpenAIClient())
    assert isinstance(provider.conversation_store, ZepCloudConversationStore)
    assert provider.conversation_store.api_key == "z_test_key"
    assert provider.conversation_store.thread_id == "thread_123"
    assert provider.conversation_store.structure.agent_name == "Nova"
    assert provider.conversation_store.structure.default_user_name == "Jane"


def test_provider_raises_for_zep_cloud_without_credentials() -> None:
    settings = InferenceCoreSettings(
        conversation_store_config=ConversationStoreConfig(
            type=ConversationStoreType.ZEP_CLOUD,
            api_key="",
            thread_id="thread_123",
        ),
        _env_file=None,
    )
    with pytest.raises(ValueError, match="conversation_store_api_key"):
        ChatGPTClient(settings=settings, client=_FakeOpenAIClient())


class _FakeZepThread:
    def __init__(self, *, context_text: str = "") -> None:
        self._context_text = context_text
        self.added: list[tuple[str, list[object]]] = []
        self.deleted: list[str] = []

    def get_user_context(self, *, thread_id: str) -> object:
        del thread_id
        return type("_Ctx", (), {"context": self._context_text})()

    def add_messages(self, thread_id: str, *, messages: list[object]) -> None:
        self.added.append((thread_id, messages))

    def delete(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class _FakeZepClient:
    def __init__(self, *, context_text: str = "") -> None:
        self.thread = _FakeZepThread(context_text=context_text)


class _FakeZepMessage:
    def __init__(self, *, name: str, role: str, content: str) -> None:
        self.name = name
        self.role = role
        self.content = content


def test_zep_cloud_store_get_messages_wraps_context_block() -> None:
    client = _FakeZepClient(context_text="User Jane is frustrated about billing.")
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="thread-42",
        structure=ZepStructureConfig(context_template="CTX: {context}"),
        client=client,
    )

    messages = store.get_messages("thread-42")

    assert len(messages) == 1
    assert messages[0]["role"] == "system"
    assert messages[0]["content"][0]["text"] == "CTX: User Jane is frustrated about billing."


def test_zep_cloud_store_get_messages_returns_empty_when_context_missing() -> None:
    client = _FakeZepClient(context_text="")
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="thread-42",
        client=client,
    )
    assert store.get_messages("thread-42") == []


def test_zep_cloud_store_append_turn_posts_delta_only() -> None:
    client = _FakeZepClient()
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="thread-42",
        structure=ZepStructureConfig(agent_name="Nova", default_user_name="Jane"),
        client=client,
    )
    store._message_cls = _FakeZepMessage  # inject fake Message

    store.append_turn(
        conversation_id="thread-42",
        user_message=text_message(role="user", text="hello"),
        assistant_message=text_message(role="assistant", text="hi there"),
    )

    assert len(client.thread.added) == 1
    thread_id, messages = client.thread.added[0]
    assert thread_id == "thread-42"
    assert [(m.name, m.role, m.content) for m in messages] == [
        ("Jane", "user", "hello"),
        ("Nova", "assistant", "hi there"),
    ]


def test_zep_cloud_store_append_turn_uses_override_user_name() -> None:
    client = _FakeZepClient()
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="thread-42",
        structure=ZepStructureConfig(agent_name="Nova", default_user_name="Jane"),
        client=client,
    )
    store._message_cls = _FakeZepMessage

    store.append_turn(
        conversation_id="thread-42",
        user_message=text_message(role="user", text="hello"),
        assistant_message=text_message(role="assistant", text="hi"),
        user_name="Emily",
    )

    _, messages = client.thread.added[0]
    assert messages[0].name == "Emily"


def test_zep_cloud_store_set_messages_extracts_latest_turn() -> None:
    client = _FakeZepClient()
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="thread-42",
        client=client,
    )
    store._message_cls = _FakeZepMessage

    store.set_messages(
        conversation_id="thread-42",
        messages=[
            text_message(role="system", text="sys"),
            text_message(role="user", text="old"),
            text_message(role="assistant", text="old-reply"),
            text_message(role="user", text="new"),
            text_message(role="assistant", text="new-reply"),
        ],
    )

    assert len(client.thread.added) == 1
    _, messages = client.thread.added[0]
    assert [(m.role, m.content) for m in messages] == [
        ("user", "new"),
        ("assistant", "new-reply"),
    ]


def test_zep_cloud_store_reset_calls_thread_delete() -> None:
    client = _FakeZepClient()
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="thread-42",
        client=client,
    )
    store.reset("thread-42")
    assert client.thread.deleted == ["thread-42"]


def test_zep_cloud_store_resolves_conversation_id_override() -> None:
    client = _FakeZepClient(context_text="summary text")
    store = ZepCloudConversationStore(
        api_key="key",
        thread_id="default-thread",
        client=client,
    )
    store._message_cls = _FakeZepMessage

    store.append_turn(
        conversation_id="per-call-thread",
        user_message=text_message(role="user", text="hi"),
        assistant_message=text_message(role="assistant", text="hello"),
    )
    assert client.thread.added[0][0] == "per-call-thread"


def test_provider_uses_reme_store_from_settings() -> None:
    settings = InferenceCoreSettings(
        conversation_store_config=ConversationStoreConfig(
            type=ConversationStoreType.REME,
            max_conversations=3,
            max_messages_per_conversation=4,
            reme_structure=ReMeStructureConfig(
                role_key="speaker",
                content_key="payload",
                content_type_key="kind",
                content_text_key="body",
            ),
        ),
        _env_file=None,
    )
    provider = ChatGPTClient(settings=settings, client=_FakeOpenAIClient())
    assert isinstance(provider.conversation_store, ReMeConversationStore)
    store = provider.conversation_store
    store.set_messages(
        conversation_id="reme-conv",
        messages=[
            text_message(role="user", text="hello"),
            text_message(role="assistant", text="hi"),
        ],
    )
    loaded = store.get_messages("reme-conv")
    assert [item["role"] for item in loaded] == ["user", "assistant"]
    assert loaded[1]["content"][0]["text"] == "hi"
