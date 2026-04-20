# llm_inference_core

Reusable OpenAI inference wrapper with Langfuse tracing, based on the same flow used in `imp_backend`.

## What is included

- OpenAI Responses API wrapper (`ChatGPTClient`)
- Shared base infer pipeline (`InferenceProvider.infer`)
- Langfuse trace wrapper (`run_with_langfuse_trace`)
- Provider factory (`InferenceProviderFactory`)
- Conversation input normalization helpers
- Langfuse prompt versioning provider (`make_prompt_provider`, `get_with_meta`)

## Install (editable, local workspace)

```bash
pip install -e /Users/freedomkwokmacbookpro/Github/imp/llm_inference_core
```

## Environment variables

The package reads `.env` by default via `pydantic-settings`.

- `INFERENCE_CONFIG__OPENAI_API_KEY`
- `INFERENCE_CONFIG__OPENAI_MODEL` (default: `gpt-4.1-mini`)
- `INFERENCE_CONFIG__INFERENCE_PROVIDER` (default: `openai`)
- `INFERENCE_CONFIG__INFERENCE_PROJECT_NAME` (default: `default-project`)
- `PROMPT_LABEL_CONFIG__PROMPT_BACKEND` (default: `file`, set to `langfuse` for remote prompt versioning)
- `PROMPT_LABEL_CONFIG__PROMPT_BASE_DIR` (default: `app/prompts`)
- `PROMPT_LABEL_CONFIG__PROMPT_LABEL` (default: `production`)
- `PROMPT_LABEL_CONFIG__PROMPT_CACHE_TTL_SECONDS` (default: `60`)
- `PROMPT_LABEL_CONFIG__PROMPT_PROJECT_MISS_TTL_SECONDS` (default: `1800`)
- `PROMPT_LABEL_CONFIG__PROMPT_TAG_SOURCE` (default: `local`)
- `PROMPT_LABEL_CONFIG__PROMPT_TAG_FILE` (default: `local_prompt_tags.json`)
- `LANGFUSE_CONFIG__LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_CONFIG__LANGFUSE_SECRET_KEY`
- `LANGFUSE_CONFIG__LANGFUSE_BASE_URL` (default: `http://localhost:3000`)
- `LOG_CONFIG__EXAMPLE_CAPTURE_INPUTS` (default: `false`)
- `LOG_CONFIG__CAPTURE_CONVERSATION_EXAMPLES_PATH` (default: `examples/conversations`)
- `CONVERSATION_STORE_CONFIG__TYPE` (`lru`, `zep_cloud`, or `reme`; default: `lru`)
- `CONVERSATION_STORE_CONFIG__API_KEY` (required when type is `zep_cloud`)
- `CONVERSATION_STORE_CONFIG__THREAD_ID` (required when type is `zep_cloud`)
- `CONVERSATION_STORE_CONFIG__MAX_CONVERSATIONS` (default: `256`)
- `CONVERSATION_STORE_CONFIG__MAX_MESSAGES_PER_CONVERSATION` (default: `50`)
- `CONVERSATION_STORE_CONFIG__REME_STRUCTURE__ROLE_KEY` (default: `role`)
- `CONVERSATION_STORE_CONFIG__REME_STRUCTURE__CONTENT_KEY` (default: `content`)
- `CONVERSATION_STORE_CONFIG__REME_STRUCTURE__CONTENT_TYPE_KEY` (default: `type`)
- `CONVERSATION_STORE_CONFIG__REME_STRUCTURE__CONTENT_TEXT_KEY` (default: `text`)
- `CONVERSATION_STORE_CONFIG__ZEP_STRUCTURE__AGENT_NAME` (default: `assistant`; used as Zep `Message.name` for assistant turns)
- `CONVERSATION_STORE_CONFIG__ZEP_STRUCTURE__DEFAULT_USER_NAME` (default: `user`; Zep `Message.name` for user turns unless overridden per request)
- `CONVERSATION_STORE_CONFIG__ZEP_STRUCTURE__CONTEXT_ROLE` (default: `system`; role used when wrapping the Zep context block)
- `CONVERSATION_STORE_CONFIG__ZEP_STRUCTURE__CONTEXT_TEMPLATE` (default: `Conversation context:\n{context}`)

You can start from `.env.example`.

## Quick usage

```python
import asyncio
from langfuse import get_client
from pydantic import BaseModel

from llm_inference_core import InferenceProviderFactory, ProjectContext, InferenceCoreSettings


class ReplyOutput(BaseModel):
    reply: str


async def main() -> None:
    settings = InferenceCoreSettings()
    context = ProjectContext.from_settings(settings=settings, project_name="project-a")
    langfuse_client = get_client()  # optional; if omitted, context/settings keys are used
    provider = InferenceProviderFactory.create(
        "openai",
        settings=settings,
        project_context=context,
        langfuse=langfuse_client,
    )

    result = await provider.infer(
        {
            "trace_name": "demo_generation",
            "system_prompt": "You are a concise assistant.",
            "inputs": [{"type": "text", "content": "Say hi in one sentence."}],
            "output_format": None,  # or a Pydantic model like ReplyOutput
            "model_parameters": {"temperature": 0.2},
            "metadata": {"source": "demo"},
        }
    )
    print(result)
    await provider.close()


if __name__ == "__main__":
    asyncio.run(main())
```

## Conversation continuity (append-only mode)

You can run multi-turn chat without sending full history each time by passing a stable `conversation_id` and just the newest `user_message`.

```python
turn_1 = await provider.infer(
    {
        "trace_name": "chat_turn_1",
        "conversation_id": "demo-conversation-uuid",
        "system_prompt": "You are concise.",
        "user_message": "What's the weather summary style you use?",
    }
)

turn_2 = await provider.infer(
    {
        "trace_name": "chat_turn_2",
        "conversation_id": "demo-conversation-uuid",
        "user_message": "Continue with a 2-line example.",
    }
)
```

Notes:
- History is stored in-process by default (in-memory LRU), so it is lost on process restart.
- Store backend is configured by `CONVERSATION_STORE_CONFIG__TYPE`.
- For `reme`, structure keys are configurable via `CONVERSATION_STORE_CONFIG__REME_STRUCTURE__*`.
- For `zep_cloud`, install the optional dependency (`pip install 'llm-inference-core[zep]'`).
  - Zep maintains its own memory: `get_messages` returns the summarized Zep context block wrapped as one synthetic system message (customizable via `CONTEXT_ROLE`/`CONTEXT_TEMPLATE`), and each turn is pushed as a delta via `thread.add_messages`.
  - The `Message.name` field uses `ZEP_STRUCTURE__AGENT_NAME` for assistant turns and `ZEP_STRUCTURE__DEFAULT_USER_NAME` for user turns. You can override the user name per request via the `user_name` payload field.
  - `conversation_id` in the infer payload is used as the Zep `thread_id`; `CONVERSATION_STORE_CONFIG__THREAD_ID` is the fallback when no `conversation_id` is provided.
- Existing `inputs`/`common_input` full-history usage remains supported.
- Optional request fields:
  - `reset_conversation: bool` to clear an existing conversation id
  - `max_history_messages: int` to cap message count for that request
  - `user_name: str` to override the user label (applies to Zep `Message.name`)

## Prompt versioning usage

```python
from llm_inference_core import make_prompt_provider, ProjectContext, InferenceCoreSettings

settings = InferenceCoreSettings()
context = ProjectContext.from_settings(settings=settings, project_name="project-a")
prompt_provider = make_prompt_provider(settings=settings, project_context=context)
system_prompt = prompt_provider.get("conversation/main", label="production")
meta_prompt = prompt_provider.get_with_meta("conversation/main", label="production")
```

## License

This project is dual-licensed under:

- Apache License 2.0 (`LICENSE-APACHE`)
- MIT License (`LICENSE-MIT`)
