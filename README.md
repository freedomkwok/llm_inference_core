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

- `OPENAI_API_KEY`
- `OPENAI_MODEL` (default: `gpt-4.1-mini`)
- `INFERENCE_PROVIDER` (default: `openai`)
- `INFERENCE_PROJECT_NAME` (default: `default-project`)
- `PROMPT_BACKEND` (default: `file`, set to `langfuse` for remote prompt versioning)
- `PROMPT_BASE_DIR` (default: `app/prompts`)
- `PROMPT_LABEL` (default: `production`)
- `PROMPT_CACHE_TTL_SECONDS` (default: `60`)
- `PROMPT_TAG_SOURCE` (default: `local`)
- `PROMPT_TAG_FILE` (default: `local_prompt_tags.json`)
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_BASE_URL` (default: `http://localhost:3000`)
- `EXAMPLE_CAPTURE_inputs` (default: `false`)
- `CAPTURE_CONVERSATION_EXAMPLES_PATH` (default: `examples/conversations`)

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
