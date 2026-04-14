from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping

from langfuse import Langfuse

from llm_inference_core.observability import run_with_langfuse_trace

A2A_TRACE_ENV_KEY = "A2A_TRACE_ID"
A2A_PARENT_SPAN_ENV_KEY = "A2A_PARENT_SPAN_ID"
A2A_PARENT_OBS_ENV_KEY = "A2A_PARENT_OBSERVATION_ID"


@dataclass(frozen=True)
class LangfuseTraceContext:
    """Trace linkage identifiers used to connect nested observations."""

    trace_id: str | None = None
    parent_span_id: str | None = None


def _normalize_optional_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def extract_langfuse_trace_context(metadata: Mapping[str, Any] | None) -> LangfuseTraceContext:
    """Read trace linkage from request metadata."""
    if not isinstance(metadata, Mapping):
        return LangfuseTraceContext()
    return LangfuseTraceContext(
        trace_id=_normalize_optional_str(metadata.get("trace_id")),
        parent_span_id=_normalize_optional_str(
            metadata.get("parent_span_id") or metadata.get("parent_observation_id")
        ),
    )


def read_langfuse_trace_context_from_env() -> LangfuseTraceContext:
    """Read trace linkage from process environment."""
    return LangfuseTraceContext(
        trace_id=_normalize_optional_str(os.getenv(A2A_TRACE_ENV_KEY)),
        parent_span_id=_normalize_optional_str(
            os.getenv(A2A_PARENT_SPAN_ENV_KEY) or os.getenv(A2A_PARENT_OBS_ENV_KEY)
        ),
    )


def _set_a2a_trace_env(trace_context: LangfuseTraceContext) -> None:
    if trace_context.trace_id:
        os.environ[A2A_TRACE_ENV_KEY] = trace_context.trace_id
    else:
        os.environ.pop(A2A_TRACE_ENV_KEY, None)

    if trace_context.parent_span_id:
        os.environ[A2A_PARENT_SPAN_ENV_KEY] = trace_context.parent_span_id
        # Keep legacy key in sync for compatibility with old callers.
        os.environ[A2A_PARENT_OBS_ENV_KEY] = trace_context.parent_span_id
    else:
        os.environ.pop(A2A_PARENT_SPAN_ENV_KEY, None)
        os.environ.pop(A2A_PARENT_OBS_ENV_KEY, None)


def _restore_a2a_trace_env(previous_trace: str | None, previous_parent: str | None) -> None:
    if previous_trace is None:
        os.environ.pop(A2A_TRACE_ENV_KEY, None)
    else:
        os.environ[A2A_TRACE_ENV_KEY] = previous_trace

    if previous_parent is None:
        os.environ.pop(A2A_PARENT_SPAN_ENV_KEY, None)
        os.environ.pop(A2A_PARENT_OBS_ENV_KEY, None)
    else:
        os.environ[A2A_PARENT_SPAN_ENV_KEY] = previous_parent
        os.environ[A2A_PARENT_OBS_ENV_KEY] = previous_parent


async def run_with_langfuse_chain_trace(
    *,
    langfuse: Langfuse | None,
    trace_name: str,
    trace_input: Any,
    runner: Callable[[], Awaitable[Any]],
    trace_context: LangfuseTraceContext | None = None,
    metadata: dict[str, Any] | None = None,
    on_success: Callable[[Any, Any], None] | None = None,
    flush_on_exit: bool = False,
) -> Any:
    """Run a chain observation and propagate trace linkage to nested calls."""
    resolved_trace_context = trace_context or LangfuseTraceContext()
    previous_trace = os.environ.get(A2A_TRACE_ENV_KEY)
    previous_parent = os.environ.get(A2A_PARENT_SPAN_ENV_KEY) or os.environ.get(
        A2A_PARENT_OBS_ENV_KEY
    )
    _set_a2a_trace_env(resolved_trace_context)

    def _on_observation_start(observation: Any) -> None:
        started_trace_context = LangfuseTraceContext(
            trace_id=(
                _normalize_optional_str(getattr(observation, "trace_id", None))
                or resolved_trace_context.trace_id
            ),
            parent_span_id=(
                _normalize_optional_str(getattr(observation, "id", None))
                or resolved_trace_context.parent_span_id
            ),
        )
        _set_a2a_trace_env(started_trace_context)

    try:
        return await run_with_langfuse_trace(
            langfuse=langfuse,
            langfuse_type="chain",
            trace_name=trace_name,
            trace_input=trace_input,
            runner=runner,
            on_success=on_success,
            on_observation_start=_on_observation_start,
            metadata=metadata or {},
            trace_id=resolved_trace_context.trace_id,
            parent_span_id=resolved_trace_context.parent_span_id,
            flush_on_exit=flush_on_exit,
        )
    finally:
        _restore_a2a_trace_env(previous_trace, previous_parent)
