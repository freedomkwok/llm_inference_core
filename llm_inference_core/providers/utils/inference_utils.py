from __future__ import annotations

import base64
import binascii
from typing import Any
from urllib.parse import urlparse

MODEL_PARAMETER_KEYS = (
    "temperature",
    "top_p",
    "max_output_tokens",
    "presence_penalty",
    "frequency_penalty",
    "seed",
)


def build_openai_grouped_user_messages(items: Any) -> list[dict[str, Any]]:
    """Group history by consecutive item type, with feedback as assistant turn."""
    if not isinstance(items, list):
        return []

    messages: list[dict[str, Any]] = []
    current_kind: str | None = None
    current_user_content: list[dict[str, Any]] = []

    def flush_user_group() -> None:
        nonlocal current_kind, current_user_content
        if current_user_content:
            messages.append({"role": "user", "content": list(current_user_content)})
        current_kind = None
        current_user_content = []

    for item in items:
        if not isinstance(item, dict):
            continue

        item_type = str(item.get("type") or "").strip().lower()
        raw_content = item.get("content")
        if not isinstance(raw_content, str):
            continue
        normalized_content = raw_content.strip()
        if not normalized_content:
            continue

        normalized = _normalize_history_item(item)
        if normalized is None:
            continue

        content_item, content_kind = normalized
        if current_kind is None:
            current_kind = content_kind
            current_user_content = [content_item]
            continue

        if content_kind == current_kind:
            current_user_content.append(content_item)
            continue

        flush_user_group()
        current_kind = content_kind
        current_user_content = [content_item]

    flush_user_group()
    return messages


def build_openai_common_input(
    *,
    system_prompt: str | None,
    inputs: Any,
    user_request_prompt: str | None,
) -> list[dict[str, Any]]:
    """Build OpenAI responses input from system prompt and conversation turns."""
    common_input: list[dict[str, Any]] = []

    if isinstance(system_prompt, str) and system_prompt.strip():
        common_input.append(
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system_prompt.strip()}],
            }
        )

    grouped_user_messages = build_openai_grouped_user_messages(inputs)
    if grouped_user_messages:
        common_input.extend(grouped_user_messages)
        return common_input

    if isinstance(user_request_prompt, str) and user_request_prompt.strip():
        common_input.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_request_prompt.strip()}],
            }
        )

    return common_input


def normalize_model_parameters(params: dict[str, Any]) -> dict[str, Any]:
    """Keep only model parameters supported by this wrapper."""
    normalized: dict[str, Any] = {}
    for key, value in params.items():
        if key in MODEL_PARAMETER_KEYS and value is not None:
            normalized[key] = value
    return normalized


def extract_usage(response: Any) -> dict[str, int] | None:
    """Extract token usage from OpenAI response with backward compatible keys."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    cached_input_tokens = getattr(usage, "cached_input_tokens", None)
    if cached_input_tokens is None:
        input_token_details = getattr(usage, "input_tokens_details", None)
        cached_input_tokens = getattr(input_token_details, "cached_tokens", None)
    if cached_input_tokens is None:
        prompt_token_details = getattr(usage, "prompt_tokens_details", None)
        cached_input_tokens = getattr(prompt_token_details, "cached_tokens", None)

    if input_tokens is None:
        input_tokens = getattr(usage, "prompt_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "completion_tokens", None)

    usage_dict: dict[str, int] = {}
    if isinstance(input_tokens, int):
        usage_dict["input"] = input_tokens
    if isinstance(output_tokens, int):
        usage_dict["output"] = output_tokens
    if isinstance(total_tokens, int):
        usage_dict["total"] = total_tokens
    if isinstance(cached_input_tokens, int):
        usage_dict["cached_input"] = cached_input_tokens

    if "total" not in usage_dict and "input" in usage_dict and "output" in usage_dict:
        usage_dict["total"] = usage_dict["input"] + usage_dict["output"]

    return usage_dict or None


def extract_effective_model_parameters(
    *,
    response: Any,
    requested: dict[str, Any],
) -> dict[str, Any]:
    """Merge requested model parameters with response-level effective values."""
    effective = dict(requested)
    for key in MODEL_PARAMETER_KEYS:
        value = getattr(response, key, None)
        if value is not None:
            effective[key] = value
    return effective


def _normalize_history_item(item: Any) -> tuple[dict[str, Any], str] | None:
    item_type = str(item.get("type") or "").strip().lower()
    content = item.get("content")
    if not isinstance(content, str):
        return None

    normalized_content = content.strip()
    if not normalized_content:
        return None

    if item_type == "text":
        return {"type": "input_text", "text": normalized_content}, "text"
    if item_type == "image_openai_file_id":
        return {"type": "input_image", "file_id": normalized_content}, "image"
    if item_type == "image":
        image_url = _normalize_image_source(normalized_content)
        if image_url is None:
            return None
        return {"type": "input_image", "image_url": image_url}, "image"
    return None


def _is_positive_feedback(value: str) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return False
    if normalized in {"good", "like", "liked", "positive", "true", "yes", "1", "up", "thumbs up"}:
        return True
    if normalized in {"bad", "dislike", "disliked", "negative", "false", "no", "0", "down", "thumbs down"}:
        return False
    if "dislike" in normalized or "bad" in normalized or "thumb down" in normalized:
        return False
    if "like" in normalized or "good" in normalized or "thumb up" in normalized:
        return True
    return False


def _normalize_image_source(source: str) -> str | None:
    candidate = source.strip()
    if not candidate:
        return None
    if _is_http_url(candidate) or _is_data_image_url(candidate):
        return candidate
    if _looks_like_base64_payload(candidate):
        mime_type = _infer_mime_type_for_base64(candidate)
        return f"data:{mime_type};base64,{candidate}"
    return None


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _is_data_image_url(value: str) -> bool:
    lowered = value.lower()
    return lowered.startswith("data:image/") and ";base64," in lowered


def _looks_like_base64_payload(value: str) -> bool:
    return _decode_base64_bytes(value) is not None


def _decode_base64_bytes(value: str) -> bytes | None:
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return None


def _infer_mime_type_for_base64(value: str) -> str:
    decoded = _decode_base64_bytes(value)
    if not decoded:
        return "image/png"
    if decoded.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if decoded.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if decoded.startswith(b"GIF87a") or decoded.startswith(b"GIF89a"):
        return "image/gif"
    if decoded.startswith(b"RIFF") and len(decoded) >= 12 and decoded[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"
