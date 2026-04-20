from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from zep_cloud.client import Zep


logger = logging.getLogger(__name__)


_ALREADY_EXISTS_MARKERS = (
    "already exists",
    "duplicate",
    "conflict",
)


def is_already_exists_error(exc: BaseException, *, entity: str) -> bool:
    """Return True if ``exc`` appears to be an "already exists" error.

    Zep Cloud's SDK surfaces these either as HTTP 409 conflicts or as
    text payloads mentioning the entity. We check both so callers can
    swallow the race condition safely.
    """
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status in (409,):
        return True

    message = str(exc).lower()
    if entity.lower() in message and any(marker in message for marker in _ALREADY_EXISTS_MARKERS):
        return True
    return any(marker in message for marker in _ALREADY_EXISTS_MARKERS)


async def ensure_user_and_thread_exists(
    *,
    zep_client: Zep,
    user_id: str,
    thread_id: str,
    user: str,
) -> None:
    """Make sure both a Zep user and its thread exist, creating them if needed.

    Idempotent: if a concurrent request already created either entity, the
    resulting "already exists" error from Zep is swallowed and logged.
    """
    # 1) Ensure user exists.
    try:
        await asyncio.to_thread(
            zep_client.user.get,
            user_id=user_id,
        )
    except Exception:
        try:
            await asyncio.to_thread(
                zep_client.user.add,
                user_id=user_id,
                first_name=user,
            )
            logger.info("Zep user ensured: user_id=%s", user_id)
        except Exception as exc:
            if is_already_exists_error(exc, entity="user"):
                logger.info("Zep user already exists: user_id=%s", user_id)
            else:
                raise

    # 2) Ensure thread exists (after user).
    try:
        await asyncio.to_thread(
            _thread_get,
            zep_client,
            thread_id=thread_id,
        )
    except Exception:
        try:
            await asyncio.to_thread(
                zep_client.thread.create,
                thread_id=thread_id,
                user_id=user_id,
            )
            logger.info(
                "Zep thread ensured: thread_id=%s user_id=%s", thread_id, user_id
            )
        except Exception as exc:
            if is_already_exists_error(exc, entity="thread"):
                logger.info(
                    "Zep thread already exists: thread_id=%s user_id=%s",
                    thread_id,
                    user_id,
                )
            else:
                raise


def _thread_get(zep_client: Any, *, thread_id: str) -> Any:
    """Fetch a thread, using ``lastn=1`` when the SDK supports it."""
    try:
        return zep_client.thread.get(thread_id=thread_id, lastn=1)
    except TypeError:
        return zep_client.thread.get(thread_id=thread_id)
