from __future__ import annotations

import logging

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_fixed


def is_retryable_openai_error(exc: BaseException) -> bool:
    """Return True when an OpenAI exception should be retried."""
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return False
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        status_code = getattr(exc, "status_code", None)
        return isinstance(status_code, int) and status_code >= 500
    return False


def openai_retry(logger: logging.Logger):
    """Retry decorator for retryable OpenAI failures."""
    return retry(
        stop=stop_after_attempt(2),
        wait=wait_fixed(3),
        retry=retry_if_exception(is_retryable_openai_error),
        reraise=True,
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
