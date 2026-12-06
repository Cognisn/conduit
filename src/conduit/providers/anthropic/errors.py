"""Classifying failures from the anthropic SDK without importing it.

The SDK is imported only inside the factory's ``create_client``, so errors are matched
by the names of their classes (and the HTTP status they carry). The SDK's messages can
echo request content, so only the failure class leaves this adapter.

A prompt longer than the model's context window is refused with ``invalid_request_error``
and the text "prompt is too long", with no error code of its own. That one case is
``CONTEXT_OVERFLOW``: the error's message is compared with a fixed pattern here, only to
choose the class, and goes no further. A retryable status (429, 5xx and the others
below) is never an overflow, and nor is any other ``invalid_request_error``, an
output-limit refusal included.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from conduit.core.errors import ProviderFailure

_TIMEOUT = frozenset({"APITimeoutError", "DeadlineExceededError"})
_UNAVAILABLE = frozenset(
    {
        "APIConnectionError",
        "RateLimitError",
        "InternalServerError",
        "OverloadedError",
        "ServiceUnavailableError",
    }
)
_SDK_BASES = frozenset({"AnthropicError", "APIError", "APIStatusError"})
_RETRYABLE_STATUS = frozenset({408, 409, 429})

#: Error types the Messages API reports inside a stream (``event: error``).
_UNAVAILABLE_STREAM_ERRORS = frozenset(
    {"overloaded_error", "api_error", "rate_limit_error", "timeout_error"}
)

# A context-window refusal: 400 invalid_request_error, "prompt is too long", on every
# model (https://platform.claude.com/docs/en/build-with-claude/context-windows, "Context
# window overflow behavior"; https://platform.claude.com/docs/en/api/errors).
_OVERFLOW_TYPE = "invalid_request_error"
_OVERFLOW_PATTERN = re.compile(r"\bprompt is too long\b", re.IGNORECASE)


def _overflow(error_type: object, message: object) -> bool:
    """Whether an error's type and message are a context-window refusal."""
    return (
        error_type == _OVERFLOW_TYPE
        and isinstance(message, str)
        and _OVERFLOW_PATTERN.search(message) is not None
    )


def _type_and_message(error: BaseException) -> tuple[object, object]:
    """The API's ``error.type`` and ``error.message``, from the SDK error's body, else
    from the fields the SDK sets from it."""
    body = getattr(error, "body", None)
    detail = body.get("error") if isinstance(body, Mapping) else None
    if isinstance(detail, Mapping):
        return detail.get("type"), detail.get("message")
    return getattr(error, "type", None), getattr(error, "api_message", None)


def failure_for(error: BaseException) -> ProviderFailure:
    """The failure class for an exception raised by the SDK or by reading its stream."""
    names = {cls.__name__ for cls in type(error).__mro__}
    # APITimeoutError is a kind of APIConnectionError, so timeouts are checked first.
    if names & _TIMEOUT or isinstance(error, TimeoutError):
        return ProviderFailure.TIMEOUT
    if names & _UNAVAILABLE:
        return ProviderFailure.UNAVAILABLE
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and (status >= 500 or status in _RETRYABLE_STATUS):
        return ProviderFailure.UNAVAILABLE
    if names & _SDK_BASES or isinstance(status, int):
        # Only a refusal reaches here: every retryable status has been answered above.
        if _overflow(*_type_and_message(error)):
            return ProviderFailure.CONTEXT_OVERFLOW
        return ProviderFailure.REJECTED
    # Anything else came from reading a stream conduit could not make sense of.
    return ProviderFailure.PROTOCOL


def failure_for_stream_error(error_type: object, message: object = None) -> ProviderFailure:
    """The failure class for an ``error`` event inside a stream, from its type and
    message (read only to recognise a context-window refusal)."""
    if error_type in _UNAVAILABLE_STREAM_ERRORS:
        return ProviderFailure.UNAVAILABLE
    if _overflow(error_type, message):
        return ProviderFailure.CONTEXT_OVERFLOW
    return ProviderFailure.REJECTED
