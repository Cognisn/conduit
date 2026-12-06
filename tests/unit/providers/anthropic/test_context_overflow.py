"""A Messages API refusal of a prompt longer than the context window is CONTEXT_OVERFLOW.

The API answers it with 400 ``invalid_request_error`` and the text "prompt is too long",
on a call and as a stream ``error`` event. Every message here is synthetic, written in
that shape. Nothing else becomes CONTEXT_OVERFLOW: another bad request, an output-limit
refusal, or overflow-like text on a 429, a 5xx or a broken stream. The text is read
only inside the adapter's error module, to choose the class.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from conduit.core.catalogue import default_catalogue
from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.types import Message, ModelRequest
from conduit.providers.anthropic import AnthropicProvider
from conduit.providers.anthropic.errors import failure_for, failure_for_stream_error

from . import fakes
from .fakes import assert_clean, message_start, scripted_client, usage

OVERFLOW = ProviderFailure.CONTEXT_OVERFLOW
MARKER = "SECRET-MARKER"
TOO_LONG = f"prompt is too long: 1048577 tokens > 1000000 maximum {MARKER}"
OUTPUT_LIMIT = (
    f"max_tokens: 200000 > 128000, which is the maximum allowed number of output tokens "
    f"for this model {MARKER}"
)
OTHER = f"messages: roles must alternate between user and assistant {MARKER}"


def body(error_type: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}


class StatusError(fakes.APIStatusError):
    """An SDK status error carrying the API's JSON body, as the SDK's does."""

    def __init__(self, error_type: str, message: str, *, status_code: int) -> None:
        super().__init__(f"Error code: {status_code} - {message}", status_code=status_code)
        self.body = body(error_type, message)


class BadRequestError(StatusError):
    pass


class RateLimitError(StatusError):
    pass


class InternalServerError(StatusError):
    pass


class OverloadedError(StatusError):
    pass


class APIError(fakes.APIError):
    """The SDK's error for an ``error`` event in a stream it reads itself."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(message)
        self.body = body(error_type, message)


class TestCallErrors:
    def test_a_prompt_too_long_is_an_overflow(self) -> None:
        error = BadRequestError("invalid_request_error", TOO_LONG, status_code=400)
        assert failure_for(error) is OVERFLOW

    def test_the_match_ignores_case(self) -> None:
        text = "Prompt Is Too Long: 210000 tokens > 200000 maximum"
        assert failure_for(BadRequestError("invalid_request_error", text, status_code=400)) is (
            OVERFLOW
        )

    def test_the_sdks_own_fields_are_read_when_it_keeps_no_body(self) -> None:
        error = fakes.BadRequestError("Error code: 400", status_code=400)
        error.type = "invalid_request_error"  # type: ignore[attr-defined]
        error.api_message = TOO_LONG  # type: ignore[attr-defined]
        assert failure_for(error) is OVERFLOW

    @pytest.mark.parametrize("message", [OTHER, OUTPUT_LIMIT, ""])
    def test_any_other_bad_request_stays_rejected(self, message: str) -> None:
        error = BadRequestError("invalid_request_error", message, status_code=400)
        assert failure_for(error) is ProviderFailure.REJECTED

    def test_overflow_text_under_another_error_type_stays_rejected(self) -> None:
        error = BadRequestError("request_too_large", TOO_LONG, status_code=413)
        assert failure_for(error) is ProviderFailure.REJECTED

    @pytest.mark.parametrize(
        ("cls", "status"),
        [
            (RateLimitError, 429),
            (InternalServerError, 500),
            (OverloadedError, 529),
            (StatusError, 503),
            (StatusError, 429),
            (StatusError, 408),
            (StatusError, 409),
        ],
    )
    def test_overflow_text_on_a_retryable_status_is_never_an_overflow(
        self, cls: type[StatusError], status: int
    ) -> None:
        error = cls("invalid_request_error", TOO_LONG, status_code=status)
        assert failure_for(error) is ProviderFailure.UNAVAILABLE

    def test_a_connection_error_is_never_an_overflow(self) -> None:
        error = fakes.APIConnectionError(TOO_LONG)
        error.body = body("invalid_request_error", TOO_LONG)  # type: ignore[attr-defined]
        assert failure_for(error) is ProviderFailure.UNAVAILABLE

    def test_a_broken_stream_is_never_an_overflow(self) -> None:
        assert failure_for(ValueError(TOO_LONG)) is ProviderFailure.PROTOCOL


class TestStreamErrors:
    def test_an_overflow_error_event_is_an_overflow(self) -> None:
        assert failure_for_stream_error("invalid_request_error", TOO_LONG) is OVERFLOW

    @pytest.mark.parametrize("message", [OTHER, OUTPUT_LIMIT, None, 42])
    def test_any_other_invalid_request_event_stays_rejected(self, message: object) -> None:
        assert failure_for_stream_error("invalid_request_error", message) is (
            ProviderFailure.REJECTED
        )

    @pytest.mark.parametrize(
        "error_type", ["overloaded_error", "api_error", "rate_limit_error", "timeout_error"]
    )
    def test_overflow_text_on_a_retryable_event_is_unavailable(self, error_type: str) -> None:
        assert failure_for_stream_error(error_type, TOO_LONG) is ProviderFailure.UNAVAILABLE

    def test_an_sdk_error_for_an_error_event_is_an_overflow(self) -> None:
        assert failure_for(APIError("invalid_request_error", TOO_LONG)) is OVERFLOW

    def test_an_sdk_error_for_a_retryable_event_is_not_an_overflow(self) -> None:
        error = APIError("overloaded_error", TOO_LONG)
        assert failure_for(error) is not OVERFLOW


def _request() -> ModelRequest:
    return ModelRequest(
        model="claude-sonnet-5-5", messages=(Message.user("hello"),), max_output_tokens=256
    )


def _provider(client: Any) -> AnthropicProvider:
    return AnthropicProvider(client, name="claude", catalogue=default_catalogue())


async def _raised(client: Any) -> ProviderError:
    with pytest.raises(ProviderError) as raised:
        async for _ in _provider(client).stream(_request()):
            pass
    return raised.value


class TestThroughTheAdapter:
    async def test_a_call_refusal_leaves_as_a_clean_overflow(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        error = await _raised(
            scripted_client(BadRequestError("invalid_request_error", TOO_LONG, status_code=400))
        )
        assert error.failure is OVERFLOW
        assert str(error) == "model provider call failed: context_overflow"
        assert_clean(error, MARKER)
        assert MARKER not in caplog.text

    async def test_a_stream_error_event_leaves_as_a_clean_overflow(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        events = [message_start(usage(5)), body("invalid_request_error", TOO_LONG)]
        error = await _raised(scripted_client(events))
        assert error.failure is OVERFLOW
        assert_clean(error, MARKER)
        assert MARKER not in caplog.text

    async def test_an_sdk_raised_stream_error_leaves_as_a_clean_overflow(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        events: list[dict[str, Any] | BaseException] = [
            message_start(usage(5)),
            APIError("invalid_request_error", TOO_LONG),
        ]
        error = await _raised(scripted_client(events))
        assert error.failure is OVERFLOW
        assert_clean(error, MARKER)
        assert MARKER not in caplog.text

    async def test_another_bad_request_stays_rejected_through_the_adapter(self) -> None:
        error = await _raised(
            scripted_client(BadRequestError("invalid_request_error", OTHER, status_code=400))
        )
        assert error.failure is ProviderFailure.REJECTED
        assert_clean(error, MARKER)
