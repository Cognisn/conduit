"""An OpenAI-compatible refusal of a prompt longer than the context window is
CONTEXT_OVERFLOW, recognised by its error code ``context_length_exceeded`` on a 4xx.

The code is OpenAI's own ("The request exceeds the model's context window"), and
Microsoft Foundry's OpenAI v1 endpoint uses it too. Nothing else is CONTEXT_OVERFLOW:
another code, an output-limit refusal, the code on a 408, 429 or 5xx, or the code in an
error raised part-way through a stream (no status). Messages here are synthetic.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.types import Message
from conduit.providers.openai_compat.errors import classify
from tests.unit.providers.openai_compat import recordings
from tests.unit.providers.openai_compat.fakes import FakeClient
from tests.unit.providers.openai_compat.test_provider import FOUNDRY, OPENAI, XAI, _build, _request

OVERFLOW = ProviderFailure.CONTEXT_OVERFLOW
MARKER = "SECRET-MARKER"
TEXT = f"This model's maximum context length is 400000 tokens. {MARKER}"
CODE = "context_length_exceeded"

APIError = type("APIError", (Exception,), {})
APIStatusError = type("APIStatusError", (APIError,), {})


def _error(name: str, base: type[Exception] = APIStatusError, **attributes: Any) -> Exception:
    error: Exception = type(name, (base,), {})(TEXT)
    for key, value in attributes.items():
        setattr(error, key, value)
    return error


class TestClassification:
    @pytest.mark.parametrize("status", [400, 413, 422])
    def test_the_code_on_a_client_error_is_an_overflow(self, status: int) -> None:
        error = _error("BadRequestError", status_code=status, code=CODE)
        assert classify(error) is OVERFLOW

    @pytest.mark.parametrize(
        "code", [None, "invalid_value", "string_above_max_length", "CONTEXT_LENGTH", 400]
    )
    def test_any_other_code_stays_rejected(self, code: object) -> None:
        error = _error("BadRequestError", status_code=400, code=code)
        assert classify(error) is ProviderFailure.REJECTED

    def test_an_output_limit_refusal_stays_rejected(self) -> None:
        error = _error("BadRequestError", status_code=400, code="invalid_value", param="max_tokens")
        assert classify(error) is ProviderFailure.REJECTED

    @pytest.mark.parametrize(
        ("name", "status", "failure"),
        [
            ("RateLimitError", 429, ProviderFailure.UNAVAILABLE),
            ("InternalServerError", 500, ProviderFailure.UNAVAILABLE),
            ("InternalServerError", 503, ProviderFailure.UNAVAILABLE),
            ("APIStatusError", 408, ProviderFailure.TIMEOUT),
        ],
    )
    def test_the_code_off_a_client_error_is_never_an_overflow(
        self, name: str, status: int, failure: ProviderFailure
    ) -> None:
        assert classify(_error(name, status_code=status, code=CODE)) is failure

    def test_the_code_in_a_stream_error_without_a_status_is_not_an_overflow(self) -> None:
        assert classify(_error("APIError", APIError, code=CODE)) is ProviderFailure.UNAVAILABLE

    def test_the_code_on_a_timeout_is_a_timeout(self) -> None:
        assert classify(_error("APITimeoutError", code=CODE)) is ProviderFailure.TIMEOUT

    def test_the_content_filter_is_still_refused(self) -> None:
        error = _error("BadRequestError", status_code=400, code="content_filter")
        assert classify(error) is ProviderFailure.REFUSED


class TestThroughTheAdapter:
    @pytest.mark.parametrize(
        ("settings", "model"), [(OPENAI, "gpt-5"), (XAI, "grok-4.3"), (FOUNDRY, "gpt-5")]
    )
    async def test_a_refusal_leaves_as_a_clean_overflow(
        self, settings: dict[str, Any], model: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        error = _error("BadRequestError", status_code=400, code=CODE)
        client = FakeClient(recordings.load("openai-text-cached"), create_error=error)
        provider = await _build(settings, client)
        with pytest.raises(ProviderError) as raised:
            await provider.complete(_request(model, Message.user("Say hello.")))
        assert raised.value.failure is OVERFLOW
        assert str(raised.value) == "model provider call failed: context_overflow"
        assert raised.value.__cause__ is None and raised.value.__context__ is None
        assert MARKER not in repr(raised.value.args)
        assert MARKER not in caplog.text
