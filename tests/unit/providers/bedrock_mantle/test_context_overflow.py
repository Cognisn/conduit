"""bedrock-mantle speaks the Anthropic Messages API, so its context-window refusal is
recognised by the anthropic adapter's classifier: CONTEXT_OVERFLOW on a call and on a
stream ``error`` event, and nothing else. Messages are synthetic."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from conduit.core.catalogue import default_catalogue
from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.types import Message, ModelRequest
from conduit.providers.bedrock_mantle import BedrockMantleProvider

from ..anthropic.fakes import assert_clean, message_start, scripted_client, usage
from ..anthropic.test_context_overflow import (
    MARKER,
    OTHER,
    TOO_LONG,
    BadRequestError,
    OverloadedError,
    body,
)

REQUEST = ModelRequest(
    model="anthropic.claude-sonnet-5", messages=(Message.user("hi"),), max_output_tokens=64
)


async def _raised(client: Any) -> ProviderError:
    provider = BedrockMantleProvider(client, name="mantle", catalogue=default_catalogue())
    with pytest.raises(ProviderError) as raised:
        async for _ in provider.stream(REQUEST):
            pass
    return raised.value


async def test_a_call_refusal_is_a_clean_overflow(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    error = await _raised(
        scripted_client(BadRequestError("invalid_request_error", TOO_LONG, status_code=400))
    )
    assert error.failure is ProviderFailure.CONTEXT_OVERFLOW
    assert_clean(error, MARKER)
    assert MARKER not in caplog.text


async def test_a_stream_error_event_is_an_overflow() -> None:
    events = [message_start(usage(5)), body("invalid_request_error", TOO_LONG)]
    error = await _raised(scripted_client(events))
    assert error.failure is ProviderFailure.CONTEXT_OVERFLOW
    assert_clean(error, MARKER)


async def test_another_bad_request_stays_rejected() -> None:
    error = await _raised(
        scripted_client(BadRequestError("invalid_request_error", OTHER, status_code=400))
    )
    assert error.failure is ProviderFailure.REJECTED


async def test_overflow_text_on_an_overload_is_unavailable() -> None:
    error = await _raised(
        scripted_client(OverloadedError("invalid_request_error", TOO_LONG, status_code=529))
    )
    assert error.failure is ProviderFailure.UNAVAILABLE
