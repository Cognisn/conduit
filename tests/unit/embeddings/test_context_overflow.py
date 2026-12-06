"""Embeddings adapters reach CONTEXT_OVERFLOW through the chat adapters' classifiers.

Bedrock and the OpenAI-compatible services share their chat adapter's classifier.
Ollama's /api/embed is sent ``truncate: false``, so an input longer than the context
length is refused with 400 and "the input length exceeds the context length": its
failure function reads the body for that, and only on a 4xx. Every message here is
synthetic, and none reaches the error.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from conduit.core.errors import ProviderError, ProviderFailure
from conduit.embeddings import EmbeddingRequest
from conduit.providers.ollama.mapping import failure_for_response
from tests.unit.embeddings import recordings
from tests.unit.embeddings.recordings import TEXTS
from tests.unit.embeddings.test_remote import (
    OPENAI,
    FakeBedrock,
    FakeOpenAI,
    _ollama,
    _registry,
    _titan,
)

OVERFLOW = ProviderFailure.CONTEXT_OVERFLOW
MARKER = "SECRET-MARKER"
OLLAMA_TEXT = f"the input length exceeds the context length {MARKER}"


def _clean(error: ProviderError, caplog: pytest.LogCaptureFixture) -> None:
    assert error.__cause__ is None and error.__context__ is None
    assert str(error) == f"model provider call failed: {error.failure.value}"
    assert MARKER not in repr(error.args)
    assert MARKER not in caplog.text


class BedrockError(Exception):
    def __init__(self, code: str, status: int, message: str) -> None:
        super().__init__(message)
        self.response = {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


async def test_bedrock_shares_the_chat_classifier(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    error = BedrockError("ValidationException", 400, f"prompt is too long {MARKER}")
    embedder = await _titan(FakeBedrock(error=error))
    with pytest.raises(ProviderError) as caught:
        await embedder.embed(EmbeddingRequest(model=recordings.TITAN, texts=TEXTS))
    assert caught.value.failure is OVERFLOW
    _clean(caught.value, caplog)


class OpenAIError(Exception):
    def __init__(self, status: int, code: str | None) -> None:
        super().__init__(f"synthetic provider text {MARKER}")
        self.status_code = status
        self.code = code


@pytest.mark.parametrize(
    ("status", "code", "failure"),
    [
        (400, "context_length_exceeded", OVERFLOW),
        (400, None, ProviderFailure.REJECTED),
        (429, "context_length_exceeded", ProviderFailure.UNAVAILABLE),
    ],
)
async def test_openai_shares_the_chat_classifier(
    status: int, code: str | None, failure: ProviderFailure, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    embedder = await _registry().build_embedder(
        "openai", OPENAI, client=FakeOpenAI(error=OpenAIError(status, code))
    )
    with pytest.raises(ProviderError) as caught:
        await embedder.embed(EmbeddingRequest(model=recordings.OPENAI, texts=TEXTS))
    assert caught.value.failure is failure
    _clean(caught.value, caplog)


@pytest.mark.parametrize(
    ("status", "body", "failure"),
    [
        (400, {"error": OLLAMA_TEXT}, OVERFLOW),
        (400, {"error": OLLAMA_TEXT.upper()}, OVERFLOW),
        (400, {"error": f"invalid input type {MARKER}"}, ProviderFailure.REJECTED),
        (400, {"error": 42}, ProviderFailure.REJECTED),
        (400, {"message": OLLAMA_TEXT}, ProviderFailure.REJECTED),
        (404, {"error": f"model not found {MARKER}"}, ProviderFailure.REJECTED),
        (500, {"error": OLLAMA_TEXT}, ProviderFailure.UNAVAILABLE),
        (503, {"error": OLLAMA_TEXT}, ProviderFailure.UNAVAILABLE),
        (429, {"error": OLLAMA_TEXT}, ProviderFailure.UNAVAILABLE),
        (504, {"error": OLLAMA_TEXT}, ProviderFailure.TIMEOUT),
        (408, {"error": OLLAMA_TEXT}, ProviderFailure.TIMEOUT),
    ],
)
async def test_ollama_reads_the_refusal_on_a_client_error_only(
    status: int, body: dict[str, Any], failure: ProviderFailure, caplog: pytest.LogCaptureFixture
) -> None:
    httpx = pytest.importorskip("httpx")
    caplog.set_level(logging.DEBUG)

    def handler(request: Any) -> Any:
        return httpx.Response(status, json=body)

    embedder = await _ollama(handler)
    with pytest.raises(ProviderError) as caught:
        await embedder.embed(EmbeddingRequest(model=recordings.OLLAMA, texts=TEXTS))
    assert caught.value.failure is failure
    _clean(caught.value, caplog)


async def test_ollama_a_body_that_is_not_json_stays_rejected(
    caplog: pytest.LogCaptureFixture,
) -> None:
    httpx = pytest.importorskip("httpx")

    def handler(request: Any) -> Any:
        return httpx.Response(400, content=OLLAMA_TEXT.encode())

    embedder = await _ollama(handler)
    with pytest.raises(ProviderError) as caught:
        await embedder.embed(EmbeddingRequest(model=recordings.OLLAMA, texts=TEXTS))
    assert caught.value.failure is ProviderFailure.REJECTED
    _clean(caught.value, caplog)


@pytest.mark.parametrize(
    ("body", "failure"),
    [
        (b'{"error": "the input length exceeds the context length"}', OVERFLOW),
        (b"\xff\xfe not text", ProviderFailure.REJECTED),
        (b"[]", ProviderFailure.REJECTED),
        (None, ProviderFailure.REJECTED),
        ("not bytes", ProviderFailure.REJECTED),
    ],
)
def test_the_ollama_failure_function(body: object, failure: ProviderFailure) -> None:
    assert failure_for_response(400, body) is failure
