"""A Bedrock refusal of a prompt longer than the context window is CONTEXT_OVERFLOW.

Bedrock refuses with ``ValidationException`` (400), on a call or as a
``validationException`` event in a stream, and passes the model provider's own text
through. The texts recognised are those a live probe showed for each model family.
Messages here are synthetic, in those shapes. Nothing else becomes CONTEXT_OVERFLOW:
another validation error, an output-limit refusal, overflow-like text under another
code, a 429, a 5xx or a timeout. The text is read only in the error module.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import pytest

from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.streaming import TextDelta
from conduit.providers.bedrock.errors import classify

from .test_errors import ClientError, EventStreamError
from .test_provider import REQUEST, ScriptedRuntime, built

OVERFLOW = ProviderFailure.CONTEXT_OVERFLOW
MARKER = "SECRET-MARKER"
TOO_LONG = f"prompt is too long: 200001 tokens > 200000 maximum {MARKER}"
OUTPUT_LIMIT = f"The maximum tokens you requested exceeds the model limit of 4096 {MARKER}"
OTHER = f"A conversation must start with a user message. {MARKER}"


#: One synthetic refusal per model family, in the shape a live probe showed (7 December
#: 2026, ap-southeast-2): Claude, Nova, Mistral, the vLLM-served families (Qwen,
#: DeepSeek) and gpt-oss. Bedrock prefixes each with "The model returned the following
#: errors: ".
FAMILIES = [
    f"The model returned the following errors: prompt is too long: 200100 tokens > 200000 "
    f"maximum {MARKER}",
    f"The model returned the following errors: Input Tokens Exceeded: Number of input tokens "
    f"exceeds maximum length. Please update the input to try again. {MARKER}",
    f"The model returned the following errors: This model's maximum context length is 32000 "
    f"tokens. Please reduce the length of the prompt {MARKER}",
    f"The model returned the following errors: ErrorEvent {{ error: APIError {{ type: "
    f'"BadRequestError", code: Some(400), message: "This model\'s maximum context length is '
    f"40960 tokens. However, you requested 16 output tokens and your prompt contains at "
    f'least 40961 input tokens {MARKER}" }} }}',
    f"The model returned the following errors: ErrorEvent {{ error: APIError {{ type: "
    f'"BadRequestError", code: Some(400), message: "Input length (133000) exceeds model\'s '
    f'maximum context length (131072).", param: None }} }} {MARKER}',
    # Titan Text Embeddings V2, over its token limit but under its character limit.
    f"400 Bad Request: Too many input tokens. Max input tokens: 8192, request input token "
    f"count: 24001 {MARKER}",
]
#: Bedrock's schema check on an embedding model's input length in characters: generic
#: request validation, so it stays REJECTED.
SCHEMA_LENGTH = (
    f"Malformed input request: expected maxLength: 50000, actual: 120000, please reformat "
    f"your input and try again. {MARKER}"
)
#: Bedrock's own output-limit refusal, the same for every family the probe tried.
BEDROCK_OUTPUT_LIMIT = (
    f"The maximum tokens you requested exceeds the model limit of 64000. Try again with a "
    f"maximum tokens value that is lower than 64000. {MARKER}"
)


class TestFamilies:
    @pytest.mark.parametrize("message", FAMILIES)
    def test_each_familys_refusal_is_an_overflow(self, message: str) -> None:
        assert classify(ClientError("ValidationException", 400, message)) is OVERFLOW

    @pytest.mark.parametrize("message", FAMILIES)
    def test_each_familys_text_on_a_server_error_is_unavailable(self, message: str) -> None:
        assert classify(ClientError("ValidationException", 500, message)) is (
            ProviderFailure.UNAVAILABLE
        )

    @pytest.mark.parametrize("message", [BEDROCK_OUTPUT_LIMIT, SCHEMA_LENGTH])
    def test_output_limit_and_schema_refusals_stays_rejected(self, message: str) -> None:
        assert classify(ClientError("ValidationException", 400, message)) is (
            ProviderFailure.REJECTED
        )

    @pytest.mark.parametrize(
        "message",
        [
            "Input is too long for requested model.",
            "The context length of this model is unknown.",
            "maximum context length",
            "Input length exceeds the limit.",
        ],
    )
    def test_near_misses_stay_rejected(self, message: str) -> None:
        assert classify(ClientError("ValidationException", 400, message)) is (
            ProviderFailure.REJECTED
        )


class TestClassification:
    @pytest.mark.parametrize("code", ["ValidationException", "validationException"])
    def test_a_prompt_too_long_is_an_overflow(self, code: str) -> None:
        assert classify(ClientError(code, 400, TOO_LONG)) is OVERFLOW

    def test_a_stream_validation_event_is_an_overflow(self) -> None:
        error = EventStreamError("validationException", 400, TOO_LONG)
        error.response["ResponseMetadata"] = {}
        assert classify(error) is OVERFLOW

    def test_the_match_ignores_case(self) -> None:
        assert classify(ClientError("ValidationException", 400, "Prompt is TOO long")) is (OVERFLOW)

    @pytest.mark.parametrize("message", [OTHER, OUTPUT_LIMIT, ""])
    def test_any_other_validation_error_stays_rejected(self, message: str) -> None:
        assert classify(ClientError("ValidationException", 400, message)) is (
            ProviderFailure.REJECTED
        )

    def test_a_message_that_is_not_text_stays_rejected(self) -> None:
        error = ClientError("ValidationException", 400)
        error.response["Error"]["Message"] = 42
        assert classify(error) is ProviderFailure.REJECTED

    @pytest.mark.parametrize(
        ("code", "status"),
        [("AccessDeniedException", 403), ("ResourceNotFoundException", 404), ("Other", 400)],
    )
    def test_overflow_text_under_another_code_stays_rejected(self, code: str, status: int) -> None:
        assert classify(ClientError(code, status, TOO_LONG)) is ProviderFailure.REJECTED

    @pytest.mark.parametrize(
        ("code", "status", "failure"),
        [
            ("ValidationException", 429, ProviderFailure.UNAVAILABLE),
            ("ValidationException", 500, ProviderFailure.UNAVAILABLE),
            ("ValidationException", 503, ProviderFailure.UNAVAILABLE),
            ("ValidationException", 408, ProviderFailure.TIMEOUT),
            ("ThrottlingException", 429, ProviderFailure.UNAVAILABLE),
            ("ModelErrorException", 424, ProviderFailure.UNAVAILABLE),
            ("modelStreamErrorException", 424, ProviderFailure.UNAVAILABLE),
            ("ModelTimeoutException", 408, ProviderFailure.TIMEOUT),
            ("InternalServerException", 500, ProviderFailure.UNAVAILABLE),
        ],
    )
    def test_overflow_text_is_never_an_overflow_off_a_client_error(
        self, code: str, status: int, failure: ProviderFailure
    ) -> None:
        assert classify(ClientError(code, status, TOO_LONG)) is failure


class TestThroughTheAdapter:
    @pytest.mark.parametrize("streaming", [True, False])
    async def test_a_call_refusal_leaves_as_a_clean_overflow(
        self, streaming: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        runtime = ScriptedRuntime(error=ClientError("ValidationException", 400, TOO_LONG))
        provider, sink = await built(runtime, use_converse_stream=streaming)
        with pytest.raises(ProviderError) as raised:
            await provider.complete(REQUEST)
        assert raised.value.failure is OVERFLOW
        assert str(raised.value) == "model provider call failed: context_overflow"
        assert raised.value.__cause__ is None and raised.value.__context__ is None
        assert MARKER not in repr(raised.value.args)
        assert MARKER not in repr(sink.events)
        assert MARKER not in caplog.text

    async def test_a_validation_event_in_the_stream_leaves_as_a_clean_overflow(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)

        def stream() -> Iterator[Any]:
            yield {"contentBlockDelta": {"delta": {"text": "par"}, "contentBlockIndex": 0}}
            raise EventStreamError("validationException", 400, TOO_LONG)

        provider, sink = await built(ScriptedRuntime(stream()))
        seen: list[Any] = []
        with pytest.raises(ProviderError) as raised:
            async for event in provider.stream(REQUEST):
                seen.append(event)
        assert seen == [TextDelta(text="par")]
        assert raised.value.failure is OVERFLOW
        assert raised.value.__cause__ is None and raised.value.__context__ is None
        assert MARKER not in repr(sink.events)
        assert MARKER not in caplog.text

    async def test_another_validation_error_stays_rejected(self) -> None:
        runtime = ScriptedRuntime(error=ClientError("ValidationException", 400, OTHER))
        provider, _ = await built(runtime)
        with pytest.raises(ProviderError) as raised:
            await provider.complete(REQUEST)
        assert raised.value.failure is ProviderFailure.REJECTED
