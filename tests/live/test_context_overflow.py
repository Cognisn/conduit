"""Live: a prompt longer than the model's context window is ``context_overflow``.

Each check sends a synthetic prompt a few thousand tokens over the catalogued window of
the run's model, with a small output budget, and expects ``ProviderError`` with
``ProviderFailure.CONTEXT_OVERFLOW``, on a call and on a stream. A provider that answers
otherwise is recorded as a mismatch with the failure class it gave (never its text).

Ollama chat is recorded, not asserted: the server drops the oldest messages to fit
``num_ctx`` and answers, so it reports no overflow. Its embeddings are sent
``truncate: false`` and are refused.
"""

from __future__ import annotations

import pytest

from conduit.core.catalogue import default_catalogue
from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.runtime import TaskBinding
from conduit.embeddings.runtime import EmbeddingBinding
from tests.live import needs
from tests.live import test_anthropic as anthropic
from tests.live import test_bedrock as bedrock
from tests.live import test_bedrock_mantle as mantle
from tests.live import test_gemini_ollama as gemini_ollama
from tests.live import test_openai_compat as openai_compat
from tests.live.harness import ask, started, started_embeddings
from tests.live.needs import live_env, value
from tests.live.report import REPORT, Verdict
from tests.live.targets import (
    Target,
    bedrock_settings,
    first_bedrock_auth,
    offered_in,
    ollama_settings,
)

pytestmark = pytest.mark.integration

OVERFLOW = ProviderFailure.CONTEXT_OVERFLOW
AREA = "context-overflow"
#: Tokens past the window: enough that no tokeniser counts the prompt as fitting.
MARGIN = 5_000
#: The output budget asked for, so that only the input can be over the window.
OUTPUT_BUDGET = 16
TITAN_V2 = "amazon.titan-embed-text-v2:0"
#: Titan V2 takes 8,192 tokens and 50,000 characters: digits and spaces go over the
#: first and stay under the second.
TITAN_OVER_TOKENS = "1 " * 24_000


def over_long(window: int) -> str:
    """Synthetic text of at least ``window + MARGIN`` tokens on any tokeniser."""
    return "lorem " * (window + MARGIN)


async def _failure_of_call(binding: TaskBinding, text: str) -> ProviderFailure | None:
    request = binding.request(messages=ask(text), max_output_tokens=OUTPUT_BUDGET)
    try:
        await binding.provider.complete(request)
    except ProviderError as error:
        return error.failure
    return None


async def _failure_of_stream(binding: TaskBinding, text: str) -> ProviderFailure | None:
    request = binding.request(messages=ask(text), max_output_tokens=OUTPUT_BUDGET)
    try:
        async for _ in binding.provider.stream(request):
            pass
    except ProviderError as error:
        return error.failure
    return None


def _record(subject: str, check: str, failure: ProviderFailure | None) -> None:
    found = "accepted" if failure is None else f"ProviderError({failure.value})"
    verdict = Verdict.MATCH if failure is OVERFLOW else Verdict.MISMATCH
    REPORT.record(AREA, subject, check, verdict, found)


async def check_overflow(target: Target) -> None:
    """A call and a stream over the window both fail as ``context_overflow``."""
    async with started(target) as binding:
        text = over_long(binding.assignment.entry.context_window)
        called = await _failure_of_call(binding, text)
        _record(target.subject, "call over the window", called)
        streamed = await _failure_of_stream(binding, text)
        _record(target.subject, "stream over the window", streamed)
    assert called is OVERFLOW, f"a call over the window gave {called}"
    assert streamed is OVERFLOW, f"a stream over the window gave {streamed}"


async def check_embedding_overflow(target: Target, text: str) -> None:
    async with started_embeddings(target) as binding:
        failure = await _failure_of_embed(binding, text)
    _record(target.subject, "embed over the context", failure)
    assert failure is OVERFLOW, f"an embedding over the context gave {failure}"


async def _failure_of_embed(binding: EmbeddingBinding, text: str) -> ProviderFailure | None:
    try:
        await binding.embed([text])
    except ProviderError as error:
        return error.failure
    return None


# Bedrock --------------------------------------------------------------------------------


@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_bedrock() -> None:
    mode = first_bedrock_auth(live_env())
    assert mode is not None  # the gate checked it
    await check_overflow(bedrock._target(mode))


@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_bedrock_titan_embeddings() -> None:
    region = value(live_env(), "BEDROCK_REGION")
    mode = first_bedrock_auth(live_env())
    assert region is not None and mode is not None
    if not offered_in(default_catalogue().require("bedrock", TITAN_V2), region):
        pytest.skip(f"{TITAN_V2} is not catalogued in {region}")
    target = Target(
        f"bedrock {region} {mode}", bedrock_settings(region, mode, live_env()), TITAN_V2
    )
    await check_embedding_overflow(target, TITAN_OVER_TOKENS)


@pytest.mark.live_needs(needs.MANTLE_REGION, needs.MANTLE_ANY_AUTH)
async def test_bedrock_mantle() -> None:
    await check_overflow(mantle._target())


# Anthropic ------------------------------------------------------------------------------


@pytest.mark.live_needs(needs.ANTHROPIC_DIRECT)
async def test_anthropic_direct() -> None:
    await check_overflow(anthropic._direct())


@pytest.mark.parametrize("entra", anthropic.FOUNDRY_AUTH)
async def test_anthropic_foundry(entra: bool) -> None:
    await check_overflow(anthropic._foundry(entra))


# OpenAI-compatible ----------------------------------------------------------------------


@pytest.mark.live_needs(needs.OPENAI)
async def test_openai() -> None:
    await check_overflow(openai_compat._openai())


@pytest.mark.live_needs(needs.XAI)
async def test_xai() -> None:
    await check_overflow(openai_compat._xai())


@pytest.mark.parametrize("entra", openai_compat.FOUNDRY_AUTH)
async def test_foundry_openai(entra: bool) -> None:
    await check_overflow(openai_compat._foundry(entra, "openai"))


# Gemini ---------------------------------------------------------------------------------


@pytest.mark.live_needs(needs.GEMINI)
async def test_gemini() -> None:
    """Gemini documents no context-window refusal: this shows what it does."""
    await check_overflow(gemini_ollama._gemini())


# Ollama ---------------------------------------------------------------------------------


@pytest.mark.live_needs(needs.OLLAMA)
async def test_ollama_chat_reports_no_overflow() -> None:
    """Ollama drops the oldest messages to fit ``num_ctx``: recorded as a finding."""
    target = gemini_ollama._ollama()
    num_ctx = target.provider["num_ctx"]
    async with started(target) as binding:
        failure = await _failure_of_call(binding, over_long(num_ctx))
    found = "accepted" if failure is None else f"ProviderError({failure.value})"
    REPORT.record(AREA, target.subject, "chat over num_ctx", Verdict.FINDING, found)


@pytest.mark.live_needs(needs.OLLAMA)
async def test_ollama_embeddings() -> None:
    model = value(live_env(), "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    assert model is not None
    target = Target("ollama", ollama_settings(live_env()), model)
    window = max(
        default_catalogue().require("ollama", model).context_window, target.provider["num_ctx"]
    )
    await check_embedding_overflow(target, over_long(window))
