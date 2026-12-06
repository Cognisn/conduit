"""Live: Amazon Bedrock (bedrock-runtime) in every authentication mode, residency, and Q0004.

Runs only with ``-m integration`` and the variables each test's needs name.
"""

from __future__ import annotations

import secrets

import pytest

from conduit.core.catalogue import default_catalogue
from conduit.core.residency import ResidencyScope
from conduit.core.types import (
    CacheBreakpoint,
    Message,
    StopReason,
    TextBlock,
    ToolResultBlock,
)
from tests.live import needs
from tests.live.harness import (
    LOOKUP_TOOL,
    assert_usage,
    cache_prefix,
    check_caching,
    check_chat,
    check_residency_refusal,
    check_tools,
    in_region_policy,
    started,
)
from tests.live.needs import live_env, value
from tests.live.report import REPORT, Verdict
from tests.live.targets import (
    BEDROCK_AUTH_MODES,
    Target,
    bedrock_settings,
    default_bedrock_model,
    first_bedrock_auth,
    regions_list,
)

pytestmark = pytest.mark.integration

#: Each authentication mode and what it needs.
AUTH_NEEDS = {
    "credential_chain": needs.BEDROCK_CHAIN,
    "access_keys": needs.BEDROCK_ACCESS_KEYS,
    "short_term_from_chain": needs.BEDROCK_CHAIN,
    "short_term_from_access_keys": needs.BEDROCK_ACCESS_KEYS,
    "long_term_api_key": needs.BEDROCK_LONG_TERM_KEY,
}

#: The in-region Amazon Nova entry the tool loop with caching on runs against.
NOVA_IN_REGION = "amazon.nova-lite-v1:0"

#: The in-region (bare id) Claude entries Q0004 asks about.
IN_REGION_SONNETS = ("anthropic.claude-sonnet-4-6", "anthropic.claude-sonnet-5")


def _region() -> str:
    region = value(live_env(), "BEDROCK_REGION")
    assert region is not None  # the gate checked it
    return region


def _target(mode: str) -> Target:
    region = _region()
    model = value(live_env(), "BEDROCK_MODEL") or default_bedrock_model(region)
    if model is None:
        pytest.skip(f"no catalogued Claude profile serves {region}; set CONDUIT_LIVE_BEDROCK_MODEL")
    return Target(f"bedrock {region} {mode}", bedrock_settings(region, mode, live_env()), model)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(mode, marks=pytest.mark.live_needs(needs.BEDROCK_REGION, AUTH_NEEDS[mode]))
        for mode in BEDROCK_AUTH_MODES
    ],
)
async def test_streaming_chat_in_each_authentication_mode(mode: str) -> None:
    target = _target(mode)
    async with started(target) as binding:
        await check_chat(binding, target.subject)


@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_tool_loop_with_reasoning_state_sent_back() -> None:
    mode = first_bedrock_auth(live_env())
    assert mode is not None
    target = _target(mode)
    async with started(target) as binding:
        await check_tools(binding, target.subject)


@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_cache_point_writes_then_reads() -> None:
    mode = first_bedrock_auth(live_env())
    assert mode is not None
    target = _target(mode)
    async with started(target) as binding:
        await check_caching(binding, target.subject, explicit=True, strict=True)


@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_nova_tool_loop_with_caching_on_is_accepted_and_reads_the_cache() -> None:
    """Nova refuses a cache point in a message holding tool use or results.

    The request ends each user turn with a breakpoint, including the message of tool
    results; the mapping moves that one to the nearest earlier plain message, so the call
    is accepted and the second call reads the prefix the first one wrote.
    """
    mode = first_bedrock_auth(live_env())
    assert mode is not None
    region = _region()
    target = Target(
        f"bedrock {region} {mode}", bedrock_settings(region, mode, live_env()), NOVA_IN_REGION
    )
    prefix = cache_prefix(secrets.token_hex(8))
    system = (TextBlock(text=prefix), CacheBreakpoint())
    question = Message(
        role="user",
        content=(
            TextBlock(text="What value is stored under reference code R-1234? Use the tool."),
            CacheBreakpoint(),
        ),
    )
    async with started(target) as binding:
        first = await binding.provider.complete(
            binding.request(system=system, messages=(question,), tools=(LOOKUP_TOOL,))
        )
        calls = first.tool_uses
        assert first.stop_reason is StopReason.TOOL_USE
        assert len(calls) >= 1
        results = tuple(
            ToolResultBlock(tool_use_id=c.id, content=(TextBlock(text="The stored value is 42."),))
            for c in calls
        )
        follow_up = binding.request(
            system=system,
            messages=(
                question,
                Message(role="assistant", content=first.content),
                Message(role="user", content=(*results, CacheBreakpoint())),
            ),
            tools=(LOOKUP_TOOL,),
        )
        second = await binding.provider.complete(follow_up)
        assert_usage(second.usage)
        assert second.usage.cache_read_tokens > 0, "the call after the tool result read nothing"


@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_cross_region_profile_is_refused_under_an_in_region_policy() -> None:
    region = _region()
    mode = first_bedrock_auth(live_env())
    assert mode is not None
    profiles = [
        entry
        for entry in default_catalogue()
        if entry.provider == "bedrock"
        and entry.residency_scope is ResidencyScope.CROSS_REGION
        and region in entry.regions
    ]
    if not profiles:
        pytest.skip(f"no catalogued cross-region profile serves {region}")
    target = Target(
        f"bedrock {region} {mode}", bedrock_settings(region, mode, live_env()), profiles[0].model_id
    )
    await check_residency_refusal(target, region, target.subject)


@pytest.mark.parametrize("model", IN_REGION_SONNETS)
@pytest.mark.live_needs(needs.BEDROCK_REGION, needs.BEDROCK_ANY_AUTH)
async def test_bare_id_in_region_invocation(model: str) -> None:
    """Q0004: the bare id is invoked in each catalogued region the run covers, under an
    in-region policy for that region."""
    entry = default_catalogue().require("bedrock", model)
    mode = first_bedrock_auth(live_env())
    assert mode is not None
    covered = [
        region
        for region in regions_list(live_env(), "BEDROCK_REGIONS", "BEDROCK_REGION")
        if region in entry.regions
    ]
    if not covered:
        pytest.skip(
            f"{model} is catalogued in {', '.join(sorted(entry.regions))}; name one in "
            "CONDUIT_LIVE_BEDROCK_REGIONS"
        )
    for region in covered:
        target = Target(
            f"bedrock {region} {mode}", bedrock_settings(region, mode, live_env()), model
        )
        async with started(target, residency=in_region_policy(region)) as binding:
            await check_chat(binding, target.subject)
        REPORT.record("catalogue", target.subject, "Q0004 bare id in region", Verdict.MATCH)
