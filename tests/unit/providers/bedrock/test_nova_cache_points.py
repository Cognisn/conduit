"""Where Amazon Nova takes cache points when a conversation holds tool use.

Probed live against amazon.nova-lite-v1:0 (Converse, in-Region): a ``cachePoint`` in a
message that holds a ``toolResult`` is refused (at the end, between results, with or
without text after it, and before the first result), and so is one at the end of an
assistant message holding ``toolUse``. One at the end of a plain user or assistant text
message is accepted. So a Nova request carries no cache point in a message that holds
``toolUse`` or ``toolResult``; a breakpoint that would land there moves to the end of the
nearest earlier message with neither, or is dropped.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import pytest

from conduit.core.types import (
    CacheBreakpoint,
    ImageBlock,
    Message,
    ModelRequest,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from conduit.providers.bedrock.mapping import CACHE_POINT, build_converse_request

NOVA = "amazon.nova-lite-v1:0"
CLAUDE = "anthropic.claude-sonnet-4-6"
CB = CacheBreakpoint()
TOOL = ToolSpec(name="lookup", description="Look a host up.", input_schema={"type": "object"})


def text(value: str) -> TextBlock:
    return TextBlock(text=value)


def call(index: int) -> ToolUseBlock:
    return ToolUseBlock(id=f"t{index}", name="lookup", input={"host": "example.com"})


def result(index: int, *content: Any) -> ToolResultBlock:
    return ToolResultBlock(tool_use_id=f"t{index}", content=content or (text(f"ok {index}"),))


def mapped(model: str, *messages: Message, caching: bool = True) -> dict[str, Any]:
    return build_converse_request(
        ModelRequest(
            model=model,
            max_output_tokens=64,
            system=(text("Stable."), CB),
            tools=(TOOL,),
            messages=messages,
        ),
        prompt_caching=caching,
    )


def points_by_message(params: dict[str, Any]) -> list[int]:
    return [sum("cachePoint" in b for b in m["content"]) for m in params["messages"]]


def round_one(*tail: Any) -> tuple[Message, ...]:
    """The reproduction: text turns, then two tool calls and a message of results."""
    return (
        Message(role="user", content=(text("Hello"),)),
        Message(role="assistant", content=(text("Hi."),)),
        Message(role="user", content=(text("Use both tools."), CB)),
        Message(role="assistant", content=(call(1), call(2))),
        Message(role="user", content=(result(1), result(2), *tail)),
    )


def round_one_uncached_text(*tail: Any) -> tuple[Message, ...]:
    first = round_one(*tail)
    return (*first[:2], Message(role="user", content=(text("Use both tools."),)), *first[3:])


class TestNovaToolResults:
    def test_a_breakpoint_after_the_results_and_text_is_never_sent(self) -> None:
        # Shape A: [toolResult, toolResult, cachePoint, text].
        params = mapped(NOVA, *round_one(CB, text("Go on.")))
        assert params["messages"][-1]["content"][-1] == {"text": "Go on."}
        assert points_by_message(params) == [0, 0, 1, 0, 0]

    def test_a_breakpoint_ending_the_results_is_never_sent(self) -> None:
        # Shape B: [toolResult, toolResult, cachePoint].
        params = mapped(NOVA, *round_one(CB))
        assert points_by_message(params) == [0, 0, 1, 0, 0]

    def test_shape_c_and_d_are_unchanged(self) -> None:
        with_text = mapped(NOVA, *round_one(text("Go on.")))
        results_only = mapped(NOVA, *round_one())
        assert points_by_message(with_text) == [0, 0, 1, 0, 0]
        assert points_by_message(results_only) == [0, 0, 1, 0, 0]
        assert len(with_text["messages"][-1]["content"]) == 3

    def test_the_point_moves_past_the_tool_use_message_to_the_nearest_plain_one(self) -> None:
        params = mapped(NOVA, *round_one_uncached_text(CB))
        assert points_by_message(params) == [0, 0, 1, 0, 0]
        assert params["messages"][2]["content"][-1] == CACHE_POINT
        assert params["messages"][3]["content"][-1] != CACHE_POINT
        assert all("cachePoint" not in b for b in params["messages"][4]["content"])
        assert params["system"][-1] == CACHE_POINT

    def test_a_point_is_never_added_where_one_already_is(self) -> None:
        # The plain message already ends in a cache point (round_one): no second one.
        params = mapped(NOVA, *round_one(CB))
        assert params["messages"][2]["content"] == [{"text": "Use both tools."}, CACHE_POINT]

    def test_a_breakpoint_with_no_earlier_plain_message_is_dropped(self) -> None:
        messages = (
            Message(role="user", content=(text("Hello"), CB)),
            Message(role="assistant", content=(call(1),)),
            Message(role="user", content=(result(1), CB)),
        )
        # The first message is plain and keeps its own point; the later one is a duplicate.
        assert points_by_message(mapped(NOVA, *messages)) == [1, 0, 0]
        first = (
            Message(role="assistant", content=(call(1),)),
            Message(role="user", content=(result(1), CB)),
        )
        params = mapped(NOVA, *first)
        assert points_by_message(params) == [0, 0]
        assert params["system"][-1] == CACHE_POINT  # system is never moved or dropped

    def test_tool_results_with_images_follow_the_same_rule(self) -> None:
        image = ImageBlock(media_type="image/png", data=b"\x89PNG")
        messages = (
            *round_one_uncached_text()[:4],
            Message(role="user", content=(result(1, text("see"), image), result(2), CB)),
        )
        params = mapped(NOVA, *messages)
        assert points_by_message(params) == [0, 0, 1, 0, 0]
        assert "image" in params["messages"][-1]["content"][0]["toolResult"]["content"][1]

    def test_a_second_tool_round(self) -> None:
        messages = (
            *round_one_uncached_text(),
            Message(role="assistant", content=(call(3),)),
            Message(role="user", content=(result(3), CB)),
        )
        params = mapped(NOVA, *messages)
        assert points_by_message(params) == [0, 0, 1, 0, 0, 0, 0]
        messages = (
            *round_one_uncached_text(CB),
            Message(role="assistant", content=(call(3),)),
            Message(role="user", content=(result(3), CB)),
        )
        params = mapped(NOVA, *messages)
        assert points_by_message(params) == [0, 0, 1, 0, 0, 0, 0]

    @pytest.mark.parametrize(
        "model",
        ["apac.amazon.nova-lite-v1:0", "au.amazon.nova-lite-v1:0", "us.amazon.nova-pro-v1:0"],
    )
    def test_profile_ids_count(self, model: str) -> None:
        params = mapped(model, *round_one_uncached_text(CB))
        assert points_by_message(params) == [0, 0, 1, 0, 0]

    def test_a_moved_point_counts_inside_the_limit_of_four(self) -> None:
        messages = (
            Message(role="user", content=(text("a"), CB)),
            Message(role="assistant", content=(text("b"), CB)),
            Message(role="user", content=(text("c"),)),
            Message(role="assistant", content=(call(1),)),
            Message(role="user", content=(result(1), CB)),
            Message(role="assistant", content=(text("d"), CB)),
            Message(role="user", content=(text("e"), CB)),
        )
        params = mapped(NOVA, *messages)
        # The one on the results moves to "c" (the nearest earlier plain message), then
        # the limit counts after placement: six points, the earliest two (system and "a")
        # are dropped.
        assert points_by_message(params) == [0, 1, 1, 0, 0, 1, 1]
        assert "system" in params and CACHE_POINT not in params["system"]

    def test_caching_off_sends_no_points(self) -> None:
        params = mapped(NOVA, *round_one(CB, text("Go on.")), caching=False)
        assert points_by_message(params) == [0, 0, 0, 0, 0]
        assert params["system"] == [{"text": "Stable."}]

    def test_no_message_is_left_empty_or_holding_only_cache_points(self) -> None:
        messages = (
            Message(role="user", content=(text("Hi"),)),
            Message(role="assistant", content=(call(1),)),
            Message(role="user", content=(result(1), CB)),
        )
        for params in (mapped(NOVA, *messages), mapped(NOVA, *round_one(CB))):
            for message in params["messages"]:
                assert message["content"]
                assert any("cachePoint" not in b for b in message["content"])
            roles = [m["role"] for m in params["messages"]]
            assert all(a != b for a, b in pairwise(roles))


class TestOtherModelsAreUnchanged:
    def test_claude_keeps_its_points_where_the_breakpoints_are(self) -> None:
        params = mapped(CLAUDE, *round_one(CB, text("Go on.")))
        assert params["messages"] == [
            {"role": "user", "content": [{"text": "Hello"}]},
            {"role": "assistant", "content": [{"text": "Hi."}]},
            {"role": "user", "content": [{"text": "Use both tools."}, CACHE_POINT]},
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "lookup",
                            "input": {"host": "example.com"},
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "t2",
                            "name": "lookup",
                            "input": {"host": "example.com"},
                        }
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "t1",
                            "content": [{"text": "ok 1"}],
                            "status": "success",
                        }
                    },
                    {
                        "toolResult": {
                            "toolUseId": "t2",
                            "content": [{"text": "ok 2"}],
                            "status": "success",
                        }
                    },
                    CACHE_POINT,
                    {"text": "Go on."},
                ],
            },
        ]
        assert params["system"] == [{"text": "Stable."}, CACHE_POINT]

    def test_claude_with_breakpoints_ending_the_results_keeps_it(self) -> None:
        assert points_by_message(mapped(CLAUDE, *round_one(CB))) == [0, 0, 1, 0, 1]
