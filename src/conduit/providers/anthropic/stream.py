"""Translating the Messages API's stream events into conduit's stream events.

Events arrive as the SDK's event models (read through ``model_dump``) or as mappings in
the API's wire format (recorded responses). Text deltas stream as they come. A tool
call is reported once it is known to be whole, with its input assembled from the JSON
deltas: when another block starts after it, or at ``message_delta``. The last tool call
of a response that stops on ``max_tokens`` is dropped, since it may have been cut off,
even before any input arrived. A tool call whose input is not a JSON object is a
protocol failure unless it is that dropped call. Server-tool and unknown blocks are
not streamed.

Thinking: a ``thinking`` block (its text from ``thinking_delta`` and its signature from
``signature_delta``) or a ``redacted_thinking`` block is reported when it stops, whole
and in its place, as one ``ProviderStateReported``: an ``anthropic`` state block whose
type is the block's type and whose payload is the block as JSON. It is never streamed
as text. The request mapping sends it back unchanged.

Usage: ``message_start`` carries the input counts (uncached input, cache reads and
cache writes) and ``message_delta`` the final, cumulative counts. Each count the final
delta states replaces the earlier value; a count it leaves out keeps it. Nothing is
summed, so no count is ever doubled. The one ``StreamStopped`` carries the result.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.streaming import (
    ProviderStateReported,
    StreamEvent,
    StreamStopped,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    UsageReported,
)
from conduit.core.types import ProviderStateBlock, StopReason, Usage
from conduit.providers.anthropic.errors import failure_for_stream_error
from conduit.providers.anthropic.request import KIND, THINKING_FIELDS

_STOP_REASONS = {
    "end_turn": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "model_context_window_exceeded": StopReason.MAX_TOKENS,
    "stop_sequence": StopReason.STOP_SEQUENCE,
    "refusal": StopReason.REFUSAL,
}

#: The API's usage names, mapped to conduit's four counts.
USAGE_FIELDS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_read_input_tokens": "cache_read_tokens",
    "cache_creation_input_tokens": "cache_write_tokens",
}


def _broken() -> ProviderError:
    return ProviderError(ProviderFailure.PROTOCOL)


def as_mapping(event: Any) -> Mapping[str, Any]:
    if isinstance(event, Mapping):
        return event
    dump = getattr(event, "model_dump", None)
    if dump is None:
        raise _broken()
    data = dump()
    if not isinstance(data, Mapping):
        raise _broken()
    return data


def _count(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _broken()
    return value


@dataclass
class _Counts:
    values: dict[str, int] = field(default_factory=lambda: dict.fromkeys(USAGE_FIELDS.values(), 0))

    def update(self, usage: Any) -> None:
        if not isinstance(usage, Mapping):
            raise _broken()
        for wire, name in USAGE_FIELDS.items():
            value = _count(usage.get(wire))
            if value is not None:
                self.values[name] = value

    def usage(self) -> Usage:
        return Usage(**self.values)


@dataclass
class _Block:
    kind: str
    id: str = ""
    name: str = ""
    json: list[str] = field(default_factory=list)
    stopped: bool = False
    #: A thinking block's string fields, each assembled from its pieces.
    parts: dict[str, list[str]] = field(default_factory=dict)

    def state(self) -> ProviderStateBlock:
        """This thinking block, whole, as Anthropic provider state."""
        whole = {"type": self.kind, **{name: "".join(p) for name, p in self.parts.items()}}
        payload = json.dumps(whole, ensure_ascii=False, separators=(",", ":"))
        return ProviderStateBlock(
            provider_kind=KIND, state_type=self.kind, payload=payload.encode("utf-8")
        )


#: Thinking deltas and the field each extends.
_THINKING_DELTAS = {"thinking_delta": "thinking", "signature_delta": "signature"}


class _Translator:
    def __init__(self, inference_geo: str | None = None) -> None:
        #: The geography a request asked inference to stay in; ``global`` bounds nothing.
        self.expected_geo = inference_geo if inference_geo != "global" else None
        self.counts = _Counts()
        self.blocks: dict[int, _Block] = {}
        self.started = False
        self.stop_reason: StopReason | None = None
        self.held: _Block | None = None  # the last stopped tool call, not yet reported
        self.finished = False

    def _check_geo(self, usage: Any) -> None:
        """Fail the call if the response reports inference outside the geography the
        request asked for: a workspace default can never widen the connection's choice."""
        reported = usage.get("inference_geo") if isinstance(usage, Mapping) else None
        if self.expected_geo is not None and reported not in (None, self.expected_geo):
            raise ProviderError(ProviderFailure.REJECTED)

    def _block(self, event: Mapping[str, Any]) -> _Block:
        block = self.blocks.get(event.get("index"))  # type: ignore[arg-type]
        if block is None or block.stopped:
            raise _broken()
        return block

    def handle(self, event: Mapping[str, Any]) -> list[StreamEvent]:
        kind = event.get("type")
        if self.finished:
            raise _broken()
        if kind == "ping":
            return []
        if kind == "error":
            error = event.get("error")
            error_type = error.get("type") if isinstance(error, Mapping) else None
            message = error.get("message") if isinstance(error, Mapping) else None
            raise ProviderError(failure_for_stream_error(error_type, message))
        if kind == "message_start":
            if self.started:
                raise _broken()
            self.started = True
            message = event.get("message")
            if not isinstance(message, Mapping):
                raise _broken()
            self.counts.update(message.get("usage"))
            self._check_geo(message.get("usage"))
            return [UsageReported(usage=self.counts.usage())]
        if not self.started:
            raise _broken()
        if kind == "content_block_start":
            return self._start(event)
        if kind == "content_block_delta":
            return self._delta(event)
        if kind == "content_block_stop":
            return self._stop(event)
        if kind == "message_delta":
            delta = event.get("delta")
            reason = delta.get("stop_reason") if isinstance(delta, Mapping) else None
            self.stop_reason = _STOP_REASONS.get(reason, StopReason.OTHER)  # type: ignore[arg-type]
            self.counts.update(event.get("usage") or {})
            self._check_geo(event.get("usage"))
            if self.stop_reason is StopReason.MAX_TOKENS:
                self.held = None  # possibly cut off: dropped
            return self._release()
        if kind == "message_stop":
            return self._finish()
        return []  # an event type added after this adapter was written

    def _release(self) -> list[StreamEvent]:
        """The held tool call's events, now that it is known to be whole."""
        block, self.held = self.held, None
        if block is None:
            return []
        arguments: Any = None
        with contextlib.suppress(ValueError):  # refused below, with nothing chained
            arguments = json.loads("".join(block.json).strip() or "{}")
        if not isinstance(arguments, dict):
            raise _broken()
        return [
            ToolCallStarted(id=block.id, name=block.name),
            ToolCallFinished(id=block.id, name=block.name, input=arguments),
        ]

    def _start(self, event: Mapping[str, Any]) -> list[StreamEvent]:
        released = self._release()
        index = event.get("index")
        block = event.get("content_block")
        if not isinstance(index, int) or index in self.blocks or not isinstance(block, Mapping):
            raise _broken()
        kind = block.get("type")
        if kind == "tool_use":
            call_id, name = block.get("id"), block.get("name")
            if not isinstance(call_id, str) or not isinstance(name, str):
                raise _broken()
            self.blocks[index] = _Block("tool_use", id=call_id, name=name)
            return released
        fields = THINKING_FIELDS.get(kind)  # type: ignore[arg-type]
        if fields is not None:
            parts: dict[str, list[str]] = {}
            for name in sorted(fields - {"type"}):
                value = block.get(name, "")
                if not isinstance(value, str):
                    raise _broken()
                parts[name] = [value]
            self.blocks[index] = _Block(str(kind), parts=parts)
            return released
        self.blocks[index] = _Block(str(kind))
        if kind == "text" and block.get("text"):
            return [*released, TextDelta(text=str(block["text"]))]
        return released

    def _delta(self, event: Mapping[str, Any]) -> list[StreamEvent]:
        block = self._block(event)
        delta = event.get("delta")
        if not isinstance(delta, Mapping):
            raise _broken()
        kind = delta.get("type")
        if kind == "text_delta" and block.kind == "text":
            text = delta.get("text")
            return [TextDelta(text=text)] if isinstance(text, str) and text else []
        if kind == "input_json_delta" and block.kind == "tool_use":
            block.json.append(str(delta.get("partial_json") or ""))
        field_name = _THINKING_DELTAS.get(kind)  # type: ignore[arg-type]
        if field_name is not None and block.kind == "thinking":
            value = delta.get(field_name)
            if not isinstance(value, str):
                raise _broken()
            block.parts[field_name].append(value)
        return []

    def _stop(self, event: Mapping[str, Any]) -> list[StreamEvent]:
        block = self._block(event)
        block.stopped = True
        if block.kind in THINKING_FIELDS:
            return [ProviderStateReported(state=block.state())]
        if block.kind != "tool_use":
            return []
        released = self._release()  # an earlier call is whole once a later one stops
        self.held = block
        return released

    def _finish(self) -> list[StreamEvent]:
        if self.stop_reason is None or any(not b.stopped for b in self.blocks.values()):
            raise _broken()
        if self.held is not None:
            raise _broken()  # a tool call stopped after message_delta
        self.finished = True
        return [StreamStopped(stop_reason=self.stop_reason, usage=self.counts.usage())]


async def translate(
    events: AsyncIterator[Any], *, inference_geo: str | None = None
) -> AsyncIterator[StreamEvent]:
    """conduit's events for one Messages API stream, ending with one ``StreamStopped``.

    With ``inference_geo`` (the geography the request asked for), a ``usage`` that
    reports inference in any other geography fails the call (``REJECTED``).
    """
    translator = _Translator(inference_geo)
    async for event in events:
        for out in translator.handle(as_mapping(event)):
            yield out
    if not translator.finished:
        raise _broken()
