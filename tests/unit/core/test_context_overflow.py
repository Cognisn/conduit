"""ProviderFailure.CONTEXT_OVERFLOW, and how it reaches a caller unchanged (CO1, CO5).

A provider's refusal of a prompt longer than the model's context window has its own
failure class. conduit adds no behaviour for it: the registry's metered provider, the
sync facade, the call event, the agent runner and the compactor carry the class through
exactly as they carry any other.
"""

from __future__ import annotations

import pytest

from conduit.agent import AgentRunner, AgentTask, RunFailure, RunStatus
from conduit.compaction import CompactionFailed, Summarise
from conduit.compaction.strategies import StrategyContext
from conduit.core.errors import ProviderError, ProviderFailure
from conduit.core.events import MemoryEventSink, ModelCallFinishedEvent
from conduit.core.facade import LoopThread, sync
from conduit.core.types import Message, ModelRequest
from conduit.providers.stub import scripted
from tests.unit.agent.helpers import ScriptLog
from tests.unit.agent.helpers import runtime as agent_runtime
from tests.unit.compaction.helpers import conversation
from tests.unit.compaction.helpers import runtime as compaction_runtime

OVERFLOW = ProviderFailure.CONTEXT_OVERFLOW


def _overflowing() -> ScriptLog:
    return ScriptLog(scripted([ProviderError(OVERFLOW)] * 4))


def test_the_class_has_its_value() -> None:
    assert ProviderFailure("context_overflow") is OVERFLOW
    assert OVERFLOW.value == "context_overflow"


def test_every_other_class_is_unchanged() -> None:
    assert {f.value for f in ProviderFailure} == {
        "unavailable",
        "timeout",
        "rejected",
        "refused",
        "protocol",
        "context_overflow",
    }


def test_the_error_message_is_the_fixed_text() -> None:
    error = ProviderError(OVERFLOW)
    assert str(error) == "model provider call failed: context_overflow"
    assert error.args == ("model provider call failed: context_overflow",)
    assert error.failure is OVERFLOW


async def test_the_metered_provider_raises_it_and_the_call_event_records_it() -> None:
    sink = MemoryEventSink()
    rt = await agent_runtime(_overflowing(), events=sink)
    binding = rt.for_task("chat")
    request = ModelRequest(
        model=binding.assignment.model, messages=(Message.user("Hi"),), max_output_tokens=16
    )
    with pytest.raises(ProviderError) as raised:
        await binding.provider.complete(request)
    assert raised.value.failure is OVERFLOW
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    [finished] = [e for e in sink.events if isinstance(e, ModelCallFinishedEvent)]
    assert finished.outcome == "failed"
    assert finished.failure is OVERFLOW


async def _bound_request() -> tuple[object, ModelRequest]:
    rt = await agent_runtime(_overflowing())
    binding = rt.for_task("chat")
    request = ModelRequest(
        model=binding.assignment.model, messages=(Message.user("Hi"),), max_output_tokens=16
    )
    return binding.provider, request


def test_the_sync_facade_passes_it_through() -> None:
    loop = LoopThread(name="conduit-overflow-test")
    try:
        provider, request = loop.run(_bound_request())
        with pytest.raises(ProviderError) as raised:
            sync(provider, loop=loop).complete(request)
        assert raised.value.failure is OVERFLOW
    finally:
        loop.close(join_timeout=5)


async def test_the_runner_ends_the_run_as_a_model_failure_carrying_it() -> None:
    log = _overflowing()
    rt = await agent_runtime(log)
    result = await AgentRunner(rt).run(
        AgentTask(task_class="chat", messages=(Message.user("Summarise it."),))
    )
    assert result.status is RunStatus.FAILED
    assert result.failure is RunFailure.MODEL_FAILED
    assert result.provider_failure is OVERFLOW
    # No automatic compact and retry: the model was called once.
    assert len(log.requests) == 1


async def test_the_compactor_passes_it_through() -> None:
    rt = await compaction_runtime(summariser=scripted([ProviderError(OVERFLOW)]))
    strategy = Summarise(rt, task_class="summary")
    context = StrategyContext(run_id="run_x", assignment=rt.assignments["chat"])
    with pytest.raises(CompactionFailed) as raised:
        await strategy.summarise(conversation(2)[:3], context)
    assert raised.value.reason == "summary_failed"
    assert raised.value.failure is OVERFLOW
    assert raised.value.__cause__ is None and raised.value.__context__ is None
