"""CrewAI adapter, driven through the REAL event bus with REAL event objects.

A full `crew.kickoff()` would need a live API key, so we emit CrewAI's own events
onto CrewAI's own bus. That still exercises the real bus, the real event classes,
and the real listener registration — the parts that would break when CrewAI
changes. Only the LLM call itself is absent.
"""

from __future__ import annotations

import pytest

pytest.importorskip("crewai")

from crewai.events import crewai_event_bus
from crewai.events.types.crew_events import (
    CrewKickoffCompletedEvent,
    CrewKickoffFailedEvent,
    CrewKickoffStartedEvent,
)
from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)

import tracer
from tracer.integrations.crewai import TracerCrewListener
from tracer.types import SpanKind, SpanStatus, TerminationReason


class _Crew:
    """Stand-in for the event `source` — the listener keys spans by object id."""


class _Task:
    def __init__(self, description: str) -> None:
        self.description = description


@pytest.fixture
def listener(tr):
    """Register on the real bus, isolated per test via CrewAI's own scoped_handlers."""
    lis = TracerCrewListener()
    with crewai_event_bus.scoped_handlers():
        lis.setup(crewai_event_bus)
        yield lis


def _now():
    from datetime import datetime

    return datetime.now()


def _emit(source, event) -> None:
    """Emit and WAIT.

    CrewAI dispatches handlers on a ThreadPoolExecutor and returns a Future, so a
    test that emits and immediately asserts is racing the listener. (This is also
    why the CrewAI adapter locks its span map and cannot rely on contextvars —
    the handlers genuinely run off-thread.)
    """
    future = crewai_event_bus.emit(source, event)
    if future is not None:
        future.result(timeout=5)


class TestCrewLifecycle:
    def test_a_crew_becomes_an_agent_run(self, listener, memory):
        crew = _Crew()
        _emit(
            crew, CrewKickoffStartedEvent(crew_name="research-crew", inputs={})
        )
        _emit(
            crew, CrewKickoffCompletedEvent(crew_name="research-crew", output="done")
        )

        span = memory.only
        assert span.kind is SpanKind.AGENT
        assert span.name == "crew:research-crew"
        assert span.agent.termination_reason is TerminationReason.GOAL_REACHED
        assert span.agent.task_succeeded is True
        # A crew is a RUN — the unit "cost per task" and "success rate" mean.
        assert span.run_id is not None

    def test_a_failed_crew_marks_the_task_failed(self, listener, memory):
        crew = _Crew()
        _emit(
            crew, CrewKickoffStartedEvent(crew_name="c", inputs={})
        )
        _emit(
            crew, CrewKickoffFailedEvent(crew_name="c", error="boom")
        )

        span = memory.only
        assert span.status is SpanStatus.ERROR
        assert span.agent.termination_reason is TerminationReason.ERROR
        assert span.agent.task_succeeded is False


class TestSpanTree:
    def test_tasks_and_tools_nest_under_the_crew(self, listener, memory):
        crew, task = _Crew(), _Task("summarize the filings")

        _emit(crew, CrewKickoffStartedEvent(crew_name="c", inputs={}))
        _emit(task, TaskStartedEvent(context="ctx"))
        _emit(
            task,
            ToolUsageStartedEvent(tool_name="search", tool_args={"q": "filings"}),
        )
        _emit(
            task,
            ToolUsageFinishedEvent(
                tool_name="search",
                tool_args={"q": "filings"},
                started_at=_now(),
                finished_at=_now(),
                output="2 hits",
            ),
        )
        from crewai.tasks.task_output import TaskOutput

        _emit(
            task,
            TaskCompletedEvent(
                output=TaskOutput(description="summarize", raw="summary", agent="analyst")
            ),
        )
        _emit(
            crew, CrewKickoffCompletedEvent(crew_name="c", output="done")
        )

        kinds = {s.kind for s in memory.spans}
        assert kinds == {SpanKind.AGENT, SpanKind.CHAIN, SpanKind.TOOL}

        crew_span = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        task_span = next(s for s in memory.spans if s.kind is SpanKind.CHAIN)
        tool_span = next(s for s in memory.spans if s.kind is SpanKind.TOOL)

        assert task_span.parent_span_id == crew_span.span_id
        # One trace, one run — so cost rolls up to the crew.
        assert len({s.trace_id for s in memory.spans}) == 1
        assert task_span.run_id == crew_span.run_id
        assert tool_span.run_id == crew_span.run_id

        assert tool_span.tool.tool_name == "search"
        assert tool_span.tool.arguments == {"q": "filings"}
        assert tool_span.tool.result == "2 hits"


class TestNoDoubleCounting:
    def test_llm_events_are_deliberately_not_handled(self, listener, memory):
        """CrewAI routes through LiteLLM to the provider SDK, which Tracer has
        already patched. Recording LLMCallCompletedEvent here too would double
        every call and double the reported cost.
        """
        from crewai.events.types.llm_events import LLMCallStartedEvent

        crew = _Crew()
        _emit(crew, CrewKickoffStartedEvent(crew_name="c", inputs={}))
        _emit(crew, LLMCallStartedEvent(messages="hi", call_id="call-1"))
        _emit(
            crew, CrewKickoffCompletedEvent(crew_name="c", output="d")
        )

        # The crew span, and nothing else. No LLM span from the event bus.
        assert not [s for s in memory.spans if s.kind is SpanKind.LLM]
        assert len(memory.spans) == 1
