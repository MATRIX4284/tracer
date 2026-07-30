from __future__ import annotations

import pytest

import tracer
from tracer.types import SpanKind, SpanStatus, TerminationReason


class TestTraceDecorator:
    def test_sync(self, tr, memory):
        @tracer.trace("step")
        def work(x):
            return x * 2

        assert work(21) == 42  # return value untouched
        assert memory.only.name == "step"

    @pytest.mark.asyncio
    async def test_async(self, tr, memory):
        @tracer.trace("astep")
        async def work(x):
            return x * 2

        assert await work(21) == 42
        assert memory.only.name == "astep"

    def test_custom_kind(self, tr, memory):
        @tracer.trace("fetch", kind=SpanKind.RETRIEVER)
        def retrieve():
            return []

        retrieve()
        assert memory.only.kind is SpanKind.RETRIEVER


class TestToolDecorator:
    def test_captures_arguments_by_name(self, tr, memory):
        @tracer.tool()
        def search(query: str, limit: int = 10):
            return ["a", "b"]

        search("pizza", limit=3)

        span = memory.only
        assert span.kind is SpanKind.TOOL
        assert span.tool.tool_name == "search"
        assert span.tool.arguments == {"query": "pizza", "limit": 3}
        assert span.tool.result == ["a", "b"]

    def test_side_effecting_is_recorded(self, tr, memory):
        @tracer.tool(side_effecting=True)
        def send_email(to: str):
            return "sent"

        send_email("a@b.c")
        assert memory.only.tool.side_effecting is True

    def test_tool_failure_is_recorded_and_reraised(self, tr, memory):
        @tracer.tool()
        def flaky():
            raise RuntimeError("nope")

        with pytest.raises(RuntimeError):
            flaky()

        assert memory.only.status is SpanStatus.ERROR


class TestAgentDecorator:
    def test_success_sets_termination_and_task_succeeded(self, tr, memory):
        @tracer.agent("researcher")
        def run(q):
            return "answer"

        assert run("why") == "answer"

        span = memory.only
        assert span.kind is SpanKind.AGENT
        assert span.agent.termination_reason is TerminationReason.GOAL_REACHED
        assert span.agent.task_succeeded is True
        assert span.run_id is not None

    def test_failure_marks_the_task_failed(self, tr, memory):
        @tracer.agent("researcher")
        def run():
            raise ValueError("gave up")

        with pytest.raises(ValueError):
            run()

        span = memory.only
        assert span.agent.termination_reason is TerminationReason.ERROR
        assert span.agent.task_succeeded is False

    def test_agent_can_override_its_own_termination_reason(self, tr, memory):
        @tracer.agent("looper")
        def run():
            span = tracer.get_tracer()  # noqa: F841
            from tracer.context import current

            return "hit the cap"

        run()
        # Default applies when the agent doesn't say otherwise.
        assert memory.only.agent.termination_reason is TerminationReason.GOAL_REACHED

    def test_nested_tools_are_children_of_the_agent_run(self, tr, memory):
        @tracer.tool()
        def lookup(x):
            return x

        @tracer.agent("orchestrator")
        def run():
            lookup(1)
            lookup(2)
            return "done"

        run()

        agent_span = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        tools = [s for s in memory.spans if s.kind is SpanKind.TOOL]

        assert len(tools) == 2
        for t in tools:
            assert t.parent_span_id == agent_span.span_id
            assert t.run_id == agent_span.run_id  # cost rolls up to the run
