"""Agent failure attribution: when a run fails, *what* failed, and *where*.

Two capabilities are guarded here:

1. **Stack trace on every error.** `record_error` is the single choke point all
   error sites route through, so any failing span — a tool, a model call, a
   plain traced step — carries its formatted traceback. Standard `traceback`
   output only (file/line/function/source line), never local variable values.

2. **The failing step, stamped on the agent span.** So "which step took the run
   down" is a one-hop read off `agent.failed_step` / `failed_step_kind`, not a
   walk down the trace tree. The stamped step is the ORIGINATING failure — the
   deepest span on the unwind path — because that is the root cause; an
   intermediate re-raise must never mask it.
"""

from __future__ import annotations

import openai
import pytest

import tracer
from tracer.instrument.openai import instrument, uninstrument
from tracer.types import ErrorType, SpanKind, SpanStatus, TerminationReason


class TestFailingStepIsStamped:
    def test_a_failing_tool_is_named_on_the_agent_span(self, tr, memory):
        """The headline case: a tool raises mid-run. The agent span alone tells
        you it was `charge_card` (a tool) — no need to open the children."""

        @tracer.tool(side_effecting=True)
        def charge_card(amount: float, customer: str):
            raise ConnectionError("payment gateway timeout after 30s")

        @tracer.agent("billing-agent", version="2.1.0")
        def run(q):
            charge_card(amount=49.99, customer="alice")

        with pytest.raises(ConnectionError):
            run("refund")

        agent = memory.by_kind(SpanKind.AGENT)[0].agent
        assert agent.termination_reason is TerminationReason.ERROR
        assert agent.task_succeeded is False
        assert agent.failed_step == "charge_card"
        assert agent.failed_step_kind == "tool"

    def test_the_failing_tool_span_carries_the_error_and_its_args(self, tr, memory):
        @tracer.tool(side_effecting=True)
        def charge_card(amount: float, customer: str):
            raise ConnectionError("gateway down")

        @tracer.agent("billing-agent")
        def run():
            charge_card(amount=49.99, customer="alice")

        with pytest.raises(ConnectionError):
            run()

        tool = memory.by_kind(SpanKind.TOOL)[0]
        assert tool.status is SpanStatus.ERROR
        assert tool.error is not None
        assert tool.error.error_type is ErrorType.CONNECTION
        assert tool.error.is_retryable is True          # connection errors retry
        assert tool.tool.arguments == {"amount": 49.99, "customer": "alice"}

    def test_deepest_span_wins_not_an_intermediate_reraise(self, tr, memory):
        """A tool nested under a traced chain: the chain re-raises the same
        exception, but the agent must point at the tool (the true origin), not
        the chain that merely passed it along."""

        @tracer.tool()
        def flaky():
            raise ValueError("boom")

        @tracer.trace("plan", kind=SpanKind.CHAIN)
        def plan():
            flaky()

        @tracer.agent("agent")
        def run():
            plan()

        with pytest.raises(ValueError):
            run()

        agent = memory.by_kind(SpanKind.AGENT)[0].agent
        assert agent.failed_step == "flaky"
        assert agent.failed_step_kind == "tool"

    def test_a_direct_raise_in_the_agent_body_leaves_failed_step_none(self, tr, memory):
        """No sub-step failed — the orchestration code itself raised. There is
        nothing to attribute it to, and None is the honest answer."""

        @tracer.agent("agent")
        def run():
            raise RuntimeError("bad plan")

        with pytest.raises(RuntimeError):
            run()

        agent = memory.by_kind(SpanKind.AGENT)[0].agent
        assert agent.task_succeeded is False
        assert agent.failed_step is None
        assert agent.failed_step_kind is None

    def test_a_recovered_tool_failure_does_not_fail_the_run(self, tr, memory):
        """A tool fails but the agent catches it and finishes. The run SUCCEEDED,
        so no failing step is stamped — even though the tool span still recorded
        its error. We attribute the run's failure, not every error that happened
        inside it."""

        @tracer.tool()
        def flaky():
            raise ValueError("transient")

        @tracer.agent("agent")
        def run():
            try:
                flaky()
            except ValueError:
                pass
            return "recovered"

        assert run() == "recovered"

        agent = memory.by_kind(SpanKind.AGENT)[0].agent
        assert agent.task_succeeded is True
        assert agent.failed_step is None
        # ...but the tool's own failure was still captured.
        tool = memory.by_kind(SpanKind.TOOL)[0]
        assert tool.status is SpanStatus.ERROR
        assert tool.error.error_type is ErrorType.UNKNOWN  # bare ValueError

    def test_a_failing_model_call_is_attributed_to_the_llm(self, tr, memory):
        """The instrumentor routes through the same choke point, so a model call
        that raises is attributed with kind `llm` — tools vs. model, in one hop."""
        instrument()
        try:
            client = openai.OpenAI(api_key="x")

            def boom(*a, **k):
                raise ConnectionError("upstream unavailable")

            client.chat.completions._post = boom

            @tracer.agent("researcher")
            def run():
                client.chat.completions.create(
                    model="gpt-5", messages=[{"role": "user", "content": "hi"}]
                )

            with pytest.raises(ConnectionError):
                run()
        finally:
            uninstrument()

        agent = memory.by_kind(SpanKind.AGENT)[0].agent
        assert agent.failed_step_kind == "llm"
        assert agent.failed_step is not None
        llm = memory.by_kind(SpanKind.LLM)[0]
        assert llm.status is SpanStatus.ERROR
        assert llm.error.error_type is ErrorType.CONNECTION


class TestStackTraceIsCaptured:
    def test_stack_trace_is_present_and_points_at_the_raising_frame(self, tr, memory):
        @tracer.tool()
        def charge_card():
            raise ConnectionError("gateway down")

        @tracer.agent("agent")
        def run():
            charge_card()

        with pytest.raises(ConnectionError):
            run()

        err = memory.by_kind(SpanKind.TOOL)[0].error
        assert err.stack_trace is not None
        assert "Traceback (most recent call last)" in err.stack_trace
        assert "charge_card" in err.stack_trace          # the raising frame
        assert "ConnectionError: gateway down" in err.stack_trace

    def test_stack_trace_holds_no_local_variable_values(self, tr, memory):
        """Standard traceback formatting never dumps locals, so a secret in a
        local variable at the crash site does not leak into the span."""

        @tracer.tool()
        def sign(secret_key: str):
            token = "sk-super-secret-value-42"  # noqa: F841 - deliberately local
            raise ValueError("signing failed")

        @tracer.agent("agent")
        def run():
            sign(secret_key="sk-also-secret")

        with pytest.raises(ValueError):
            run()

        err = memory.by_kind(SpanKind.TOOL)[0].error
        assert "sk-super-secret-value-42" not in err.stack_trace
        # (The argument value lives on tool.arguments, which the redactor scrubs;
        #  the stack trace is a separate surface and must stay clean on its own.)

    def test_a_huge_stack_is_bounded(self, tr, memory):
        from tracer.core import _MAX_STACK_CHARS

        def recurse(n):
            if n == 0:
                raise ValueError("bottom")
            recurse(n - 1)

        @tracer.tool()
        def deep():
            recurse(400)

        @tracer.agent("agent")
        def run():
            deep()

        with pytest.raises(ValueError):
            run()

        err = memory.by_kind(SpanKind.TOOL)[0].error
        # Tail-truncated: bounded in size, but the actual exception (which sits at
        # the tail) is preserved.
        assert len(err.stack_trace) <= _MAX_STACK_CHARS + 64
        assert "ValueError: bottom" in err.stack_trace
