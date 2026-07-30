"""Agent-level latency: where did the time actually go?

The three questions per-call metrics cannot answer:

1. **Turn latency** — one step, including its tool calls.
2. **Time-to-final-answer** — wall-clock across the whole loop.
3. **Tool round-trip vs. model inference** — separated.

Regression guarded here: `summed_span_ms` was declared and never populated, and
the gap was justified as "needs child aggregation, belongs in the backend". That
was wrong — children finish before parents, so the tracer sees the whole subtree.
"""

from __future__ import annotations

import time

import pytest

import tracer
from tracer.schema import LLMRequest, LLMSpanData, TokenUsage, ToolSpanData
from tracer.types import SpanKind


def _sleep_span(t, kind, name, ms, **kw):
    with t.span(kind, name, **kw) as s:
        time.sleep(ms / 1000)
        return s


class TestTimeBreakdown:
    def test_tool_time_and_model_time_are_separated(self, tr, memory):
        """The question every "the agent is slow" investigation starts with.

        Here the model is fast and a tool is slow. Every individual span looks
        fine; only the run-level breakdown shows where the time went.
        """
        with tr.run("agent"):
            _sleep_span(tr, SpanKind.LLM, "think", 10)
            _sleep_span(tr, SpanKind.TOOL, "slow_api", 80)
            _sleep_span(tr, SpanKind.LLM, "answer", 10)

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        timing = agent.timing

        assert timing is not None, "no subtree timing — the regression"
        assert timing.llm_calls == 2
        assert timing.tool_calls == 1
        # The tool ate ~4x what the model did.
        assert timing.tool_ms > timing.llm_ms * 2
        assert timing.dominant() == "tool"

    def test_dominant_names_the_culprit_in_one_word(self, tr, memory):
        with tr.run("agent"):
            _sleep_span(tr, SpanKind.LLM, "big_generation", 60)
            _sleep_span(tr, SpanKind.TOOL, "quick", 5)

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        assert agent.timing.dominant() == "llm"

    def test_retrieval_and_guardrails_get_their_own_buckets(self, tr, memory):
        """Guardrails sit in the hot path, so their latency is a real cost that
        deserves to be visible rather than lumped into 'other'."""
        with tr.run("agent"):
            _sleep_span(tr, SpanKind.RETRIEVER, "search", 15)
            _sleep_span(tr, SpanKind.GUARDRAIL, "pii_check", 10)
            _sleep_span(tr, SpanKind.EMBEDDING, "embed", 5)

        timing = next(s for s in memory.spans if s.kind is SpanKind.AGENT).timing
        assert timing.retrieval_ms > 0
        assert timing.guardrail_ms > 0
        assert timing.embedding_ms > 0
        assert timing.llm_ms == 0
        assert timing.tool_ms == 0


class TestSubtreeRollup:
    def test_deep_descendants_roll_all_the_way_up(self, tr, memory):
        """agent > chain > tool. The tool's PARENT is the chain, not the agent —
        so a naive direct-children-only aggregate would miss it entirely."""
        with tr.run("agent"):
            with tr.span(SpanKind.CHAIN, "step"):
                _sleep_span(tr, SpanKind.TOOL, "nested_tool", 30)

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        assert agent.timing.tool_calls == 1, "nested tool lost in roll-up"
        assert agent.timing.tool_ms > 0

    def test_a_turn_gets_its_own_breakdown(self, tr, memory):
        """Turn latency: a chain span (a LangGraph node, a step) carries the
        timing for ITS subtree — not just how long the turn took, but on what."""
        with tr.run("agent"):
            with tr.span(SpanKind.CHAIN, "turn-1"):
                _sleep_span(tr, SpanKind.LLM, "call", 10)
                _sleep_span(tr, SpanKind.TOOL, "act", 40)
            with tr.span(SpanKind.CHAIN, "turn-2"):
                _sleep_span(tr, SpanKind.LLM, "call", 10)

        turn1 = next(s for s in memory.spans if s.name == "turn-1")
        turn2 = next(s for s in memory.spans if s.name == "turn-2")

        assert turn1.timing.tool_calls == 1 and turn1.timing.llm_calls == 1
        assert turn1.timing.dominant() == "tool"       # turn 1 was tool-bound
        assert turn2.timing.tool_calls == 0
        assert turn2.timing.dominant() == "llm"        # turn 2 was model-bound
        # And the turn's own duration is the turn latency itself.
        assert turn1.duration_ms > turn2.duration_ms

    def test_a_leaf_span_has_no_timing_block(self):
        """A span with no children has no subtree to describe. None, not an
        empty block full of zeros."""
        from tracer.core import Tracer
        from tracer.exporters.base import FanOutExporter

        class Sink:
            def __init__(self):
                self.spans = []

            def export(self, spans):
                self.spans.extend(spans)

            def shutdown(self):
                pass

        sink = Sink()
        t = Tracer(exporters=[sink], environment="test")
        t._exporter = FanOutExporter([sink])
        with t.span(SpanKind.LLM, "solo"):
            pass
        assert sink.spans[0].timing is None


class TestRunLevel:
    def test_wall_clock_is_time_to_final_answer_not_the_sum_of_calls(self, tr, memory):
        """What a user of an agent actually experiences. It includes tools and
        orchestration, so it is strictly greater than the model time."""
        with tr.run("agent"):
            _sleep_span(tr, SpanKind.LLM, "call", 10)
            _sleep_span(tr, SpanKind.TOOL, "act", 40)
            time.sleep(0.01)  # orchestration that belongs to no child span

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        assert agent.agent.wall_clock_ms > agent.timing.llm_ms
        assert agent.agent.wall_clock_ms >= agent.timing.summed_ms

    def test_summed_span_ms_is_populated(self, tr, memory):
        """THE regression. It was declared and never set for two phases."""
        with tr.run("agent"):
            _sleep_span(tr, SpanKind.LLM, "call", 10)
            _sleep_span(tr, SpanKind.TOOL, "act", 10)

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        assert agent.agent.summed_span_ms is not None, "declared but NOT populated"
        assert agent.agent.summed_span_ms > 0

    def test_sequential_work_has_a_parallelism_ratio_near_one(self, tr, memory):
        with tr.run("agent"):
            _sleep_span(tr, SpanKind.TOOL, "a", 20)
            _sleep_span(tr, SpanKind.TOOL, "b", 20)

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        # summed ≈ wall clock -> nothing ran concurrently.
        assert 0.7 < agent.agent.parallelism_ratio < 1.05

    @pytest.mark.asyncio
    async def test_concurrent_work_shows_a_ratio_above_one(self, tr, memory):
        """summed > wall_clock is the signature of real concurrency — and the
        number that tells you whether your parallel fan-out actually paralleled."""
        import asyncio

        async def work(name: str):
            with tr.span(SpanKind.TOOL, name):
                await asyncio.sleep(0.05)

        with tr.run("agent"):
            await asyncio.gather(work("a"), work("b"), work("c"))

        agent = next(s for s in memory.spans if s.kind is SpanKind.AGENT)
        # Three 50ms tools in ~50ms of wall clock -> ratio near 3.
        assert agent.agent.parallelism_ratio > 2.0, (
            f"ratio {agent.agent.parallelism_ratio} — concurrency not detected"
        )


class TestSafety:
    def test_the_pending_map_does_not_leak(self, tr, memory):
        """An entry is created when a child finishes and popped when its parent
        does. After a completed run it must be empty, or a long-lived process
        grows a span-shaped memory leak."""
        from tracer.processors import AgentLatencyProcessor

        proc = next(
            p for p in tr._processors if isinstance(p, AgentLatencyProcessor)
        )
        for _ in range(20):
            with tr.run("agent"):
                _sleep_span(tr, SpanKind.LLM, "call", 1)
                with tr.span(SpanKind.CHAIN, "step"):
                    _sleep_span(tr, SpanKind.TOOL, "act", 1)

        assert proc._pending == {}, f"leaked {len(proc._pending)} entries"

    def test_the_map_is_capped_against_orphans(self):
        """Orphaned parents (the documented cross-thread case) must not grow the
        map without bound."""
        from tracer.processors import AgentLatencyProcessor
        from tracer.schema import Span

        proc = AgentLatencyProcessor(max_tracked=10)
        for i in range(100):
            # Children whose parents will never finish.
            proc.process(
                Span(kind=SpanKind.TOOL, name="t", parent_span_id=f"ghost-{i}").finish()
            )
        assert len(proc._pending) <= 10
