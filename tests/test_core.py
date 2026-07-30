"""Tracer core: context propagation, the processor pipeline, and the promise
that Tracer never changes the behaviour of the code it observes.
"""

from __future__ import annotations

import asyncio

import pytest

import tracer
from tracer.processors import CacheMissDetector, CostProcessor
from tracer.schema import LLMRequest, LLMResponse, LLMSpanData, TokenUsage
from tracer.types import ErrorType, SpanKind, SpanStatus


class TestSpanTree:
    def test_children_inherit_trace_and_parent(self, tr, memory):
        with tr.span(SpanKind.AGENT, "outer"):
            with tr.span(SpanKind.TOOL, "inner"):
                pass

        inner, outer = memory.spans  # inner finishes first
        assert inner.name == "inner" and outer.name == "outer"
        assert inner.trace_id == outer.trace_id
        assert inner.parent_span_id == outer.span_id
        assert outer.parent_span_id is None

    def test_attribution_flows_down_without_threading_it_through_signatures(
        self, tr, memory
    ):
        tr.bind(user_id="u-9", tenant_id="acme", feature="chat")
        with tr.span(SpanKind.AGENT, "outer"):
            with tr.span(SpanKind.LLM, "call"):
                pass

        for span in memory.spans:
            assert span.user_id == "u-9"
            assert span.tenant_id == "acme"
            assert span.feature == "chat"

    def test_run_establishes_a_run_id_shared_by_the_whole_tree(self, tr, memory):
        with tr.run("research"):
            with tr.span(SpanKind.LLM, "call"):
                pass

        run_ids = {s.run_id for s in memory.spans}
        assert len(run_ids) == 1 and None not in run_ids

    @pytest.mark.asyncio
    async def test_concurrent_tasks_do_not_cross_contaminate(self, tr, memory):
        """The reason this uses contextvars and not thread-locals. Two agents
        running concurrently must not adopt each other's spans as parents."""

        async def run(name: str):
            with tr.run(name):
                await asyncio.sleep(0.01)
                with tr.span(SpanKind.LLM, f"{name}-call"):
                    await asyncio.sleep(0.01)

        await asyncio.gather(run("a"), run("b"))

        calls = {s.name: s for s in memory.spans if s.name.endswith("-call")}
        agents = {s.name: s for s in memory.spans if not s.name.endswith("-call")}

        # Each call's parent is its OWN agent, not the other one's.
        assert calls["a-call"].parent_span_id == agents["a"].span_id
        assert calls["b-call"].parent_span_id == agents["b"].span_id
        assert calls["a-call"].trace_id != calls["b-call"].trace_id


class TestFailOpen:
    def test_application_exceptions_pass_through_unchanged(self, tr, memory):
        """Tracer observes failures; it must never swallow them."""

        class Boom(ValueError):
            pass

        with pytest.raises(Boom):
            with tr.span(SpanKind.TOOL, "explode"):
                raise Boom("kaboom")

        span = memory.only
        assert span.status is SpanStatus.ERROR
        assert span.error is not None
        assert "kaboom" in span.error.message

    def test_http_errors_are_classified_for_retryability(self, tr, memory):
        class RateLimited(Exception):
            status_code = 429

        with pytest.raises(RateLimited):
            with tr.span(SpanKind.LLM, "call"):
                raise RateLimited("slow down")

        assert memory.only.error.error_type is ErrorType.RATE_LIMIT
        assert memory.only.error.is_retryable is True

    def test_a_broken_processor_degrades_enrichment_but_keeps_the_span(
        self, tr, memory
    ):
        class Exploding:
            def process(self, span):
                raise RuntimeError("processor bug")

        tr._processors = [Exploding()]
        with tr.span(SpanKind.CHAIN, "work"):
            pass

        # The span still made it to the exporter.
        assert memory.only.name == "work"

    def test_disabled_tracer_is_inert(self, memory):
        from tracer.core import Tracer

        t = Tracer(exporters=[memory], enabled=False)
        with t.span(SpanKind.LLM, "call"):
            pass
        assert memory.spans == []


class TestProcessors:
    def test_cost_processor_prices_llm_spans_on_finish(self, tr, memory):
        with tr.span(SpanKind.LLM, "call") as span:
            span.llm = LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
                usage=TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000),
            )

        cost = memory.only.llm.cost
        assert cost is not None
        assert cost.total == pytest.approx(30.00)

    def test_cost_follows_the_model_that_actually_served(self, tr, memory):
        """A server-side fallback swaps the model; billing follows the model
        that ran, not the one that was asked for."""
        with tr.span(SpanKind.LLM, "call") as span:
            span.llm = LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-haiku-4-5"),
                response=LLMResponse(model="claude-opus-4-8", fell_back=True),
                usage=TokenUsage(input_tokens=1_000_000),
            )

        # Priced at Opus ($5), not Haiku ($1).
        assert memory.only.llm.cost.total == pytest.approx(5.00)

    def test_unknown_model_leaves_cost_none_rather_than_crashing(self, tr, memory):
        with tr.span(SpanKind.LLM, "call") as span:
            span.llm = LLMSpanData(
                request=LLMRequest(provider="anthropic", model="not-a-real-model"),
                usage=TokenUsage(input_tokens=100),
            )
        assert memory.only.llm.cost is None  # and no exception

    def test_cache_miss_detector_flags_a_large_uncached_prompt(self, tr, memory):
        with tr.span(SpanKind.LLM, "call") as span:
            span.llm = LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
                usage=TokenUsage(input_tokens=50_000),  # nothing cached
            )
        assert memory.only.attributes.get("tracer.cache.suspected_miss") is True

    def test_cache_miss_detector_stays_quiet_when_the_cache_is_working(
        self, tr, memory
    ):
        with tr.span(SpanKind.LLM, "call") as span:
            span.llm = LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
                usage=TokenUsage(input_tokens=2_000, cache_read_input_tokens=48_000),
            )
        assert "tracer.cache.suspected_miss" not in memory.only.attributes
