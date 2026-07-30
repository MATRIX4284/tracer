"""The exporter layer carries every hard guarantee in Tracer, so it gets the
most adversarial tests: a backend that is down, slow, or broken must degrade
into dropped spans and log lines — never into an exception or a stall in the
application being observed.
"""

from __future__ import annotations

import io
import time

import pytest

from tracer.exporters.base import (
    BatchConfig,
    BatchingExporter,
    FanOutExporter,
)
from tracer.exporters.console import ConsoleExporter, JSONExporter
from tracer.schema import LLMRequest, LLMSpanData, Span, TokenUsage
from tracer.types import SpanKind, StopReason


def _span(name: str = "s") -> Span:
    return Span(kind=SpanKind.CHAIN, name=name).finish()


class BrokenExporter:
    """A backend that is always down."""

    def __init__(self) -> None:
        self.attempts = 0

    def export(self, spans):
        self.attempts += 1
        raise RuntimeError("backend is down")

    def shutdown(self):
        pass


class CountingExporter:
    def __init__(self) -> None:
        self.batches: list[list[Span]] = []

    def export(self, spans):
        self.batches.append(list(spans))

    def shutdown(self):
        pass


class TestBatchingExporter:
    def test_spans_reach_the_backend(self):
        sink = CountingExporter()
        batching = BatchingExporter(sink, BatchConfig(flush_interval_s=0.02))
        batching.export([_span("a"), _span("b")])
        batching.shutdown()

        exported = [s.name for batch in sink.batches for s in batch]
        assert sorted(exported) == ["a", "b"]
        assert batching.stats.exported == 2

    def test_a_broken_backend_never_raises_into_the_caller(self):
        """The single most important property in the whole library."""
        batching = BatchingExporter(BrokenExporter(), BatchConfig(flush_interval_s=0.02))
        batching.export([_span()])  # must not raise
        batching.shutdown()
        assert batching.stats.failed_batches >= 1

    def test_failed_batches_are_retried(self):
        sink = BrokenExporter()
        batching = BatchingExporter(
            sink,
            BatchConfig(flush_interval_s=0.02, max_retries=2, retry_backoff_s=0.001),
        )
        batching.export([_span()])
        batching.shutdown()
        # Initial attempt + 2 retries.
        assert sink.attempts == 3

    def test_circuit_opens_after_repeated_failure(self):
        """A dead backend must not become an unbounded retry storm inside the
        host application."""
        sink = BrokenExporter()
        batching = BatchingExporter(
            sink,
            BatchConfig(
                flush_interval_s=0.01,
                max_retries=0,
                circuit_threshold=3,
                circuit_cooldown_s=60,
            ),
        )
        for _ in range(3):
            batching.export([_span()])
            batching.flush(timeout_s=0.5)
            time.sleep(0.02)

        assert batching.stats.circuit_open

        attempts_before = sink.attempts
        batching.export([_span()])
        batching.flush(timeout_s=0.2)
        time.sleep(0.05)

        # Circuit is open: the backend is not called again, spans are counted
        # as dropped rather than retried forever.
        assert sink.attempts == attempts_before
        assert batching.stats.dropped_circuit_open >= 1
        batching.shutdown()

    def test_full_queue_drops_rather_than_blocking(self):
        """Blocking would make Tracer a latency source in the app it observes."""
        slow = CountingExporter()
        batching = BatchingExporter(
            slow, BatchConfig(max_queue_size=4, flush_interval_s=60)
        )
        batching.export([_span() for _ in range(50)])
        assert batching.stats.dropped_queue_full > 0
        batching.shutdown()


class TestFanOut:
    def test_one_broken_sink_does_not_affect_a_healthy_one(self):
        """'Langfuse AND ClickHouse' must not mean 'neither, if Langfuse is down'."""
        healthy = CountingExporter()
        fan = FanOutExporter([BrokenExporter(), healthy])
        fan.export([_span("a")])  # must not raise
        assert [s.name for s in healthy.batches[0]] == ["a"]


class TestConsoleExporter:
    def test_shows_true_prompt_size_not_the_uncached_remainder(self):
        buf = io.StringIO()
        span = Span(
            kind=SpanKind.LLM,
            name="chat",
            llm=LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
                usage=TokenUsage(
                    input_tokens=4_000,
                    cache_read_input_tokens=196_000,
                    output_tokens=500,
                ),
            ),
        ).finish()

        ConsoleExporter(stream=buf).export([span])
        line = buf.getvalue()

        assert "in=200000" in line  # NOT 4000
        assert "cache_hit=98%" in line

    def test_flags_silent_failure(self):
        from tracer.schema import LLMResponse

        buf = io.StringIO()
        span = Span(
            kind=SpanKind.LLM,
            name="chat",
            llm=LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
                response=LLMResponse(stop_reason=StopReason.MAX_TOKENS),
            ),
        ).finish()
        ConsoleExporter(stream=buf).export([span])
        assert "stop=max_tokens ⚠" in buf.getvalue()

    def test_json_exporter_emits_one_object_per_line(self):
        import json

        buf = io.StringIO()
        JSONExporter(stream=buf).export([_span("a"), _span("b")])
        lines = buf.getvalue().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["name"] == "a"


class TestConsoleShowsNewFields:
    """The console is a curated subset, but the high-value recent fields must
    appear WHEN PRESENT — otherwise the reasoning/latency/agent work is invisible
    on the surface people actually watch in dev."""

    def _line(self, span) -> str:
        buf = io.StringIO()
        ConsoleExporter(stream=buf).export([span])
        return buf.getvalue()

    def test_a_plain_call_stays_a_plain_line(self):
        from tracer.schema import LLMResponse

        span = Span(
            kind=SpanKind.LLM, name="chat",
            llm=LLMSpanData(
                request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
                response=LLMResponse(stop_reason=StopReason.END_TURN),
                usage=TokenUsage(input_tokens=100, output_tokens=10),
            ),
        ).finish()
        line = self._line(span)
        # No reasoning/latency noise when there is none to show.
        assert "effort" not in line
        assert "ttft" not in line
        assert "thinking" not in line

    def test_reasoning_and_latency_appear_when_present(self):
        from tracer.schema import LLMResponse, namespace_effort

        span = Span(
            kind=SpanKind.LLM, name="chat",
            llm=LLMSpanData(
                request=LLMRequest(
                    provider="anthropic", model="claude-opus-4-8",
                    effort=namespace_effort("anthropic", "xhigh"),
                ),
                response=LLMResponse(stop_reason=StopReason.END_TURN),
                usage=TokenUsage(input_tokens=100, output_tokens=10),
                time_to_first_token_ms=418.0,
                output_tokens_per_second=41.5,
            ),
        ).finish()
        line = self._line(span)
        assert "effort=anthropic:xhigh" in line   # namespaced, as stored
        assert "ttft=418ms" in line
        assert "tps=42" in line

    def test_agent_run_shows_the_rollup(self):
        from tracer.schema import AgentSpanData, SubtreeTiming
        from tracer.types import TerminationReason

        span = Span(
            kind=SpanKind.AGENT, name="agent",
            agent=AgentSpanData(
                agent_name="agent", total_steps=3, task_succeeded=True,
                termination_reason=TerminationReason.GOAL_REACHED,
            ),
            timing=SubtreeTiming(llm_ms=10, tool_ms=240),
        ).finish()
        line = self._line(span)
        assert "task=ok" in line
        assert "steps=3" in line
        assert "time_in=tool" in line   # the run was tool-bound

    def test_pii_count_shows_on_any_span(self):
        span = Span(kind=SpanKind.TOOL, name="t").finish()
        span.attributes["tracer.pii.count"] = 4
        assert "pii=4" in self._line(span)
