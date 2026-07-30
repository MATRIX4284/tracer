"""Sampling.

Three properties, each guarding against a way the naive design fails silently:

1. **Trace-consistent** — every span in a trace makes the same decision, so you
   never get half a trace.
2. **Cost stays exact** — payload sampling and span sampling are separate, so a
   1% payload sample still reports 100% of spend.
3. **Failures are always kept** — a uniform 10% sample of a 0.5% event means you
   effectively never see it.
"""

from __future__ import annotations

import uuid

import pytest

import tracer
from tracer.sampling import (
    AlwaysOn,
    NeverSamplePayloads,
    ProbabilisticSampler,
    _bucket,
    default_sampler,
)
from tracer.schema import (
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    Span,
    TokenUsage,
    ToolSpanData,
)
from tracer.types import SpanKind, SpanStatus, StopReason


def _span(trace_id: str | None = None, **kw) -> Span:
    return Span(
        kind=SpanKind.LLM,
        name="call",
        trace_id=trace_id or uuid.uuid4().hex,
        **kw,
    )


class TestTraceConsistency:
    def test_every_span_in_a_trace_makes_the_same_decision(self):
        """The bug this prevents: decide per-span and you keep a child whose
        parent was dropped. Orphans and half-trees, precisely when you most need
        to follow a request end to end."""
        sampler = ProbabilisticSampler(payload_rate=0.5)
        trace_id = uuid.uuid4().hex

        decisions = {
            sampler.sample(_span(trace_id)).keep_payload for _ in range(20)
        }
        assert len(decisions) == 1  # unanimous, with no state propagated

    def test_the_decision_is_derived_from_the_trace_id_not_from_chance(self):
        a = _bucket("9a117f3e557e41ea95eff008e2957854")
        assert a == _bucket("9a117f3e557e41ea95eff008e2957854")
        assert 0 <= a < 10_000

    def test_the_rate_is_actually_honoured(self):
        sampler = ProbabilisticSampler(payload_rate=0.1)
        kept = sum(
            sampler.sample(_span()).keep_payload for _ in range(5_000)
        )
        assert 300 < kept < 700  # ~10% of 5000, with slack for hash variance


class TestCostAccountingSurvivesSampling:
    def test_a_sampled_out_span_still_reports_tokens_and_cost(self):
        """The reason payload sampling and span sampling are separate settings.

        Drop 90% of spans and your cost dashboard shows 10% of your spend. Here
        we drop the *text* and keep the *integers* — so cost stays exact at a 1%
        payload sample.
        """
        sampler = ProbabilisticSampler(payload_rate=0.0)  # keep no payloads at all
        from tracer.processors import SamplingProcessor

        span = _span()
        span.llm = LLMSpanData(
            request=LLMRequest(
                provider="anthropic",
                model="claude-opus-4-8",
                system_prompt="a very expensive prompt",
                messages=[{"role": "user", "content": "secret question"}],
            ),
            response=LLMResponse(completion="secret answer"),
            usage=TokenUsage(input_tokens=1_000, output_tokens=500),
        )

        out = SamplingProcessor(sampler).process(span)

        # The measurements survive.
        assert out is not None
        assert out.llm.usage.input_tokens == 1_000
        assert out.llm.usage.output_tokens == 500
        # The text does not.
        assert out.llm.request.system_prompt is None
        assert out.llm.request.messages == []
        assert out.llm.response.completion is None
        assert out.attributes["tracer.payloads_dropped"] is True

    def test_span_rate_below_one_actually_drops_spans(self):
        from tracer.processors import SamplingProcessor

        proc = SamplingProcessor(ProbabilisticSampler(payload_rate=0.0, span_rate=0.0))
        assert proc.process(_span()) is None


class TestAlwaysKeepTheInteresting:
    """Uniform sampling never shows you the rare failure. These are the spans
    worth keeping at any rate."""

    def _harsh(self) -> ProbabilisticSampler:
        return ProbabilisticSampler(payload_rate=0.0, span_rate=0.0)

    def test_errors_are_kept_even_at_zero_percent(self):
        span = _span(status=SpanStatus.ERROR)
        decision = self._harsh().sample(span)
        assert decision.keep_span and decision.keep_payload
        assert decision.reason == "keep:error"

    @pytest.mark.parametrize(
        "reason",
        [StopReason.MAX_TOKENS, StopReason.REFUSAL, StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED],
    )
    def test_silent_failures_are_kept_even_at_zero_percent(self, reason):
        """A 200 OK with a truncated or refused answer. The single most valuable
        span to have the payload for, and the one uniform sampling loses."""
        span = _span()
        span.llm = LLMSpanData(
            request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
            response=LLMResponse(stop_reason=reason),
        )
        decision = self._harsh().sample(span)
        assert decision.keep_span and decision.keep_payload
        assert decision.reason.startswith("keep:silent_failure")

    def test_suspected_cache_misses_are_kept(self):
        span = _span()
        span.attributes["tracer.cache.suspected_miss"] = True
        assert self._harsh().sample(span).keep_span

    def test_tool_anomalies_are_kept(self):
        span = Span(kind=SpanKind.TOOL, name="t")
        span.tool = ToolSpanData(tool_name="t", hallucinated=True)
        assert self._harsh().sample(span).keep_span

    def test_a_boring_span_is_still_dropped(self):
        """Otherwise "keep the interesting" quietly becomes "keep everything"."""
        span = _span()
        span.llm = LLMSpanData(
            request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
            response=LLMResponse(stop_reason=StopReason.END_TURN),
        )
        assert self._harsh().sample(span).keep_span is False


class TestSamplers:
    def test_always_on(self):
        d = AlwaysOn().sample(_span())
        assert d.keep_span and d.keep_payload

    def test_never_sample_payloads_keeps_metrics(self):
        """For regulated environments: the safest payload is the one never
        captured. You keep cost, latency and errors; you lose 'what was said'."""
        d = NeverSamplePayloads().sample(_span())
        assert d.keep_span is True
        assert d.keep_payload is False

    def test_rates_are_validated(self):
        with pytest.raises(ValueError):
            ProbabilisticSampler(payload_rate=1.5)

    def test_environment_defaults(self):
        assert isinstance(default_sampler("dev"), AlwaysOn)
        prod = default_sampler("prod")
        assert isinstance(prod, ProbabilisticSampler)
        assert prod.payload_rate == 0.1
        assert prod.span_rate == 1.0  # cost stays exact by default


class TestEndToEnd:
    def test_prod_defaults_keep_cost_but_sample_payloads(self, memory):
        from tracer.core import Tracer
        from tracer.exporters.base import FanOutExporter

        t = Tracer(exporters=[memory], environment="prod")
        t._exporter = FanOutExporter([memory])

        # 300, not 50. Sampling is probabilistic, so a small n makes the
        # "at least one kept" assertion FLAKY: at payload_rate=0.1, P(zero kept
        # out of 50) = 0.9^50 ≈ 0.5% — a test that fails ~1 run in 200. At 300 it
        # is 1e-14. A flaky test in a suite about honest measurement is worse
        # than no test.
        n = 300
        for i in range(n):
            with t.span(SpanKind.LLM, "call") as span:
                span.llm = LLMSpanData(
                    request=LLMRequest(
                        provider="anthropic",
                        model="claude-opus-4-8",
                        messages=[{"role": "user", "content": f"question {i}"}],
                    ),
                    response=LLMResponse(
                        completion=f"answer {i}", stop_reason=StopReason.END_TURN
                    ),
                    usage=TokenUsage(input_tokens=1_000, output_tokens=100),
                )

        # Every span was exported -> cost is exact, not extrapolated.
        assert len(memory.spans) == n
        total_cost = sum(s.llm.cost.total for s in memory.spans)
        assert total_cost == pytest.approx(n * (1_000 * 5 / 1e6 + 100 * 25 / 1e6))

        # ...but only ~10% kept their prompts. Band is wide enough to be robust
        # and tight enough to catch "sampling silently stopped working".
        with_payload = [s for s in memory.spans if s.llm.response.completion]
        assert 0.03 * n < len(with_payload) < 0.25 * n, (
            f"kept {len(with_payload)}/{n}; expected ~10%"
        )
