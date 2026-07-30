"""The Prometheus exporter: spans folded into counters and histograms.

Metrics are a different shape from traces — a rate/distribution across all calls,
not a record of one. These tests assert the fold is correct: the right family,
the right labels, the right value, and that a bad span can never break export
(which would otherwise make BatchingExporter retry and double-count a counter).
"""

from __future__ import annotations

from datetime import timedelta

import pytest

pytest.importorskip("prometheus_client")

from tracer.exporters.prometheus import PrometheusExporter
from tracer.schema import (
    AgentSpanData,
    Cost,
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    Span,
    TokenUsage,
    ToolSpanData,
)
from tracer.types import ErrorType, SpanKind, SpanStatus, StopReason
from tracer import semconv
from tracer.schema import ErrorInfo


def _with_duration(span: Span, ms: float) -> Span:
    span.end_time = span.start_time + timedelta(milliseconds=ms)
    return span


def _llm_span(
    *, provider="openai", model="gpt-4o", input_=1_000, output=200, cache_read=0,
    cache_write=0, cost=None, ttft=None, tps=None, stop=StopReason.END_TURN,
    duration_ms=100.0, status=SpanStatus.OK, attrs=None,
) -> Span:
    span = Span(
        kind=SpanKind.LLM, name="chat", status=status,
        llm=LLMSpanData(
            request=LLMRequest(provider=provider, model=model),
            usage=TokenUsage(
                input_tokens=input_, output_tokens=output,
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_write,
            ),
            response=LLMResponse(stop_reason=stop),
            cost=cost,
            time_to_first_token_ms=ttft,
            output_tokens_per_second=tps,
        ),
    )
    if attrs:
        span.attributes.update(attrs)
    return _with_duration(span, duration_ms)


@pytest.fixture
def exp() -> PrometheusExporter:
    # A fresh private registry per test — no cross-test bleed, no port opened.
    return PrometheusExporter()


def val(exp, name, **labels):
    return exp.registry.get_sample_value(name, labels)


class TestLLMMetrics:
    def test_requests_tokens_and_cost(self, exp):
        exp.export([_llm_span(
            input_=1_000, output=200, cache_read=5_000,
            cost=Cost(input_cost=0.01, output_cost=0.02),
        )])
        L = {"provider": "openai", "model": "gpt-4o"}
        assert val(exp, "tracer_llm_requests_total", **L, status="ok") == 1
        assert val(exp, "tracer_llm_tokens_total", **L, kind="input") == 1_000
        assert val(exp, "tracer_llm_tokens_total", **L, kind="output") == 200
        assert val(exp, "tracer_llm_tokens_total", **L, kind="cache_read") == 5_000
        assert val(exp, "tracer_llm_cost_usd_total", **L) == pytest.approx(0.03)

    def test_latency_histograms_only_when_present(self, exp):
        exp.export([_llm_span(ttft=150.0, tps=42.0, duration_ms=800.0)])
        L = {"provider": "openai", "model": "gpt-4o"}
        assert val(exp, "tracer_llm_ttft_ms_count", **L) == 1
        assert val(exp, "tracer_llm_ttft_ms_sum", **L) == pytest.approx(150.0)
        assert val(exp, "tracer_llm_output_tps_count", **L) == 1
        assert val(exp, "tracer_llm_duration_ms_count", **L) == 1

        # A non-streamed call carries no TTFT — it must not be observed as 0.
        exp2 = PrometheusExporter()
        exp2.export([_llm_span(ttft=None)])
        assert val(exp2, "tracer_llm_ttft_ms_count", **L) is None

    def test_silent_failure_is_counted(self, exp):
        exp.export([_llm_span(stop=StopReason.MAX_TOKENS)])
        assert val(
            exp, "tracer_silent_failures_total",
            provider="openai", model="gpt-4o", stop_reason="max_tokens",
        ) == 1

    def test_suspected_cache_miss_is_counted(self, exp):
        exp.export([_llm_span(attrs={semconv.T_CACHE_SUSPECTED_MISS: True})])
        assert val(
            exp, "tracer_cache_suspected_misses_total",
            provider="openai", model="gpt-4o",
        ) == 1

    def test_label_uses_request_family_not_response_snapshot(self, exp):
        """gpt-4o, not gpt-4o-2024-11-20 — keeps label cardinality bounded."""
        span = _llm_span(model="gpt-4o")
        span.llm.response.model = "gpt-4o-2024-11-20"
        exp.export([span])
        assert val(
            exp, "tracer_llm_requests_total",
            provider="openai", model="gpt-4o", status="ok",
        ) == 1


class TestAgentAndToolMetrics:
    def test_agent_run_outcome_and_duration(self, exp):
        span = Span(
            kind=SpanKind.AGENT, name="researcher",
            agent=AgentSpanData(agent_name="researcher", task_succeeded=True,
                                wall_clock_ms=1_200.0),
        )
        exp.export([_with_duration(span, 1_200.0)])
        assert val(exp, "tracer_agent_runs_total", agent="researcher", outcome="succeeded") == 1
        assert val(exp, "tracer_agent_duration_ms_count", agent="researcher") == 1
        assert val(exp, "tracer_agent_duration_ms_sum", agent="researcher") == pytest.approx(1_200.0)

    def test_failed_agent_outcome(self, exp):
        span = Span(kind=SpanKind.AGENT, name="a",
                    agent=AgentSpanData(agent_name="a", task_succeeded=False))
        exp.export([span.finish()])
        assert val(exp, "tracer_agent_runs_total", agent="a", outcome="failed") == 1

    def test_tool_calls_and_duration(self, exp):
        span = Span(kind=SpanKind.TOOL, name="search",
                    tool=ToolSpanData(tool_name="search"))
        exp.export([_with_duration(span, 200.0)])
        assert val(exp, "tracer_tool_calls_total", tool="search", status="ok") == 1
        assert val(exp, "tracer_tool_duration_ms_sum", tool="search") == pytest.approx(200.0)


class TestGeneralMetrics:
    def test_spans_and_errors(self, exp):
        span = Span(kind=SpanKind.TOOL, name="charge",
                    tool=ToolSpanData(tool_name="charge"),
                    error=ErrorInfo(error_type=ErrorType.CONNECTION))
        span.status = SpanStatus.ERROR
        exp.export([span.finish(SpanStatus.ERROR)])
        assert val(exp, "tracer_spans_total", kind="tool", status="error") == 1
        assert val(exp, "tracer_errors_total", span_kind="tool",
                   error_type="connection_error") == 1

    def test_pii_count_is_summed(self, exp):
        exp.export([_llm_span(attrs={semconv.T_PII_COUNT: 3})])
        assert val(exp, "tracer_pii_detected_total") == 3


class TestRobustness:
    def test_export_never_raises_even_if_a_metric_update_blows_up(self, exp):
        """A raise here would make BatchingExporter retry and double-count."""
        class Boom:
            def labels(self, *a, **k):
                raise RuntimeError("boom")
        exp._spans = Boom()
        exp.export([_llm_span()])  # must not raise

    def test_metrics_are_exposed_in_text_format(self, exp):
        from prometheus_client import generate_latest
        exp.export([_llm_span(cost=Cost(input_cost=0.01))])
        body = generate_latest(exp.registry).decode()
        assert "tracer_llm_requests_total" in body
        assert 'provider="openai"' in body

    def test_wsgi_and_asgi_apps_are_available(self, exp):
        assert callable(exp.wsgi_app())
        assert exp.asgi_app() is not None
