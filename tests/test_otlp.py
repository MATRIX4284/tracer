"""OTLP conversion.

This is the exporter that makes Langfuse / Phoenix / Tempo / Datadog reachable
without a vendor SDK, so what matters is that a Tracer span becomes a *valid*
OTel span: real ids, real timestamps, and attribute values of types OTel accepts.
No network here — we assert on the converted ReadableSpan.
"""

from __future__ import annotations

import pytest

from tracer.exporters.otlp import OTLPExporter, _sanitize, _to_span_id, _to_trace_id
from tracer.schema import LLMRequest, LLMResponse, LLMSpanData, Span, TokenUsage
from tracer.types import SpanKind, StopReason

pytest.importorskip("opentelemetry.sdk")


@pytest.fixture
def exporter():
    return OTLPExporter(endpoint="http://localhost:4318/v1/traces")


def _llm_span() -> Span:
    span = Span(
        kind=SpanKind.LLM,
        name="anthropic.messages.create",
        run_id="run-1",
        user_id="u-1",
        llm=LLMSpanData(
            request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
            response=LLMResponse(
                model="claude-opus-4-8", stop_reason=StopReason.MAX_TOKENS
            ),
            usage=TokenUsage(
                input_tokens=4_000,
                cache_read_input_tokens=196_000,
                output_tokens=500,
            ),
        ),
    )
    return span.finish()


class TestIdConversion:
    def test_trace_id_is_128_bit(self):
        tid = _to_trace_id("9a117f3e557e41ea95eff008e2957854")
        assert 0 < tid < (1 << 128)

    def test_span_id_is_64_bit_and_deterministic(self):
        a = _to_span_id("9a117f3e557e41ea95eff008e2957854")
        assert 0 < a < (1 << 64)
        assert a == _to_span_id("9a117f3e557e41ea95eff008e2957854")

    def test_symmetric_ids_do_not_collide(self):
        """Regression guard. An XOR-fold of the two 64-bit halves collapses
        these two ids onto the same value; hashing all 128 bits does not.
        A silent span-id collision is a miserable bug to track down."""
        a = _to_span_id("00000000000000000000000000000001")
        b = _to_span_id("00000000000000010000000000000000")
        assert a != b

    def test_no_collisions_across_many_real_ids(self):
        import uuid

        ids = {_to_span_id(uuid.uuid4().hex) for _ in range(10_000)}
        assert len(ids) == 10_000


class TestSanitize:
    def test_primitives_pass_through(self):
        out = _sanitize({"a": 1, "b": "x", "c": True, "d": 1.5})
        assert out == {"a": 1, "b": "x", "c": True, "d": 1.5}

    def test_homogeneous_lists_pass_through(self):
        assert _sanitize({"r": ["max_tokens"]}) == {"r": ["max_tokens"]}

    def test_rich_values_become_json_rather_than_being_dropped(self):
        """A dict in the escape hatch must stay queryable, not vanish."""
        out = _sanitize({"meta": {"k": "v"}})
        assert out["meta"] == '{"k": "v"}'

    def test_nones_are_dropped(self):
        assert _sanitize({"a": None}) == {}


class TestReadableSpan:
    def test_produces_a_valid_otel_span(self, exporter):
        readable = exporter._to_readable(_llm_span())

        assert readable.name == "anthropic.messages.create"
        assert readable.context.trace_id > 0
        assert readable.context.span_id > 0
        assert readable.start_time > 0
        assert readable.end_time >= readable.start_time

    def test_standard_genai_attributes_are_present(self, exporter):
        attrs = dict(exporter._to_readable(_llm_span()).attributes)
        # These are what an off-the-shelf backend already understands.
        assert attrs["gen_ai.system"] == "anthropic"
        assert attrs["gen_ai.request.model"] == "claude-opus-4-8"
        assert attrs["gen_ai.usage.output_tokens"] == 500
        assert attrs["gen_ai.response.finish_reasons"] == ["max_tokens"]

    def test_tracer_extensions_carry_what_the_semconv_cannot(self, exporter):
        attrs = dict(exporter._to_readable(_llm_span()).attributes)
        # The cache-aware numbers no standard field can express.
        assert attrs["tracer.usage.total_input_tokens"] == 200_000
        assert attrs["tracer.usage.cache_read_input_tokens"] == 196_000
        assert attrs["tracer.response.silent_failure"] is True

    def test_parent_child_relationship_survives_conversion(self, exporter):
        parent = _llm_span()
        child = Span(
            kind=SpanKind.TOOL,
            name="search",
            trace_id=parent.trace_id,
            parent_span_id=parent.span_id,
        ).finish()

        readable = exporter._to_readable(child)
        assert readable.parent is not None
        assert readable.parent.span_id == _to_span_id(parent.span_id)
        assert readable.context.trace_id == readable.parent.trace_id

    def test_export_failure_raises_so_the_circuit_breaker_engages(self, exporter):
        """OTel returns an enum instead of raising. We convert failure into an
        exception so BatchingExporter's retry and circuit breaker see it."""

        class Failure:
            name = "FAILURE"

        exporter._delegate.export = lambda spans: Failure()

        with pytest.raises(RuntimeError, match="OTLP export"):
            exporter.export([_llm_span()])
