"""OTLP exporter — the reason Tracer needs no vendor SDKs.

This is the single exporter that reaches the entire OpenTelemetry ecosystem.
"Support Langfuse" means pointing this at Langfuse's OTLP endpoint; Phoenix,
Tempo, Jaeger, Datadog and Grafana are the same exporter with a different URL.
That is the whole payoff of the OTel-semconv decision (design doc §5.1/§5.2) —
one integration instead of N vendor adapters that rot as their APIs drift.

Requires the ``otel`` extra:  pip install 'tracer[otel]'
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from ..schema import Span
from ..semconv import to_otel_attributes
from ..types import SpanKind, SpanStatus

log = logging.getLogger(__name__)

_MASK_128 = (1 << 128) - 1
_MASK_64 = (1 << 64) - 1

_MISSING_DEPS = (
    "The OTLP exporter needs the 'otel' extra. Install it with:\n"
    "    pip install 'tracer[otel]'"
)


def _to_trace_id(hex_id: str) -> int:
    """Our ids are uuid4 hex (128-bit). OTel wants an int trace id."""
    return int(hex_id, 16) & _MASK_128


def _to_span_id(hex_id: str) -> int:
    """OTel span ids are 64-bit; ours are 128.

    Hash rather than fold. XOR-folding the two halves looks appealing but
    collapses symmetric pairs — ``high=0,low=1`` and ``high=1,low=0`` both fold
    to 1. With uuid4 ids that is vanishingly unlikely, but it would bite anyone
    who supplies structured span ids, and a silent id collision is a
    particularly nasty class of bug to debug. Hashing all 128 bits costs
    microseconds and removes the failure mode entirely.

    ``or 1`` because OTel treats span id 0 as invalid.
    """
    digest = hashlib.blake2b(hex_id.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") or 1


def _sanitize(attrs: dict[str, Any]) -> dict[str, Any]:
    """OTel attribute values must be primitives or homogeneous sequences of
    them. Anything richer (a dict in the escape hatch) becomes JSON so it is
    still queryable rather than silently dropped."""
    clean: dict[str, Any] = {}
    for key, value in attrs.items():
        if isinstance(value, (bool, int, float, str)):
            clean[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(v, (bool, int, float, str)) for v in value
        ):
            clean[key] = list(value)
        elif value is None:
            continue
        else:
            clean[key] = json.dumps(value, default=str)
    return clean


class OTLPExporter:
    """Convert Tracer spans to OTel ReadableSpans and ship them over OTLP/HTTP."""

    def __init__(
        self,
        endpoint: str,
        headers: dict[str, str] | None = None,
        *,
        service_name: str = "tracer",
        timeout_s: int = 10,
    ) -> None:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise ImportError(_MISSING_DEPS) from exc

        self._endpoint = endpoint
        self._delegate = OTLPSpanExporter(
            endpoint=endpoint, headers=headers or {}, timeout=timeout_s
        )
        self._resource = Resource.create({"service.name": service_name})

    def export(self, spans: list[Span]) -> None:
        readable = [self._to_readable(s) for s in spans]
        result = self._delegate.export(readable)
        # OTel returns an enum rather than raising. Convert failure into an
        # exception so BatchingExporter's retry and circuit breaker engage.
        if getattr(result, "name", "") == "FAILURE":
            raise RuntimeError(f"OTLP export to {self._endpoint} failed")

    def _to_readable(self, span: Span):
        from opentelemetry.sdk.trace import ReadableSpan
        from opentelemetry.trace import SpanContext, TraceFlags
        from opentelemetry.trace import SpanKind as OTelKind
        from opentelemetry.trace.status import Status, StatusCode

        context = SpanContext(
            trace_id=_to_trace_id(span.trace_id),
            span_id=_to_span_id(span.span_id),
            is_remote=False,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
        parent = None
        if span.parent_span_id:
            parent = SpanContext(
                trace_id=_to_trace_id(span.trace_id),
                span_id=_to_span_id(span.parent_span_id),
                is_remote=False,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )

        status = (
            Status(StatusCode.ERROR)
            if span.status is SpanStatus.ERROR
            else Status(StatusCode.OK)
        )

        return ReadableSpan(
            name=span.name,
            context=context,
            parent=parent,
            resource=self._resource,
            attributes=_sanitize(to_otel_attributes(span)),
            kind=(
                OTelKind.CLIENT
                if span.kind in (SpanKind.LLM, SpanKind.EMBEDDING)
                else OTelKind.INTERNAL
            ),
            status=status,
            start_time=_to_ns(span.start_time),
            end_time=_to_ns(span.end_time) if span.end_time else None,
        )

    def shutdown(self) -> None:
        self._delegate.shutdown()


def _to_ns(dt) -> int:
    return int(dt.timestamp() * 1_000_000_000)
