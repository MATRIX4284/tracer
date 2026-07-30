"""Prometheus exporter — turn spans into live metrics for Grafana.

Traces and metrics are different shapes. A span answers "what happened in this
one call"; a Prometheus metric answers "what is the rate / distribution across
all calls, right now". This exporter reads every finished span and folds it into
a handful of counters and histograms that Prometheus scrapes and Grafana charts.

## Two ways to expose it

* **Built-in server** — ``PrometheusExporter(port=9464)`` serves ``/metrics`` on
  that port. Point your Prometheus at it. Simplest for a single-process app.
* **Mount in your app** — ``exporter.asgi_app()`` / ``exporter.wsgi_app()`` gives
  you a ``/metrics`` handler to mount in FastAPI / Starlette / Flask, so you do
  not open a second port. Best for a web service, and the right choice under
  multiple worker processes (each worker exposes its own metrics; Prometheus
  scrapes each).

## Accuracy under sampling

Metrics are recorded at the exporter stage, so they count the spans that survive
sampling. Tracer's default sampler keeps **every** span (``span_rate=1.0`` — it
samples payloads, not spans), so counts and cost are EXACT by default. If you set
``span_rate < 1.0`` you are dropping whole spans, and these counts then reflect
the kept fraction (errors, silent failures and cache misses are still always
kept). Cost accuracy is the reason the default keeps all spans.

## Why ``export`` never raises

BatchingExporter retries a failed export. Retrying a metric update would
double-count a counter. So every per-span update is wrapped and swallowed: a bad
span is skipped, never retried, and the batch always "succeeds".
"""

from __future__ import annotations

import logging
from typing import Any

from .. import semconv
from ..schema import Span
from ..types import SpanKind, SpanStatus

log = logging.getLogger(__name__)

_MISSING = (
    "PrometheusExporter needs the 'prometheus_client' package. "
    "Install it with:  pip install tracer[prometheus]"
)

# Latency histogram buckets, in milliseconds. Spread from a fast local call to a
# long agent run so TTFT and time-to-final-answer both land on useful buckets.
_LATENCY_MS = (
    5, 10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000,
    10_000, 30_000, 60_000, 120_000,
)
# Output throughput buckets, tokens/sec.
_TPS = (1, 5, 10, 20, 50, 100, 150, 200, 300, 500)


class PrometheusExporter:
    """Fold spans into Prometheus metrics.

    Args:
        port: if given, start a background HTTP server exposing ``/metrics`` on
            it. Omit to expose via :meth:`asgi_app` / :meth:`wsgi_app` instead.
        addr: bind address for the built-in server (default all interfaces).
        registry: a ``CollectorRegistry`` to register on. Defaults to a private
            one, so this never collides with other Prometheus metrics in the
            process. Pass ``prometheus_client.REGISTRY`` to share the default.
        namespace: metric name prefix (``tracer`` -> ``tracer_llm_requests_total``).
    """

    def __init__(
        self,
        *,
        port: int | None = None,
        addr: str = "0.0.0.0",
        registry: Any | None = None,
        namespace: str = "tracer",
    ) -> None:
        try:
            from prometheus_client import CollectorRegistry, Counter, Histogram
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise ImportError(_MISSING) from exc

        self._registry = registry or CollectorRegistry(auto_describe=True)
        self._server = None
        ns = namespace

        def counter(name: str, doc: str, labels: list[str]):
            return Counter(f"{ns}_{name}", doc, labels, registry=self._registry)

        def histogram(name: str, doc: str, labels: list[str], buckets):
            return Histogram(
                f"{ns}_{name}", doc, labels, buckets=buckets, registry=self._registry
            )

        # -- overall ------------------------------------------------------
        self._spans = counter("spans_total", "Spans processed.", ["kind", "status"])
        self._errors = counter(
            "errors_total", "Errored spans.", ["span_kind", "error_type"]
        )
        self._pii = counter(
            "pii_detected_total", "PII items found and redacted before export.", []
        )

        # -- LLM ----------------------------------------------------------
        self._llm_requests = counter(
            "llm_requests_total", "LLM calls.", ["provider", "model", "status"]
        )
        self._llm_tokens = counter(
            "llm_tokens_total",
            "LLM tokens by kind (input/output/cache_read/cache_write).",
            ["provider", "model", "kind"],
        )
        self._llm_cost = counter(
            "llm_cost_usd_total", "LLM cost in USD.", ["provider", "model"]
        )
        self._ttft = histogram(
            "llm_ttft_ms", "Time to first token (ms).",
            ["provider", "model"], _LATENCY_MS,
        )
        self._llm_duration = histogram(
            "llm_duration_ms", "LLM call wall-clock (ms).",
            ["provider", "model"], _LATENCY_MS,
        )
        self._tps = histogram(
            "llm_output_tps", "Output throughput (tokens/sec).",
            ["provider", "model"], _TPS,
        )
        self._silent = counter(
            "silent_failures_total",
            "200-OK responses that were actually truncated or refused.",
            ["provider", "model", "stop_reason"],
        )
        self._cache_miss = counter(
            "cache_suspected_misses_total",
            "Large prompts that should have hit the cache and did not.",
            ["provider", "model"],
        )

        # -- agent & tool -------------------------------------------------
        self._agent_runs = counter(
            "agent_runs_total", "Agent runs by outcome.", ["agent", "outcome"]
        )
        self._agent_duration = histogram(
            "agent_duration_ms", "Agent time-to-final-answer (ms).",
            ["agent"], _LATENCY_MS,
        )
        self._tool_calls = counter(
            "tool_calls_total", "Tool calls.", ["tool", "status"]
        )
        self._tool_duration = histogram(
            "tool_duration_ms", "Tool round-trip (ms).", ["tool"], _LATENCY_MS,
        )

        if port is not None:
            self._start_server(port, addr)

    # -- exporter protocol ------------------------------------------------

    def export(self, spans: list[Span]) -> None:
        for span in spans:
            try:
                self._record(span)
            except Exception as exc:  # noqa: BLE001
                # Never raise: a raise would make BatchingExporter retry the
                # batch and double-count every counter already touched.
                log.debug("Tracer: prometheus recording failed for %r: %s", span.name, exc)

    def shutdown(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception as exc:  # noqa: BLE001
                log.debug("Tracer: prometheus server shutdown failed: %s", exc)

    # -- recording --------------------------------------------------------

    def _record(self, span: Span) -> None:
        status = span.status.value
        self._spans.labels(span.kind.value, status).inc()

        if span.status is SpanStatus.ERROR and span.error is not None:
            self._errors.labels(span.kind.value, span.error.error_type.value).inc()

        pii = span.attributes.get(semconv.T_PII_COUNT)
        if pii:
            self._pii.inc(pii)

        if span.kind is SpanKind.LLM and span.llm is not None:
            self._record_llm(span, status)
        elif span.kind is SpanKind.AGENT and span.agent is not None:
            self._record_agent(span)
        elif span.kind is SpanKind.TOOL and span.tool is not None:
            self._tool_calls.labels(span.tool.tool_name, status).inc()
            if span.duration_ms is not None:
                self._tool_duration.labels(span.tool.tool_name).observe(span.duration_ms)

    def _record_llm(self, span: Span, status: str) -> None:
        llm = span.llm
        # Prefer the REQUEST model (the family, e.g. "gpt-4o") over the response
        # snapshot ("gpt-4o-2024-11-20"), to keep label cardinality bounded.
        provider = llm.request.provider or "unknown"
        model = llm.request.model or "unknown"
        u = llm.usage

        self._llm_requests.labels(provider, model, status).inc()
        if u.input_tokens:
            self._llm_tokens.labels(provider, model, "input").inc(u.input_tokens)
        if u.output_tokens:
            self._llm_tokens.labels(provider, model, "output").inc(u.output_tokens)
        if u.cache_read_input_tokens:
            self._llm_tokens.labels(provider, model, "cache_read").inc(
                u.cache_read_input_tokens
            )
        if u.cache_creation_input_tokens:
            self._llm_tokens.labels(provider, model, "cache_write").inc(
                u.cache_creation_input_tokens
            )

        if llm.cost is not None and llm.cost.total:
            self._llm_cost.labels(provider, model).inc(llm.cost.total)

        if span.duration_ms is not None:
            self._llm_duration.labels(provider, model).observe(span.duration_ms)
        if llm.time_to_first_token_ms is not None:
            self._ttft.labels(provider, model).observe(llm.time_to_first_token_ms)
        if llm.output_tokens_per_second is not None:
            self._tps.labels(provider, model).observe(llm.output_tokens_per_second)

        reason = llm.response.stop_reason if llm.response else None
        if reason is not None and reason.is_silent_failure:
            self._silent.labels(provider, model, reason.value).inc()

        if span.attributes.get(semconv.T_CACHE_SUSPECTED_MISS):
            self._cache_miss.labels(provider, model).inc()

    def _record_agent(self, span: Span) -> None:
        agent = span.agent
        outcome = (
            "succeeded" if agent.task_succeeded is True
            else "failed" if agent.task_succeeded is False
            else "unknown"
        )
        self._agent_runs.labels(agent.agent_name, outcome).inc()
        elapsed = agent.wall_clock_ms if agent.wall_clock_ms is not None else span.duration_ms
        if elapsed is not None:
            self._agent_duration.labels(agent.agent_name).observe(elapsed)

    # -- exposition -------------------------------------------------------

    @property
    def registry(self) -> Any:
        """The CollectorRegistry these metrics live on."""
        return self._registry

    def asgi_app(self) -> Any:
        """A ``/metrics`` ASGI app to mount in FastAPI / Starlette."""
        from prometheus_client import make_asgi_app

        return make_asgi_app(registry=self._registry)

    def wsgi_app(self) -> Any:
        """A ``/metrics`` WSGI app to mount in Flask / gunicorn."""
        from prometheus_client import make_wsgi_app

        return make_wsgi_app(registry=self._registry)

    def _start_server(self, port: int, addr: str) -> None:
        from prometheus_client import start_http_server

        result = start_http_server(port, addr=addr, registry=self._registry)
        # 0.20+ returns (server, thread); older returns None. Keep the server so
        # shutdown() can stop it.
        if isinstance(result, tuple):
            self._server = result[0]
        log.info("Tracer: Prometheus /metrics serving on %s:%d", addr, port)
