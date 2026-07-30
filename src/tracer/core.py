"""The Tracer — span lifecycle, context propagation, processor pipeline, export.

The governing rule of this module: **Tracer must never break or slow the
application it observes.** Concretely that means every public entry point here
is wrapped so that a bug in Tracer surfaces as a log line and a missing span,
never as an exception in the caller's request path. It also means the fast path
does no I/O — finishing a span enqueues it and returns.
"""

from __future__ import annotations

import logging
import traceback
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from . import context as ctx
from .exporters.base import BatchingExporter, Exporter, FanOutExporter
from .processors import (
    AgentLatencyProcessor,
    CacheMissDetector,
    CostProcessor,
    Processor,
    RedactionProcessor,
    SamplingProcessor,
)
from .redaction import Redactor
from .sampling import Sampler, default_sampler
from .schema import AgentSpanData, ErrorInfo, Span
from .types import ErrorType, SpanKind, SpanStatus

log = logging.getLogger(__name__)


def default_processors(
    environment: str,
    *,
    sampler: Sampler | None = None,
    redactor: Redactor | None = None,
    redact: bool = True,
) -> list[Processor]:
    """The default pipeline. **Order is load-bearing.**

    1. ``CostProcessor``      — price the call.
    2. ``CacheMissDetector``  — flag a suspected cache miss. Must precede
       sampling, because the sampler reads that flag to decide the span is
       interesting enough to keep.
    3. ``SamplingProcessor``  — drop, or strip payloads. Before redaction: no
       point scrubbing text we are about to throw away.
    4. ``RedactionProcessor`` — **LAST, immediately before export.** This is the
       security property: the redactor is the final thing to touch a span, so no
       exporter can ever receive an unredacted payload. Moving it earlier, or
       adding a processor after it that re-introduces text, breaks that.
    """
    return [
        CostProcessor(),
        AgentLatencyProcessor(),
        CacheMissDetector(),
        SamplingProcessor(sampler or default_sampler(environment)),
        RedactionProcessor(redactor, enabled=redact),
    ]


class Tracer:
    def __init__(
        self,
        exporters: list[Exporter] | None = None,
        *,
        environment: str = "dev",
        release: str | None = None,
        git_sha: str | None = None,
        processors: list[Processor] | None = None,
        sampler: Sampler | None = None,
        redactor: Redactor | None = None,
        redact: bool = True,
        enabled: bool = True,
    ) -> None:
        self.environment = environment
        self.release = release
        self.git_sha = git_sha
        self.enabled = enabled

        self._processors: list[Processor] = (
            processors
            if processors is not None
            else default_processors(
                environment, sampler=sampler, redactor=redactor, redact=redact
            )
        )

        exporters = exporters or []
        # Every exporter gets the batching/retry/circuit-breaker wrapper, so no
        # concrete exporter has to reimplement any of it.
        wrapped: list[Exporter] = [
            e if isinstance(e, BatchingExporter) else BatchingExporter(e)
            for e in exporters
        ]
        self._exporter = FanOutExporter(wrapped)

    # -- span lifecycle ---------------------------------------------------

    def start_span(self, kind: SpanKind, name: str, **fields: Any) -> Span:
        parent = ctx.current()
        span = Span(
            kind=kind,
            name=name,
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            parent_span_id=parent.span_id if parent else None,
            environment=self.environment,
            release=self.release,
            git_sha=self.git_sha,
            **fields,
        )
        if parent:
            # Inherit attribution from the enclosing context unless the caller
            # explicitly overrode it.
            for attr in (
                "run_id",
                "session_id",
                "conversation_id",
                "user_id",
                "tenant_id",
                "feature",
                "prompt_template_id",
                "prompt_version",
                "step_index",
            ):
                if getattr(span, attr) is None:
                    setattr(span, attr, getattr(parent, attr))
            span.depth = parent.depth
        return span

    def end_span(self, span: Span, status: SpanStatus = SpanStatus.OK) -> None:
        """Finish, enrich, and hand off. Never raises."""
        try:
            span.finish(status)
            processed: Span | None = span
            for processor in self._processors:
                if processed is None:
                    return
                try:
                    processed = processor.process(processed)
                except Exception as exc:  # noqa: BLE001
                    # A broken processor degrades enrichment; it must not lose
                    # the span or break the caller.
                    log.warning(
                        "Tracer processor %s failed: %s", type(processor).__name__, exc
                    )
            if processed is not None:
                self._exporter.export([processed])
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer failed to end span %r: %s", span.name, exc)

    @contextmanager
    def span(self, kind: SpanKind, name: str, **fields: Any) -> Iterator[Span]:
        """Open a span and make it the parent of anything traced inside.

        On an exception the span is marked ERROR, the error is classified, and
        the exception is **re-raised unchanged** — Tracer observes failures, it
        never swallows them.
        """
        if not self.enabled:
            yield Span(kind=kind, name=name)
            return

        span = self.start_span(kind, name, **fields)
        token = ctx.set_current(
            (ctx.current() or ctx.TraceContext(trace_id=span.trace_id)).child(
                span.span_id
            )
        )
        try:
            yield span
        except Exception as exc:
            record_error(span, exc)
            self.end_span(span, SpanStatus.ERROR)
            raise  # never swallow the application's exception
        else:
            self.end_span(span, span.status)
        finally:
            ctx.reset(token)

    # -- convenience ------------------------------------------------------

    def run(self, name: str, **fields: Any):
        """Open an agent span that also establishes a new ``run_id``.

        A run is the unit that 'cost per successful task' and 'task success
        rate' are measured against, so it deserves an explicit opener rather
        than being inferred from the top of the span tree.
        """
        run_id = fields.pop("run_id", None) or uuid.uuid4().hex
        ctx.bind(run_id=run_id)
        return self._agent_span(name, run_id, fields)

    @contextmanager
    def _agent_span(self, name: str, run_id: str, fields: dict[str, Any]):
        """An agent span WITH its AgentSpanData populated.

        `run()` used to open a bare AGENT-kind span and leave `.agent` as None —
        so wall_clock_ms, termination_reason and task_succeeded were unreachable
        for anyone using the context manager instead of the @agent decorator, and
        the run-level rollup silently did nothing. The two entry points must
        produce the same shape of span.
        """
        with self.span(SpanKind.AGENT, name, run_id=run_id, **fields) as span:
            if span.agent is None:
                span.agent = AgentSpanData(agent_name=name)
            yield span

    def bind(self, **fields: Any) -> None:
        """Attach attribution (user, tenant, feature...) to all downstream spans."""
        ctx.bind(**fields)

    def flush(self, timeout_s: float | None = None) -> None:
        for exporter in self._exporter.exporters:
            if isinstance(exporter, BatchingExporter):
                exporter.flush(timeout_s)

    def shutdown(self) -> None:
        self._exporter.shutdown()

    @property
    def exporters(self) -> list[Exporter]:
        return self._exporter.exporters


# Where `record_error` remembers the originating failing step. It lives on the
# exception object itself, so it rides the natural unwind up to the agent span
# with no global state to leak or clean up.
_ORIGIN_ATTR = "_tracer_origin_step"

# A stack trace is bounded so a deep-recursion failure cannot produce a
# multi-megabyte span. We keep the TAIL — the innermost frames and the exception
# line are where the fault is; the outer frames are boilerplate.
_MAX_STACK_CHARS = 12_000


def _classify(exc: Exception) -> ErrorInfo:
    """Map an SDK exception onto our error taxonomy, with its stack trace.

    We read the status code off the exception duck-typed rather than importing
    provider SDKs, so this works whether or not `anthropic` or `openai` is
    installed.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)

    if status is not None:
        error_type = ErrorType.from_status(int(status))
    elif isinstance(exc, TimeoutError):
        error_type = ErrorType.TIMEOUT
    elif isinstance(exc, ConnectionError):
        error_type = ErrorType.CONNECTION
    else:
        error_type = ErrorType.UNKNOWN

    return ErrorInfo(
        error_type=error_type,
        status_code=int(status) if status is not None else None,
        message=str(exc)[:2000],
        provider_code=getattr(exc, "type", None),
        stack_trace=_stack_trace(exc),
    )


def _stack_trace(exc: BaseException) -> str | None:
    """The formatted traceback, tail-truncated. Standard ``traceback`` output —
    file, line, function and the source line, but **never local variable
    values** — so this adds diagnostics without dumping user data into a span."""
    tb = getattr(exc, "__traceback__", None)
    if tb is None:
        return None
    try:
        text = "".join(traceback.format_exception(type(exc), exc, tb))
    except Exception:  # noqa: BLE001 - formatting must never break error capture
        return None
    if len(text) > _MAX_STACK_CHARS:
        text = "...(truncated)...\n" + text[-_MAX_STACK_CHARS:]
    return text


def record_error(span: Span, exc: BaseException) -> None:
    """Attach classified error info to ``span`` and remember the ORIGINATING
    failing step on the exception itself.

    Every error site — the ``span()`` context manager here and each provider
    instrumentor — routes through this one function, so two things are always
    true together: the span carries its classified error (with stack trace), and
    the exception carries a ``(name, kind)`` pointer to the *deepest* span that
    failed. Because the innermost span unwinds first, it writes the pointer
    first, and later re-raises up the tree do not overwrite it — an ancestor
    agent span can then name the true root-cause step in one hop instead of
    walking the whole trace tree.
    """
    if not isinstance(exc, Exception):
        return  # KeyboardInterrupt / SystemExit are not application errors
    span.error = _classify(exc)
    if not hasattr(exc, _ORIGIN_ATTR):
        try:
            setattr(exc, _ORIGIN_ATTR, (span.name, span.kind))
        except Exception:  # noqa: BLE001 - some exceptions forbid new attributes
            pass


def origin_step(exc: BaseException) -> tuple[str, SpanKind] | None:
    """The ``(name, kind)`` of the deepest span that failed, if recorded."""
    return getattr(exc, _ORIGIN_ATTR, None)


# --------------------------------------------------------------------------
# Global tracer
# --------------------------------------------------------------------------

_global: Tracer | None = None


def get_tracer() -> Tracer:
    """The process-wide tracer.

    Defaults to a disabled no-op tracer, so importing Tracer and forgetting to
    configure it costs nothing and breaks nothing.
    """
    global _global
    if _global is None:
        _global = Tracer(exporters=[], enabled=False)
    return _global


def set_tracer(tracer: Tracer) -> None:
    global _global
    _global = tracer
