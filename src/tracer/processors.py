"""The processor pipeline.

Processors run on span finish, in order, *before any exporter sees the span*.
That ordering is a security property, not a convenience: it is what guarantees
no exporter can ever receive an unredacted payload once Phase 2 lands the
redactor here.

A processor returns the span (possibly mutated) or ``None`` to drop it. Every
processor is invoked inside a try/except by the Tracer — a broken processor
degrades enrichment, it does not break the application.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from .pricing import PricingTable, default_table
from .redaction import RedactionResult, Redactor
from .sampling import AlwaysOn, Sampler
from .types import SpanKind
from . import semconv
from .schema import Span, SubtreeTiming

log = logging.getLogger(__name__)


@runtime_checkable
class Processor(Protocol):
    def process(self, span: Span) -> Span | None:
        """Return the span, or None to drop it."""
        ...


class CostProcessor:
    """Price every LLM span using the Phase 0 engine.

    Cost is computed here rather than at the call site for two reasons. It keeps
    the instrumentation dumb (it only records tokens), and it means the price is
    resolved against the span's own timestamp — so a replayed or backfilled span
    is priced with the rates that were in effect when it happened, not today's.
    """

    def __init__(self, table: PricingTable | None = None) -> None:
        self._table = table or default_table()

    def process(self, span: Span) -> Span:
        if span.llm is None or span.llm.cost is not None:
            return span

        # Price against the model that actually served the response — a
        # server-side fallback can silently swap it, and billing follows the
        # model that ran, not the one that was asked for.
        model = span.llm.request.model
        if span.llm.response and span.llm.response.model:
            model = span.llm.response.model

        span.llm.cost = self._table.cost(
            span.llm.request.provider,
            model,
            span.llm.usage,
            as_of=span.start_time,
        )
        return span


class AgentLatencyProcessor:
    """Roll subtree timing up the span tree: where did the time actually go?

    Answers the three agent-latency questions that per-call metrics cannot:

    * **Turn latency** — one step including its tool calls. Any chain span (a
      LangGraph node, a step you opened) gets a ``timing`` block, so you see not
      just how long the turn took but what it spent the time *on*.
    * **Time-to-final-answer** — ``agent.wall_clock_ms``. What a user of an agent
      actually experiences. Not the sum of the LLM calls.
    * **Tool round-trip vs. model inference, separated** — ``timing.tool_ms`` vs
      ``timing.llm_ms``. "The agent is slow" is usually a tool, and no per-call
      metric can tell you that: every span looks fine while the run takes 40s.

    **How, and why this is not the backend's job.** I previously left
    ``summed_span_ms`` unpopulated and justified it as "needs child aggregation,
    belongs in the backend". That was a cop-out: children always finish *before*
    their parent, so by the time an agent span reaches this processor every
    descendant has already passed through. Each span rolls its own subtree up to
    its parent on finish, so the parent inherits the whole tree in O(1) per span —
    no tree walk, no second pass.

    Memory is bounded: an entry is created when a child finishes and popped when
    its parent does. Orphans (a parent that never finishes) would leak, so the
    map is capped.
    """

    # One entry per open parent. Real trees are shallow and short-lived; the cap
    # only matters if spans are orphaned, which is a bug elsewhere.
    def __init__(self, max_tracked: int = 50_000) -> None:
        self._pending: dict[str, SubtreeTiming] = {}
        self._max = max_tracked

    _BUCKET = {
        SpanKind.LLM: "llm_ms",
        SpanKind.TOOL: "tool_ms",
        SpanKind.RETRIEVER: "retrieval_ms",
        SpanKind.EMBEDDING: "embedding_ms",
        SpanKind.RERANKER: "retrieval_ms",
        SpanKind.GUARDRAIL: "guardrail_ms",
    }

    def process(self, span: Span) -> Span:
        # 1. Claim whatever my descendants rolled up to me.
        mine = self._pending.pop(span.span_id, None)

        if mine is not None:
            span.timing = mine

        # 2. Roll my whole subtree — my descendants PLUS me — up to my parent.
        if span.parent_span_id:
            if len(self._pending) < self._max:
                parent = self._pending.setdefault(span.parent_span_id, SubtreeTiming())
                if mine is not None:
                    _merge(parent, mine)
                _add_self(parent, span)
            elif len(self._pending) == self._max:
                log.warning(
                    "Tracer: subtree-timing map hit %d entries; further roll-ups "
                    "are skipped. This usually means spans are being orphaned.",
                    self._max,
                )

        # 3. If I'm an agent run, publish the run-level numbers.
        #    Key on KIND, not on `span.agent` being present: a span opened
        #    without the payload would otherwise silently skip the rollup.
        if span.kind is SpanKind.AGENT and span.agent is not None:
            wall = span.duration_ms
            span.agent.wall_clock_ms = wall
            if span.timing is not None:
                span.agent.summed_span_ms = span.timing.summed_ms
                if wall and wall > 0:
                    span.agent.parallelism_ratio = span.timing.summed_ms / wall

        return span


def _merge(into: SubtreeTiming, other: SubtreeTiming) -> None:
    into.llm_ms += other.llm_ms
    into.tool_ms += other.tool_ms
    into.retrieval_ms += other.retrieval_ms
    into.embedding_ms += other.embedding_ms
    into.guardrail_ms += other.guardrail_ms
    into.other_ms += other.other_ms
    into.summed_ms += other.summed_ms
    into.child_count += other.child_count
    into.llm_calls += other.llm_calls
    into.tool_calls += other.tool_calls


def _add_self(into: SubtreeTiming, span: Span) -> None:
    duration = span.duration_ms or 0.0
    bucket = AgentLatencyProcessor._BUCKET.get(span.kind, "other_ms")
    setattr(into, bucket, getattr(into, bucket) + duration)
    into.summed_ms += duration
    into.child_count += 1
    if span.kind is SpanKind.LLM:
        into.llm_calls += 1
    elif span.kind is SpanKind.TOOL:
        into.tool_calls += 1


class SamplingProcessor:
    """Apply the sampling decision.

    Runs **before** :class:`RedactionProcessor` — there is no point paying to
    redact a payload we are about to drop, and dropping is strictly cheaper than
    scrubbing.

    Two outcomes, and the distinction is the point (see ``sampling.py``):

    * ``keep_span=False``    -> the span is dropped entirely.
    * ``keep_payload=False`` -> the span is kept, but prompts, completions and
      tool payloads are **stripped**. Tokens, cost, latency, stop_reason and the
      span tree all survive. This is what keeps cost accounting exact at a 1%
      payload sample: you drop the text, not the integers.
    """

    def __init__(self, sampler: Sampler | None = None) -> None:
        self._sampler = sampler or AlwaysOn()

    def process(self, span: Span) -> Span | None:
        decision = self._sampler.sample(span)

        if not decision.keep_span:
            return None  # dropped

        span.attributes[semconv.T_SAMPLING_REASON] = decision.reason

        if not decision.keep_payload:
            _strip_payloads(span)
            span.attributes[semconv.T_PAYLOADS_DROPPED] = True

        return span


def _strip_payloads(span: Span) -> None:
    """Remove the text, keep every measurement.

    Deliberately exhaustive: anything that can hold free text a user typed, a
    model generated, or a tool returned. Missing one here is a silent leak that
    no test of the *redactor* would ever catch — which is why the test suite
    asserts on the exporter's view of the span, not on the redactor's output.
    """
    if span.llm:
        span.llm.request.system_prompt = None
        span.llm.request.messages = []
        if span.llm.response:
            span.llm.response.completion = None
            span.llm.response.tool_calls = []
    if span.tool:
        span.tool.arguments = {}
        span.tool.result = None
    if span.retrieval:
        span.retrieval.query = None
        span.retrieval.rewritten_query = None


class RedactionProcessor:
    """Scrub PII and secrets from whatever payloads survived sampling.

    **This runs in every environment, dev included.** Skipping it locally is the
    obvious optimization and the wrong one: a redaction bug would then only ever
    appear in production, which is the one place you cannot afford to discover it.
    Dev captures more payloads; it redacts them identically.

    What was found is recorded on the span (``tracer.pii.types``,
    ``tracer.pii.count``) so PII exposure becomes a *metric*. A spike of EMAIL
    hits on a route that should never see one is a signal worth alerting on —
    and you get it without anyone ever seeing an email address.
    """

    def __init__(self, redactor: Redactor | None = None, *, enabled: bool = True) -> None:
        self._redactor = redactor or Redactor()
        self._enabled = enabled

    def process(self, span: Span) -> Span:
        if not self._enabled:
            return span

        result = RedactionResult()
        r = self._redactor

        try:
            if span.llm:
                req = span.llm.request
                if req.system_prompt:
                    req.system_prompt = r.redact_text(req.system_prompt, result)
                if req.messages:
                    req.messages = r.redact_value(req.messages, result)

                if span.llm.response:
                    resp = span.llm.response
                    if resp.completion:
                        resp.completion = r.redact_text(resp.completion, result)
                    if resp.tool_calls:
                        resp.tool_calls = r.redact_value(resp.tool_calls, result)
                    if resp.structured_output:
                        resp.structured_output = r.redact_value(
                            resp.structured_output, result
                        )

            if span.tool:
                if span.tool.arguments:
                    span.tool.arguments = r.redact_value(span.tool.arguments, result)
                if span.tool.result is not None:
                    span.tool.result = r.redact_value(span.tool.result, result)

            if span.retrieval:
                if span.retrieval.query:
                    span.retrieval.query = r.redact_text(span.retrieval.query, result)
                if span.retrieval.rewritten_query:
                    span.retrieval.rewritten_query = r.redact_text(
                        span.retrieval.rewritten_query, result
                    )

            # The escape hatch is user-supplied, so it is exactly where an
            # unredacted payload is most likely to be smuggled in.
            if span.attributes:
                span.attributes = r.redact_value(span.attributes, result)

        except Exception as exc:  # noqa: BLE001
            # Fail CLOSED on content: if redaction blew up, we do not know what
            # survived, so we drop every payload rather than risk exporting one.
            log.error("Tracer redaction failed on span %r: %s — dropping payloads.", span.name, exc)
            _strip_payloads(span)
            span.attributes[semconv.T_REDACTION_FAILED] = True

        span.payloads_redacted = True
        if result.total:
            span.attributes[semconv.T_PII_TYPES] = result.types
            span.attributes[semconv.T_PII_COUNT] = result.total

        return span


class CacheMissDetector:
    """Flag LLM calls that should have hit the prompt cache and did not.

    A zero cache-read on a large prompt usually means a silent invalidator — a
    timestamp in the system prompt, an unsorted JSON dump, a tool list that
    varies per user. It costs roughly 10x on every affected request and produces
    no error, so nothing else in the stack will ever tell you about it.
    """

    def __init__(self, min_prompt_tokens: int = 4096) -> None:
        self._min = min_prompt_tokens

    def process(self, span: Span) -> Span:
        if span.llm is None:
            return span
        usage = span.llm.usage
        suspicious = (
            usage.total_input_tokens >= self._min
            and usage.cache_read_input_tokens == 0
            and usage.cache_creation_input_tokens == 0
        )
        if suspicious:
            span.attributes[semconv.T_CACHE_SUSPECTED_MISS] = True
        return span
