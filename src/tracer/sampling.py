"""Sampling.

The naive design — "keep 10% of spans" — quietly breaks two things, and both
failures are invisible until you need the data:

**1. It shreds your traces.** Decide per-span and you keep a child whose parent
was dropped. You end up with orphans and half-trees: the exact moments you most
want to follow a request end-to-end are the moments the trace has holes. The fix
is **trace-consistent head sampling**: derive the decision from the ``trace_id``,
so every span in a trace independently computes the *same* answer with no state
to propagate.

**2. It destroys your cost accounting.** Drop 90% of spans and your cost
dashboard shows 10% of your spend. You could extrapolate, but you'd be
extrapolating the number the CFO reads. So Tracer separates two decisions that
are usually conflated:

* ``payload_rate`` — what fraction of spans keep **prompts and completions**.
  This is the expensive, sensitive, high-volume part. Sample it hard.
* ``span_rate``    — what fraction of **traces are exported at all**.
  Defaults to 1.0. Every span still carries tokens and cost, which are tiny.

The result: **cost and token totals stay exact even at a 1% payload sample.** You
pay full price only for the thing that is actually expensive to store, which is
the text — not the integers.

**3. Uniform sampling never shows you the rare failure.** A 10% sample of a
0.5%-frequency refusal means you see it roughly once in two hundred requests.
:class:`Sampler` therefore always keeps the interesting spans — errors, silent
failures, cache misses — regardless of rate. This is "keep what's weird", and it
is the difference between a sample you can debug from and one you can't.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from . import semconv
from .schema import Span
from .types import SpanKind, SpanStatus

_BUCKETS = 10_000


def _bucket(trace_id: str) -> int:
    """Map a trace id into [0, 10000) deterministically.

    Hashing rather than ``random()`` is what makes the decision *trace-consistent*:
    every span in a trace derives the same bucket, so no sampling state has to be
    threaded through the context, across processes, or over the wire.
    """
    digest = hashlib.blake2b(trace_id.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _BUCKETS


@dataclass(frozen=True)
class SamplingDecision:
    keep_span: bool
    keep_payload: bool
    reason: str


@runtime_checkable
class Sampler(Protocol):
    def sample(self, span: Span) -> SamplingDecision: ...


class AlwaysOn:
    """Keep everything. The default in dev."""

    def sample(self, span: Span) -> SamplingDecision:
        return SamplingDecision(True, True, "always_on")


class ProbabilisticSampler:
    """The production sampler.

    ``ProbabilisticSampler(payload_rate=0.1)`` keeps every span (so cost is
    exact) but stores prompts and completions for 10% of traces — plus 100% of
    anything that went wrong.
    """

    def __init__(
        self,
        payload_rate: float = 0.1,
        span_rate: float = 1.0,
        *,
        always_keep_errors: bool = True,
        always_keep_silent_failures: bool = True,
        always_keep_cache_misses: bool = True,
    ) -> None:
        if not 0.0 <= payload_rate <= 1.0 or not 0.0 <= span_rate <= 1.0:
            raise ValueError("sampling rates must be between 0.0 and 1.0")
        self.payload_rate = payload_rate
        self.span_rate = span_rate
        self.always_keep_errors = always_keep_errors
        self.always_keep_silent_failures = always_keep_silent_failures
        self.always_keep_cache_misses = always_keep_cache_misses

    # -- "keep what's weird" ---------------------------------------------

    def _is_interesting(self, span: Span) -> str | None:
        """Spans worth keeping regardless of the sample rate.

        These are rare by construction, so uniform sampling is precisely the
        wrong tool: a 10% sample of a 0.5% event is an event you effectively
        never see.
        """
        if self.always_keep_errors and span.status is SpanStatus.ERROR:
            return "error"

        if span.llm and span.llm.response and span.llm.response.stop_reason:
            reason = span.llm.response.stop_reason
            if self.always_keep_silent_failures and reason.is_silent_failure:
                # Truncated / refused / context-exceeded: a 200 OK with no usable
                # answer. The single most valuable span to have the payload for.
                return f"silent_failure:{reason.value}"

        if self.always_keep_cache_misses and span.attributes.get(
            semconv.T_CACHE_SUSPECTED_MISS
        ):
            return "cache_miss"

        if span.tool and (span.tool.hallucinated or span.tool.schema_validation_failed):
            return "tool_anomaly"

        return None

    def sample(self, span: Span) -> SamplingDecision:
        interesting = self._is_interesting(span)
        if interesting:
            # NOTE: an errored span is kept even when its trace was not sampled,
            # so you may get it without full parent context. That is a deliberate
            # trade: an orphaned error span beats a missing one, and we cannot
            # know at trace-root time that a descendant will fail.
            return SamplingDecision(True, True, f"keep:{interesting}")

        bucket = _bucket(span.trace_id)
        keep_span = bucket < self.span_rate * _BUCKETS
        keep_payload = keep_span and bucket < self.payload_rate * _BUCKETS

        if not keep_span:
            return SamplingDecision(False, False, "sampled_out")
        return SamplingDecision(
            True, keep_payload, "sampled_in" if keep_payload else "metrics_only"
        )


class NeverSamplePayloads:
    """Metrics and structure only — no prompts, no completions, ever.

    The right choice for a regulated environment where the safest payload is the
    one that was never captured. You keep full cost, latency and error
    observability; you lose the ability to debug *what was said*.
    """

    def sample(self, span: Span) -> SamplingDecision:
        return SamplingDecision(True, False, "payloads_disabled")


def default_sampler(environment: str) -> Sampler:
    """Environment-aware default (design doc §5.3).

    dev keeps everything so you can actually debug. prod samples payloads hard,
    keeps every span (exact cost), and always keeps the failures.
    """
    if environment in ("dev", "local", "test"):
        return AlwaysOn()
    return ProbabilisticSampler(payload_rate=0.1, span_rate=1.0)
