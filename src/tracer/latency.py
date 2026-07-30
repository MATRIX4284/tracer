"""Streaming latency metrics.

Shared by every instrumentor, because the measurement is identical across
providers once you have the delta timestamps.

## The vocabulary, and what each one is actually for

| Metric | Question it answers |
|---|---|
| **TTFT** (time to first token) | *"Is it alive yet?"* — what the user feels as the initial wait |
| **TTLT** (time to last token) | The full wait for a complete answer |
| **ITL / TBT** (inter-token latency) | How **smooth** the stream feels |
| **Jitter** | How **consistent** it feels — high jitter stutters even at a good average |
| **TPOT** (time per output token) | Steady-state decode rate, first token excluded |
| **TPS** (output tokens/sec) | The headline "how fast does it type" number |
| **decode_ms** | TTLT − TTFT: the generation phase alone |

The identity that ties them together, and which you can sanity-check on any span:

    TTLT ≈ TTFT + (output_tokens × TPOT)

## Percentiles: there are two kinds, and conflating them is the classic error

**Within one call**, only ITL has a distribution — a 400-token response has 399
inter-token gaps, so p50/p95/p99 of *those gaps* are real, per-span numbers and we
compute them here. TTFT, TTLT and TPOT are **single values** per call; they have no
within-call distribution and asking for "the p99 TTFT of this request" is a
category error.

**Across calls** — "p99 TTFT is what my slowest 1% of users feel" — is an
aggregation over many spans. That is the **backend's** job, and correctly so: we
emit the exact per-call value, and Grafana/ClickHouse/Datadog computes the
percentile. Pre-aggregating in the client would destroy the ability to slice by
user, tenant, model or route later, which is the whole point of having the raw
spans.

So: `inter_token_latency_p99_ms` exists (within-call), and `ttft_p99` deliberately
does not (cross-call → your backend).

## Two honest measurement notes

**We count deltas, not tokens.** A streaming delta is not guaranteed to be exactly
one token. So ITL and jitter are measured *between deltas* — an accurate model of
**felt smoothness**, which is what they are for, but an approximation of true
per-token gaps. TPOT and TPS are computed from the provider's **authoritative**
`output_tokens` instead, so the throughput numbers are exact even though the
smoothness numbers are estimates. Mixing those two sources deliberately: each
metric uses the best data available for the question it answers.

**Queue time is invisible from the client.** TTFT = queue wait + prefill + first
decode, and from outside the server there is no way to separate them. Anyone
reporting a clean client-side "prefill latency" is guessing. We report TTFT as the
composite it actually is and say so, rather than inventing a breakdown. See
`docs/observability-design.md`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field


@dataclass
class StreamTimer:
    """Records delta arrival times during a streamed response.

    Cheap by construction: one `perf_counter()` per delta and one float appended.
    Nothing is computed until the stream finishes, so the hot path stays clear.
    """

    start: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    last_token_at: float | None = None
    _gaps: list[float] = field(default_factory=list)
    _prev: float | None = None
    delta_count: int = 0

    def mark_token(self) -> None:
        """Call once per streamed content delta."""
        now = time.perf_counter()
        self.delta_count += 1
        if self.first_token_at is None:
            self.first_token_at = now
        else:
            self._gaps.append((now - self._prev) * 1000)  # type: ignore[operator]
        self._prev = now
        self.last_token_at = now

    # -- derived ----------------------------------------------------------

    @property
    def ttft_ms(self) -> float | None:
        """Time to first token. Includes queue wait + prefill — see module docs."""
        if self.first_token_at is None:
            return None
        return (self.first_token_at - self.start) * 1000

    @property
    def ttlt_ms(self) -> float | None:
        """Time to last token: the full end-to-end generation."""
        if self.last_token_at is None:
            return None
        return (self.last_token_at - self.start) * 1000

    @property
    def decode_ms(self) -> float | None:
        """TTLT − TTFT: the generation phase, with the initial wait removed."""
        if self.first_token_at is None or self.last_token_at is None:
            return None
        return (self.last_token_at - self.first_token_at) * 1000

    @property
    def itl_mean_ms(self) -> float | None:
        """Mean gap between deltas — how smooth the stream feels."""
        if not self._gaps:
            return None
        return sum(self._gaps) / len(self._gaps)

    def itl_percentile_ms(self, q: float) -> float | None:
        """Nearest-rank percentile of the inter-token gaps *within this call*.

        **Nearest-rank, not interpolated**, and consistently so for every q. It
        always returns a gap that actually occurred, which for latency is the more
        defensible answer: you can point at the token. It also means p50 is the
        lower of the two middles on an even sample, not their average — that is
        the method, not a bug.

        **Small samples degrade, honestly.** With 4 gaps, p95 == p99 == max: there
        is no tail to speak of. That is arithmetic, not a defect — which is why
        ``stream_delta_count`` ships alongside, so a dashboard can tell a
        500-token distribution from a 4-token one.
        """
        if not self._gaps:
            return None
        ordered = sorted(self._gaps)
        idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered)) - 1)))
        return ordered[idx]

    @property
    def itl_p50_ms(self) -> float | None:
        """The typical gap. Compare against the mean: mean >> p50 means a few
        big stalls are dragging the average, and the typical token is fine."""
        return self.itl_percentile_ms(0.50)

    @property
    def itl_p95_ms(self) -> float | None:
        """The tail gap. A good mean with a bad p95 is a stream that visibly
        hitches — averages hide exactly the thing users complain about."""
        return self.itl_percentile_ms(0.95)

    @property
    def itl_p99_ms(self) -> float | None:
        """The worst gaps. Meaningful only on a long response — see
        :meth:`itl_percentile_ms` on small samples."""
        return self.itl_percentile_ms(0.99)

    @property
    def jitter_ms(self) -> float | None:
        """Standard deviation of the inter-token gaps.

        The metric that separates "fast" from "smooth". Two streams can share a
        TPS while one arrives evenly and the other stutters; only variance tells
        them apart, and only the stuttering one generates complaints.
        """
        if len(self._gaps) < 2:
            return None
        mean = sum(self._gaps) / len(self._gaps)
        var = sum((g - mean) ** 2 for g in self._gaps) / (len(self._gaps) - 1)
        return math.sqrt(var)

    def tpot_ms(self, output_tokens: int) -> float | None:
        """Time per output token, first token excluded.

        Computed from the provider's authoritative `output_tokens` rather than
        our delta count, so it is exact rather than an estimate.
        """
        decode = self.decode_ms
        if decode is None or output_tokens <= 1:
            return None
        return decode / (output_tokens - 1)

    def tps(self, output_tokens: int) -> float | None:
        """Output tokens per second over the decode phase."""
        decode = self.decode_ms
        if not decode or output_tokens <= 0:
            return None
        return output_tokens / (decode / 1000)


def apply(span_data, timer: StreamTimer) -> None:
    """Write every derived metric onto an LLMSpanData. Never raises."""
    try:
        output_tokens = span_data.usage.output_tokens or 0
        span_data.time_to_first_token_ms = timer.ttft_ms
        span_data.time_to_last_token_ms = timer.ttlt_ms
        span_data.decode_ms = timer.decode_ms
        span_data.inter_token_latency_ms = timer.itl_mean_ms
        span_data.inter_token_latency_p50_ms = timer.itl_p50_ms
        span_data.inter_token_latency_p95_ms = timer.itl_p95_ms
        span_data.inter_token_latency_p99_ms = timer.itl_p99_ms
        span_data.inter_token_jitter_ms = timer.jitter_ms
        span_data.time_per_output_token_ms = timer.tpot_ms(output_tokens)
        span_data.output_tokens_per_second = timer.tps(output_tokens)
        span_data.stream_delta_count = timer.delta_count or None
    except Exception:  # noqa: BLE001 - latency maths must never break a call
        pass
