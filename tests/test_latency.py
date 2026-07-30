"""Streaming latency metrics.

The regression this file guards: `inter_token_latency_ms` was DECLARED on the
schema for two phases and never once populated. A dashboard would have shown
`null` forever, or — worse — someone would have built an alert on a field that is
always empty. A declared-but-dead metric is exactly the "confident wrong number"
this project exists to avoid, so every metric here is asserted to be *actually
computed*, not merely present.
"""

from __future__ import annotations

import time

import pytest

from tracer.latency import StreamTimer, apply
from tracer.schema import LLMRequest, LLMSpanData, TokenUsage
from tracer.types import StopReason


def _timer_with(gaps_ms: list[float], first_wait_ms: float = 50.0) -> StreamTimer:
    """A timer with synthetic timings — deterministic, no sleeping."""
    t = StreamTimer()
    now = t.start
    now += first_wait_ms / 1000
    t.first_token_at = now
    t._prev = now
    t.last_token_at = now
    t.delta_count = 1
    for gap in gaps_ms:
        now += gap / 1000
        t._gaps.append(gap)
        t._prev = now
        t.last_token_at = now
        t.delta_count += 1
    return t


class TestCoreMetrics:
    def test_ttft_is_the_wait_before_the_first_token(self):
        t = _timer_with([10, 10], first_wait_ms=250)
        assert t.ttft_ms == pytest.approx(250, rel=0.01)

    def test_ttlt_is_the_full_end_to_end(self):
        t = _timer_with([10, 10, 10], first_wait_ms=250)
        assert t.ttlt_ms == pytest.approx(280, rel=0.01)

    def test_decode_is_ttlt_minus_ttft(self):
        t = _timer_with([10, 10, 10], first_wait_ms=250)
        assert t.decode_ms == pytest.approx(30, rel=0.01)
        assert t.decode_ms == pytest.approx(t.ttlt_ms - t.ttft_ms, rel=0.01)

    def test_the_identity_holds(self):
        """TTLT ≈ TTFT + (output_tokens × TPOT) — the sanity check you can run
        on any span."""
        t = _timer_with([20, 20, 20, 20], first_wait_ms=100)
        output_tokens = 5  # 5 deltas -> 4 gaps

        reconstructed = t.ttft_ms + (output_tokens - 1) * t.tpot_ms(output_tokens)
        assert reconstructed == pytest.approx(t.ttlt_ms, rel=0.01)


class TestSmoothness:
    def test_itl_mean_is_the_average_gap(self):
        t = _timer_with([10, 20, 30])
        assert t.itl_mean_ms == pytest.approx(20)

    def test_jitter_separates_smooth_from_stuttering(self):
        """The metric that matters and averages hide: two streams with the SAME
        mean ITL, one even and one lurching."""
        smooth = _timer_with([20, 20, 20, 20])
        stutter = _timer_with([2, 2, 74, 2])  # same mean (25), wildly uneven

        assert smooth.itl_mean_ms == pytest.approx(20)
        assert stutter.itl_mean_ms == pytest.approx(20)

        assert smooth.jitter_ms == pytest.approx(0, abs=0.01)
        assert stutter.jitter_ms > 30  # the stutter is visible ONLY here

    def test_p95_catches_the_hitch_the_mean_hides(self):
        """90 fast deltas and 10 slow ones: the mean says "fine", p95 says "your
        slowest 5% of tokens took 100x longer"."""
        t = _timer_with([5] * 90 + [500] * 10)
        assert t.itl_mean_ms < 60      # the average looks acceptable
        assert t.itl_p95_ms == 500     # the tail does not

    def test_p95_uses_nearest_rank(self):
        """Worth pinning: with only 20 samples the single worst gap is p100, not
        p95 — nearest-rank p95 of 20 is the 19th value. A tail metric needs
        enough samples to have a tail, which is why stream_delta_count is kept
        alongside it."""
        t = _timer_with([5] * 19 + [500])
        assert t.itl_p95_ms == 5       # the outlier is p100 here
        assert t.delta_count == 21


class TestPercentiles:
    """p50 / p95 / p99 of the inter-token gaps WITHIN one response.

    Note what is deliberately absent: there is no `ttft_p99`. TTFT is a single
    value per call — it has no within-call distribution, and "p99 TTFT across all
    requests" is an aggregation the BACKEND does over many spans. We emit the
    exact per-call value so it can be sliced by user/tenant/model later.
    """

    def test_p50_is_the_typical_gap(self):
        t = _timer_with([10] * 50 + [1000] * 50)
        # Half the gaps are 10ms; nearest-rank p50 of 100 is the 50th value.
        assert t.itl_p50_ms == 10

    def test_mean_vs_p50_reveals_a_skewed_stream(self):
        """The diagnostic pair. mean >> p50 means a few big stalls are dragging
        the average while the typical token is perfectly fine — you'd tune the
        stalls, not the model."""
        t = _timer_with([5] * 95 + [1000] * 5)
        assert t.itl_p50_ms == 5            # the typical token: fast
        assert t.itl_mean_ms > 45           # the average: nearly 10x worse
        assert t.itl_mean_ms / t.itl_p50_ms > 9

    def test_p99_isolates_the_very_worst(self):
        t = _timer_with([5] * 98 + [200, 900])
        assert t.itl_p95_ms == 5      # 95% of tokens are fine
        assert t.itl_p99_ms == 200    # the 99th
        assert max(t._gaps) == 900    # and the true worst is above even that

    def test_percentiles_are_ordered(self):
        import random

        random.seed(7)
        t = _timer_with([random.uniform(1, 500) for _ in range(500)])
        assert t.itl_p50_ms <= t.itl_p95_ms <= t.itl_p99_ms

    def test_nearest_rank_returns_a_gap_that_actually_happened(self):
        """Not interpolated, on purpose: every percentile is a real observed
        value, so you can point at the token it came from."""
        gaps = [10, 20, 30, 40]
        t = _timer_with(gaps)
        for q in (0.50, 0.95, 0.99):
            assert t.itl_percentile_ms(q) in gaps

    def test_p50_of_an_even_sample_is_the_lower_middle_not_the_average(self):
        """Nearest-rank, not the interpolated median. [10,20] -> 10, not 15.
        Pinned because it WILL surprise someone; it's the method, not a bug."""
        assert _timer_with([10, 20]).itl_p50_ms == 10

    def test_small_samples_degrade_honestly(self):
        """With 4 gaps there is no tail: p95 == p99 == max. That is arithmetic,
        not a defect — and it is why stream_delta_count ships alongside, so a
        dashboard can tell a 500-token distribution from a 4-token one."""
        t = _timer_with([5, 5, 5, 100])
        assert t.itl_p95_ms == t.itl_p99_ms == 100
        assert t.delta_count == 5  # 4 gaps + the first token

    def test_percentiles_are_none_without_gaps(self):
        t = _timer_with([])
        assert t.itl_p50_ms is None
        assert t.itl_p95_ms is None
        assert t.itl_p99_ms is None

    def test_a_single_gap_makes_every_percentile_that_one_value(self):
        t = _timer_with([42])
        assert t.itl_p50_ms == t.itl_p95_ms == t.itl_p99_ms == 42
        assert t.jitter_ms is None  # ...but variance needs 2+, and says so

    def test_jitter_needs_at_least_two_gaps(self):
        assert _timer_with([]).jitter_ms is None
        assert _timer_with([10]).jitter_ms is None


class TestThroughput:
    def test_tpot_excludes_the_first_token(self):
        """TPOT is steady-state decode. Including TTFT would conflate the queue
        wait with the generation rate."""
        t = _timer_with([20, 20, 20, 20], first_wait_ms=5_000)  # huge TTFT
        # 5 tokens, 4 gaps of 20ms -> 80ms decode / 4 = 20ms per token.
        assert t.tpot_ms(5) == pytest.approx(20, rel=0.01)

    def test_tps_is_computed_over_the_decode_phase(self):
        t = _timer_with([10] * 9)  # 10 deltas, 90ms of decode
        assert t.tps(10) == pytest.approx(10 / 0.09, rel=0.01)

    def test_throughput_uses_authoritative_token_counts_not_delta_counts(self):
        """A delta is NOT guaranteed to be one token. So TPOT/TPS take the
        provider's real output_tokens — exact, not estimated."""
        t = _timer_with([10] * 9)  # 10 deltas...
        assert t.tpot_ms(100) != t.tpot_ms(10)  # ...but 100 real tokens differs
        assert t.tpot_ms(100) == pytest.approx(90 / 99, rel=0.01)

    def test_single_token_response_has_no_meaningful_rate(self):
        t = _timer_with([])
        assert t.tpot_ms(1) is None  # no gaps to measure
        assert t.itl_mean_ms is None


class TestApplyToSpan:
    def test_every_declared_field_is_actually_populated(self):
        """The regression. These fields must not be schema decoration."""
        data = LLMSpanData(
            request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
            usage=TokenUsage(input_tokens=100, output_tokens=5),
        )
        apply(data, _timer_with([20, 20, 20, 20], first_wait_ms=100))

        for field in (
            "time_to_first_token_ms",
            "time_to_last_token_ms",
            "decode_ms",
            "inter_token_latency_ms",
            "inter_token_latency_p50_ms",
            "inter_token_latency_p95_ms",
            "inter_token_latency_p99_ms",
            "inter_token_jitter_ms",
            "time_per_output_token_ms",
            "output_tokens_per_second",
            "stream_delta_count",
        ):
            assert getattr(data, field) is not None, f"{field} declared but NOT populated"

    def test_apply_never_raises_on_a_degenerate_stream(self):
        """Latency maths must never break the caller's API call."""
        data = LLMSpanData(
            request=LLMRequest(provider="anthropic", model="claude-opus-4-8"),
            usage=TokenUsage(),
        )
        apply(data, StreamTimer())  # no tokens ever arrived
        assert data.time_to_first_token_ms is None  # honest null, not a fake 0


class TestEndToEndStreaming:
    def test_a_real_streamed_anthropic_call_reports_latency(self, tr, memory):
        """Against the real SDK: metrics come from real delta timings."""
        import anthropic
        from anthropic.types import (
            MessageDeltaUsage,
            RawContentBlockDeltaEvent,
            RawMessageDeltaEvent,
            RawMessageStartEvent,
            RawMessageStopEvent,
            TextBlock,
            TextDelta,
        )
        from anthropic.types.raw_message_delta_event import Delta

        from tracer.instrument.anthropic import instrument, uninstrument

        start_msg = anthropic.types.Message(
            id="m",
            type="message",
            role="assistant",
            model="claude-opus-4-8",
            content=[],
            stop_reason=None,
            stop_sequence=None,
            usage=anthropic.types.Usage(
                input_tokens=100,
                output_tokens=0,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )

        def events():
            yield RawMessageStartEvent(type="message_start", message=start_msg)
            for i in range(5):
                time.sleep(0.01)  # a real, measurable gap
                yield RawContentBlockDeltaEvent(
                    type="content_block_delta",
                    index=0,
                    delta=TextDelta(type="text_delta", text=f"tok{i}"),
                )
            yield RawMessageDeltaEvent(
                type="message_delta",
                delta=Delta(stop_reason="end_turn", stop_sequence=None),
                usage=MessageDeltaUsage(output_tokens=5),
            )
            yield RawMessageStopEvent(type="message_stop")

        instrument()
        try:
            client = anthropic.Anthropic(api_key="x")
            client.messages._post = lambda *a, **k: events()
            list(
                client.messages.create(
                    model="claude-opus-4-8",
                    max_tokens=100,
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
            )
        finally:
            uninstrument()

        llm = memory.only.llm
        assert llm.time_to_first_token_ms > 0
        assert llm.time_to_last_token_ms >= llm.time_to_first_token_ms
        assert llm.inter_token_latency_ms == pytest.approx(10, rel=0.9)  # ~10ms sleeps
        assert llm.time_per_output_token_ms is not None
        assert llm.output_tokens_per_second is not None
        assert llm.stream_delta_count == 5

    def test_the_stream_helper_records_via_text_stream(self, tr, memory):
        """REGRESSION — the `.stream()` + `.text_stream` path recorded NOTHING.

        This is the most common streaming idiom in the SDK:

            with client.messages.stream(...) as s:
                for text in s.text_stream: ...

        `MessageStream.__init__` does `self.text_stream = self.__stream_text__()`,
        binding a generator to the REAL object at construction. So an
        ObjectProxy's `__iter__` was bypassed entirely and every such call
        produced a span with zero tokens, zero cost and no latency — which looks
        exactly like a working integration.

        The fix hooks `_iterator`, the one choke point BOTH `__iter__` and
        `text_stream` pull from. Found by an example, not by a unit test, because
        every test covered `create(stream=True)` instead.
        """
        import anthropic
        from anthropic.types import (
            MessageDeltaUsage,
            RawContentBlockDeltaEvent,
            RawContentBlockStartEvent,
            RawContentBlockStopEvent,
            RawMessageDeltaEvent,
            RawMessageStartEvent,
            RawMessageStopEvent,
            TextBlock,
            TextDelta,
        )
        from anthropic.types.raw_message_delta_event import Delta

        from tracer.instrument.anthropic import instrument, uninstrument

        start_msg = anthropic.types.Message(
            id="m", type="message", role="assistant", model="claude-opus-4-8",
            content=[], stop_reason=None, stop_sequence=None,
            usage=anthropic.types.Usage(
                input_tokens=2_000, output_tokens=0,
                cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )

        def events():
            yield RawMessageStartEvent(type="message_start", message=start_msg)
            yield RawContentBlockStartEvent(
                type="content_block_start", index=0,
                content_block=TextBlock(type="text", text=""))
            for i in range(4):
                time.sleep(0.005)
                yield RawContentBlockDeltaEvent(
                    type="content_block_delta", index=0,
                    delta=TextDelta(type="text_delta", text=f"t{i}"))
            yield RawContentBlockStopEvent(type="content_block_stop", index=0)
            yield RawMessageDeltaEvent(
                type="message_delta",
                delta=Delta(stop_reason="end_turn", stop_sequence=None),
                usage=MessageDeltaUsage(output_tokens=4))
            yield RawMessageStopEvent(type="message_stop")

        instrument()
        try:
            client = anthropic.Anthropic(api_key="x")
            client.messages._post = lambda *a, **k: events()
            collected = []
            # The idiom that was broken: text_stream, NOT iterating the stream.
            with client.messages.stream(
                model="claude-opus-4-8", max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
            ) as s:
                for text in s.text_stream:
                    collected.append(text)
        finally:
            uninstrument()

        assert collected == ["t0", "t1", "t2", "t3"]  # caller unaffected

        llm = memory.only.llm
        assert llm.usage.output_tokens == 4, "usage not captured via .stream()"
        assert llm.usage.total_input_tokens == 2_000
        assert llm.cost is not None and llm.cost.total > 0, "cost missing — the bug"
        assert llm.time_to_first_token_ms is not None, "TTFT missing — the bug"
        assert llm.stream_delta_count == 4
        assert llm.response.stop_reason is StopReason.END_TURN

    def test_the_stream_helper_records_when_iterating_events_directly(self, tr, memory):
        """The other access path — `for event in s:` — must work too, since the
        fix moved the hook to `_iterator`."""
        import anthropic
        from anthropic.types import (
            MessageDeltaUsage,
            RawContentBlockDeltaEvent,
            RawContentBlockStartEvent,
            RawMessageDeltaEvent,
            RawMessageStartEvent,
            RawMessageStopEvent,
            TextBlock,
            TextDelta,
        )
        from anthropic.types.raw_message_delta_event import Delta

        from tracer.instrument.anthropic import instrument, uninstrument

        start_msg = anthropic.types.Message(
            id="m", type="message", role="assistant", model="claude-opus-4-8",
            content=[], stop_reason=None, stop_sequence=None,
            usage=anthropic.types.Usage(
                input_tokens=500, output_tokens=0,
                cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )

        def events():
            yield RawMessageStartEvent(type="message_start", message=start_msg)
            yield RawContentBlockStartEvent(
                type="content_block_start", index=0,
                content_block=TextBlock(type="text", text=""))
            for i in range(3):
                time.sleep(0.005)
                yield RawContentBlockDeltaEvent(
                    type="content_block_delta", index=0,
                    delta=TextDelta(type="text_delta", text="x"))
            yield RawMessageDeltaEvent(
                type="message_delta",
                delta=Delta(stop_reason="end_turn", stop_sequence=None),
                usage=MessageDeltaUsage(output_tokens=3))
            yield RawMessageStopEvent(type="message_stop")

        instrument()
        try:
            client = anthropic.Anthropic(api_key="x")
            client.messages._post = lambda *a, **k: events()
            with client.messages.stream(
                model="claude-opus-4-8", max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
            ) as s:
                seen = list(s)
        finally:
            uninstrument()

        assert len(seen) > 0
        assert memory.only.llm.time_to_first_token_ms is not None
        assert memory.only.llm.stream_delta_count == 3
