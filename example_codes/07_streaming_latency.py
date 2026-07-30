"""7. Streaming latency — TTFT, TPOT, ITL, jitter, TPS.

    python example_codes/07_streaming_latency.py

Every other example makes NON-streamed calls, where latency metrics don't exist —
so this is the only place you see them. Two streams are compared: one smooth, one
that stutters. They post nearly the SAME average, and only jitter tells them apart.

The transport is stubbed but the SLEEPS ARE REAL, so every number below is measured,
not synthesized.
"""

from __future__ import annotations

import time

import anthropic
from _stub import MODEL, Collector, banner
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
    Usage,
)
from anthropic.types.message import Message
from anthropic.types.raw_message_delta_event import Delta

import tracer
from tracer.exporters import ConsoleExporter

collector = Collector(ConsoleExporter())
tracer.init(exporters=[collector], environment="dev")
tracer.instrument_all()
tracer.bind(user_id="u-5", feature="chat-stream")


def stream_with(prefill_s: float, gaps_s: list[float], tokens: int):
    """A streamed Foundry call whose timings we control."""
    start = Message(
        id="m", type="message", role="assistant", model=MODEL, content=[],
        stop_reason=None, stop_sequence=None,
        usage=Usage(input_tokens=2_000, output_tokens=0,
                    cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )

    def events():
        # A VALID event sequence. The .stream() helper accumulates a message
        # snapshot as it goes, so content_block_start must precede any delta —
        # skip it and the SDK's own accumulator raises.
        yield RawMessageStartEvent(type="message_start", message=start)
        yield RawContentBlockStartEvent(type="content_block_start", index=0,
                                        content_block=TextBlock(type="text", text=""))
        time.sleep(prefill_s)  # queue + prefill: the wait before token 1
        yield RawContentBlockDeltaEvent(type="content_block_delta", index=0,
                                        delta=TextDelta(type="text_delta", text="The"))
        for gap in gaps_s:
            time.sleep(gap)  # a REAL gap -> a real ITL measurement
            yield RawContentBlockDeltaEvent(type="content_block_delta", index=0,
                                            delta=TextDelta(type="text_delta", text=" tok"))
        yield RawContentBlockStopEvent(type="content_block_stop", index=0)
        yield RawMessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason="end_turn", stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=tokens))
        yield RawMessageStopEvent(type="message_stop")

    client = anthropic.AnthropicFoundry(api_key="not-used", resource="example")
    client.messages._post = lambda *a, **k: events()

    # The caller streams normally. Tracer observes; it never consumes.
    with client.messages.stream(
        model=MODEL, max_tokens=200,
        messages=[{"role": "user", "content": "explain caching"}],
    ) as s:
        for _ in s.text_stream:
            pass


banner("7. Streaming latency — the numbers users actually feel")

print("\n[A] a SMOOTH stream: 120ms prefill, then 8 tokens evenly at 25ms")
stream_with(prefill_s=0.120, gaps_s=[0.025] * 7, tokens=8)

print("\n[B] a STUTTERING stream: same token count, same average, one 150ms hitch")
stream_with(prefill_s=0.120, gaps_s=[0.004, 0.004, 0.004, 0.150, 0.004, 0.004, 0.005],
            tokens=8)

tracer.get_tracer().flush()

# ==========================================================================
# Read the real spans back — nothing below is hardcoded.
# ==========================================================================
smooth, stutter = collector.llm_spans

print("\n" + "-" * 78)
print("READ BACK FROM THE SPANS")
print("-" * 78)

hdr = (f"{'':10}{'TTFT':>8}{'TTLT':>8}{'ITL p50':>9}{'ITL mean':>10}"
       f"{'ITL p95':>9}{'ITL p99':>9}{'jitter':>8}{'TPS':>8}")
print("\n" + hdr)
print("  " + "-" * (len(hdr) - 2))
for label, s in (("A smooth", smooth), ("B stutter", stutter)):
    l = s.llm
    print(
        f"{label:<10}{l.time_to_first_token_ms:>7.0f}ms{l.time_to_last_token_ms:>7.0f}ms"
        f"{l.inter_token_latency_p50_ms:>8.1f}ms{l.inter_token_latency_ms:>9.1f}ms"
        f"{l.inter_token_latency_p95_ms:>8.1f}ms{l.inter_token_latency_p99_ms:>8.1f}ms"
        f"{l.inter_token_jitter_ms:>7.1f}ms{l.output_tokens_per_second:>6.1f}/s"
    )

a, b = smooth.llm, stutter.llm

print(
    f"""
1. THE AVERAGE CANNOT TELL THEM APART
   A's mean ITL : {a.inter_token_latency_ms:.1f}ms
   B's mean ITL : {b.inter_token_latency_ms:.1f}ms   (a {abs(a.inter_token_latency_ms - b.inter_token_latency_ms):.1f}ms difference)
   A's TPS      : {a.output_tokens_per_second:.1f}/s
   B's TPS      : {b.output_tokens_per_second:.1f}/s

   On every headline number these two streams look the same. One of them
   visibly freezes mid-sentence. Ship a dashboard of averages and you will
   never find out which."""
)

print(
    f"""
2. JITTER AND THE PERCENTILES FIND THE STUTTER
   jitter   A={a.inter_token_jitter_ms:5.1f}ms   B={b.inter_token_jitter_ms:5.1f}ms   ({b.inter_token_jitter_ms / max(a.inter_token_jitter_ms, .01):.0f}x)
   ITL p50  A={a.inter_token_latency_p50_ms:5.1f}ms   B={b.inter_token_latency_p50_ms:5.1f}ms   <- the TYPICAL token
   ITL p95  A={a.inter_token_latency_p95_ms:5.1f}ms   B={b.inter_token_latency_p95_ms:5.1f}ms
   ITL p99  A={a.inter_token_latency_p99_ms:5.1f}ms   B={b.inter_token_latency_p99_ms:5.1f}ms   <- the worst

   B's p50 is FASTER than A's — most of B's tokens fly. It is the tail that
   ruins it. Report only a mean and you would conclude B is the better stream.

   B's worst gap was {b.inter_token_latency_p95_ms:.0f}ms — a visible freeze. This is what a user
   means by "it feels laggy" even when your TPS chart is flat."""
)

print(
    f"""
3. TTFT AND TPOT MEASURE DIFFERENT THINGS
   TTFT {a.time_to_first_token_ms:.0f}ms   <- "is it alive yet?"  (queue + prefill + first decode)
   TPOT {a.time_per_output_token_ms:.1f}ms   <- steady-state decode, first token EXCLUDED

   Fold TTFT into your per-token rate and a slow queue looks like a slow model.
   You would go tune the wrong thing.

   The identity holds: TTFT + (tokens-1) x TPOT = {a.time_to_first_token_ms + 7 * a.time_per_output_token_ms:.0f}ms ≈ TTLT {a.time_to_last_token_ms:.0f}ms

4. WHAT WE DO NOT CLAIM
   TTFT is queue + prefill + first decode, COMBINED. From outside the server
   those cannot be separated — anyone showing you a clean client-side "prefill
   latency" is guessing. We report the composite and say so.

   ITL/jitter are measured between DELTAS (felt smoothness); TPOT/TPS use the
   provider's authoritative output_tokens (exact). {a.stream_delta_count} deltas here.

   And note p95 == p99 above: with only {a.stream_delta_count - 1} gaps there is no tail to
   speak of — nearest-rank collapses them onto the same sample. That is
   arithmetic, not a bug, and it is why stream_delta_count is reported next to
   them. On a real 400-token response you get 399 gaps and the percentiles
   separate properly.
"""
)
