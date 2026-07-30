"""T4 — LATENCY. The claim: "TTFT, TPOT, ITL, jitter and TPS are real numbers."

    python manual_tests/t4_latency.py

Offline, but with REAL timing: the stream sleeps for controlled durations, so every
metric is measured against a gap whose true value we know. That makes each check an
equality, not a vibe.

Why this test exists: `inter_token_latency_ms` was declared on the schema for two
phases and never once populated. A dashboard would have shown `null` forever. So
this asserts each metric is *actually computed* AND *numerically correct*, rather
than merely present.
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, "example_codes")

import anthropic
from anthropic.types import (
    MessageDeltaUsage,
    RawContentBlockDeltaEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
    TextDelta,
    Usage,
)
from anthropic.types.message import Message
from anthropic.types.raw_message_delta_event import Delta

import tracer
from tracer.core import Tracer
from tracer.exporters.base import FanOutExporter
from tracer.instrument.anthropic import instrument, uninstrument

PASS, FAIL = "\033[92m✓ PASS\033[0m", "\033[91m✗ FAIL\033[0m"
results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {PASS if ok else FAIL}  {name}" + (f"  — {detail}" if detail else ""))


class Sink:
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)

    def shutdown(self):
        pass


def streamed_call(prefill_s: float, gaps_s: list[float], output_tokens: int):
    """Drive a real streamed SDK call with controlled, known timings."""
    sink = Sink()
    t = Tracer(exporters=[sink], environment="test")
    t._exporter = FanOutExporter([sink])
    tracer.set_tracer(t)

    start = Message(
        id="m", type="message", role="assistant", model="claude-opus-4-8",
        content=[], stop_reason=None, stop_sequence=None,
        usage=Usage(input_tokens=1_000, output_tokens=0,
                    cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )

    def events():
        yield RawMessageStartEvent(type="message_start", message=start)
        time.sleep(prefill_s)  # simulated queue + prefill, before token 1
        yield RawContentBlockDeltaEvent(
            type="content_block_delta", index=0,
            delta=TextDelta(type="text_delta", text="t0"))
        for gap in gaps_s:
            time.sleep(gap)
            yield RawContentBlockDeltaEvent(
                type="content_block_delta", index=0,
                delta=TextDelta(type="text_delta", text="t"))
        yield RawMessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason="end_turn", stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=output_tokens))
        yield RawMessageStopEvent(type="message_stop")

    instrument()
    try:
        c = anthropic.Anthropic(api_key="x")
        c.messages._post = lambda *a, **k: events()
        list(c.messages.create(model="claude-opus-4-8", max_tokens=100,
                               stream=True,
                               messages=[{"role": "user", "content": "hi"}]))
    finally:
        uninstrument()
    return sink.spans[0].llm


print("\n" + "=" * 78)
print("T4 — LATENCY: are TTFT / TPOT / ITL / jitter / TPS real and correct?")
print("=" * 78)

# --- 1. an even stream: 100ms prefill, then 6 tokens at 20ms ---------------
print("\n[1] Even stream — 100ms prefill, 5 gaps x 20ms, 6 tokens")
l = streamed_call(prefill_s=0.100, gaps_s=[0.020] * 5, output_tokens=6)

print(f"      TTFT={l.time_to_first_token_ms:.1f}  TTLT={l.time_to_last_token_ms:.1f}  "
      f"decode={l.decode_ms:.1f}  ITL={l.inter_token_latency_ms:.1f}  "
      f"TPOT={l.time_per_output_token_ms:.1f}  TPS={l.output_tokens_per_second:.1f}")

# Timing has real jitter from the interpreter, so bounds not equalities.
check("TTFT ≈ the 100ms prefill", 95 <= l.time_to_first_token_ms <= 160,
      f"{l.time_to_first_token_ms:.1f}ms")
check("TTLT ≈ prefill + 5x20ms = 200ms", 190 <= l.time_to_last_token_ms <= 280,
      f"{l.time_to_last_token_ms:.1f}ms")
check("decode == TTLT - TTFT",
      abs(l.decode_ms - (l.time_to_last_token_ms - l.time_to_first_token_ms)) < 0.1)
check("ITL ≈ the 20ms gap", 18 <= l.inter_token_latency_ms <= 32,
      f"{l.inter_token_latency_ms:.1f}ms")
check("TPOT ≈ 20ms (decode / (tokens-1))", 18 <= l.time_per_output_token_ms <= 32,
      f"{l.time_per_output_token_ms:.1f}ms")
check("TPS ≈ 50 tok/s", 30 <= l.output_tokens_per_second <= 70,
      f"{l.output_tokens_per_second:.1f} tok/s")
check("delta count recorded", l.stream_delta_count == 6, f"{l.stream_delta_count}")

# The identity that ties them together.
reconstructed = l.time_to_first_token_ms + 5 * l.time_per_output_token_ms
check("identity: TTLT ≈ TTFT + (tokens-1) x TPOT",
      abs(reconstructed - l.time_to_last_token_ms) < 1.0,
      f"{reconstructed:.1f} vs {l.time_to_last_token_ms:.1f}")

# --- 2. TPOT must EXCLUDE the huge first-token wait ------------------------
print("\n[2] Huge prefill (500ms), fast decode — TPOT must ignore the prefill")
l = streamed_call(prefill_s=0.500, gaps_s=[0.010] * 4, output_tokens=5)
print(f"      TTFT={l.time_to_first_token_ms:.1f}  TPOT={l.time_per_output_token_ms:.1f}")
check("TTFT reflects the 500ms wait", l.time_to_first_token_ms > 450,
      f"{l.time_to_first_token_ms:.1f}ms")
check("TPOT stays ~10ms, unpolluted by TTFT", l.time_per_output_token_ms < 30,
      f"{l.time_per_output_token_ms:.1f}ms")
check("a slow start does NOT look like a slow model",
      l.time_to_first_token_ms / l.time_per_output_token_ms > 20,
      "TTFT/TPOT ratio proves they measure different things")

# --- 3. jitter: same mean, wildly different smoothness ---------------------
print("\n[3] Jitter — a stuttering stream vs an even one at the SAME mean")
smooth = streamed_call(prefill_s=0.01, gaps_s=[0.025] * 4, output_tokens=5)
stutter = streamed_call(prefill_s=0.01, gaps_s=[0.002, 0.002, 0.094, 0.002],
                        output_tokens=5)
print(f"      smooth : ITL={smooth.inter_token_latency_ms:5.1f}  "
      f"jitter={smooth.inter_token_jitter_ms:5.1f}  p95={smooth.inter_token_latency_p95_ms:5.1f}")
print(f"      stutter: ITL={stutter.inter_token_latency_ms:5.1f}  "
      f"jitter={stutter.inter_token_jitter_ms:5.1f}  p95={stutter.inter_token_latency_p95_ms:5.1f}")

check("both streams post a similar mean ITL",
      abs(smooth.inter_token_latency_ms - stutter.inter_token_latency_ms) < 15,
      "the average CANNOT tell them apart")
check("jitter exposes the stutter the mean hides",
      stutter.inter_token_jitter_ms > smooth.inter_token_jitter_ms * 3,
      f"{stutter.inter_token_jitter_ms:.1f}ms vs {smooth.inter_token_jitter_ms:.1f}ms")
check("p95 catches the hitch",
      stutter.inter_token_latency_p95_ms > smooth.inter_token_latency_p95_ms * 2,
      f"{stutter.inter_token_latency_p95_ms:.1f}ms vs {smooth.inter_token_latency_p95_ms:.1f}ms")

# --- 3b. percentiles: p50 / p95 / p99 within one response -----------------
print("\n[3b] Percentiles — 20 fast tokens, then one 200ms stall")
l = streamed_call(prefill_s=0.01,
                  gaps_s=[0.004] * 18 + [0.200] + [0.004],
                  output_tokens=21)
print(f"      p50={l.inter_token_latency_p50_ms:.1f}  "
      f"mean={l.inter_token_latency_ms:.1f}  "
      f"p95={l.inter_token_latency_p95_ms:.1f}  "
      f"p99={l.inter_token_latency_p99_ms:.1f}  deltas={l.stream_delta_count}")

check("p50 <= p95 <= p99 (ordering holds)",
      l.inter_token_latency_p50_ms <= l.inter_token_latency_p95_ms
      <= l.inter_token_latency_p99_ms)
check("p50 reflects the TYPICAL token (~4ms), not the stall",
      l.inter_token_latency_p50_ms < 20, f"{l.inter_token_latency_p50_ms:.1f}ms")
check("p99 exposes the 200ms stall", l.inter_token_latency_p99_ms > 150,
      f"{l.inter_token_latency_p99_ms:.1f}ms")
check("mean is dragged above p50 by the stall",
      l.inter_token_latency_ms > l.inter_token_latency_p50_ms,
      "mean>>p50 == a few stalls, not a slow model")

# --- 4. non-streamed calls must report NOTHING, not zero ------------------
print("\n[4] Non-streamed call — must report NULL, not a fake 0")
sink = Sink()
t = Tracer(exporters=[sink], environment="test")
t._exporter = FanOutExporter([sink])
tracer.set_tracer(t)
instrument()
try:
    c = anthropic.Anthropic(api_key="x")
    c.messages._post = lambda *a, **k: Message(
        id="m", type="message", role="assistant", model="claude-opus-4-8",
        content=[], stop_reason="end_turn", stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=5,
                    cache_read_input_tokens=0, cache_creation_input_tokens=0))
    c.messages.create(model="claude-opus-4-8", max_tokens=10,
                      messages=[{"role": "user", "content": "hi"}])
finally:
    uninstrument()

nl = sink.spans[0].llm
check("TTFT is None on a non-streamed call", nl.time_to_first_token_ms is None,
      "a 0 here would be a lie — we never saw a token stream")
check("TPOT is None on a non-streamed call", nl.time_per_output_token_ms is None)
check("percentiles are None on a non-streamed call",
      nl.inter_token_latency_p50_ms is None
      and nl.inter_token_latency_p99_ms is None)

from tracer.semconv import to_otel_attributes

attrs = to_otel_attributes(sink.spans[0])
leaked = [k for k in attrs if "latency" in k]
check("no latency attrs exported for a non-streamed span", not leaked,
      f"would have emitted: {leaked}" if leaked else "absent, not zero")

# --- verdict --------------------------------------------------------------
print("\n" + "=" * 78)
if all(results):
    print(f"\033[92mAll {len(results)} latency checks passed.\033[0m")
    print("TTFT/TPOT/ITL/jitter/TPS are computed, correct, and honestly null when unknown.")
    sys.exit(0)
print(f"\033[91m{results.count(False)} FAILURE(S)\033[0m")
sys.exit(1)
