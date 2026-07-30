"""T2 — OVERHEAD. The claim: "Tracer adds no latency to your request path."

    python manual_tests/t2_overhead.py

Measures the real cost of instrumentation against an uninstrumented baseline.
A claim like "no added latency" is worthless as an assertion and useful as a
number, so this prints the number.

The bar: instrumentation should cost **microseconds** per call, against LLM calls
that take hundreds of *milli*seconds. Anything approaching a millisecond means the
hot path is doing work it shouldn't — the export must be on the background thread,
not inline.
"""

from __future__ import annotations

import statistics
import sys
import time

sys.path.insert(0, "example_codes")

import anthropic
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.core import Tracer
from tracer.exporters.base import BatchConfig, BatchingExporter

N = 2_000


class NullSink:
    def export(self, spans):
        pass

    def shutdown(self):
        pass


def reply() -> Message:
    return Message(
        id="m", type="message", role="assistant", model="claude-opus-4-8",
        content=[TextBlock(type="text", text="hello")],
        stop_reason="end_turn", stop_sequence=None,
        usage=Usage(input_tokens=4_000, output_tokens=500,
                    cache_read_input_tokens=196_000, cache_creation_input_tokens=0),
    )


def bench(label: str, fn, n: int = N) -> list[float]:
    fn()  # warm up
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1_000_000)  # µs
    print(
        f"  {label:<34} p50={statistics.median(samples):7.1f}µs"
        f"  p95={sorted(samples)[int(n * .95)]:7.1f}µs"
        f"  p99={sorted(samples)[int(n * .99)]:7.1f}µs"
    )
    return samples


print("\n" + "=" * 78)
print(f"T2 — OVERHEAD: cost of instrumentation per call  (n={N:,})")
print("=" * 78)

# --- baseline: the SDK with Tracer completely absent ---------------------
from tracer.instrument import uninstrument_all

uninstrument_all()
tracer.set_tracer(Tracer(exporters=[], enabled=False))

client = anthropic.Anthropic(api_key="x")
client.messages._post = lambda *a, **k: reply()


def call():
    client.messages.create(
        model="claude-opus-4-8", max_tokens=100,
        messages=[{"role": "user", "content": "hi"}],
    )


print("\n[baseline] SDK call, Tracer NOT installed")
base = bench("uninstrumented", call)

# --- disabled tracer: what an opted-out user pays ------------------------
tracer.instrument_all()
print("\n[disabled] Tracer installed but disabled (TRACER_DISABLED=1)")
off = bench("instrumented, disabled", call)

# --- fully on: patch + span + cost + redaction + sampling + export -------
t = Tracer(
    exporters=[BatchingExporter(NullSink(), BatchConfig(flush_interval_s=5))],
    environment="prod",   # prod = sampling + redaction both active
)
tracer.set_tracer(t)
print("\n[full] Tracer ON — span + cost + redaction + sampling + queued export")
full = bench("instrumented, enabled", call)
t.flush()

# --- the verdict ---------------------------------------------------------
b, o, f = statistics.median(base), statistics.median(off), statistics.median(full)
print("\n" + "-" * 78)
print(f"  disabled overhead : {o - b:6.1f}µs   ({(o / b - 1) * 100:+5.1f}%)")
print(f"  enabled  overhead : {f - b:6.1f}µs   ({(f / b - 1) * 100:+5.1f}%)")
print(f"\n  In context: a real LLM call takes ~500,000µs (500ms).")
print(f"  Tracer's share of that: {(f - b) / 500_000 * 100:.4f}%")

ok = True
if (f - b) > 1_000:
    print("\n\033[91m  ✗ FAIL: >1ms per call. The hot path is doing real work.\033[0m")
    ok = False
else:
    print(f"\n\033[92m  ✓ PASS: {f - b:.0f}µs per call — microseconds, as claimed.\033[0m")

if (o - b) > 100:
    print("\033[91m  ✗ FAIL: a DISABLED tracer costs >100µs. Opting out must be free.\033[0m")
    ok = False
else:
    print(f"\033[92m  ✓ PASS: disabled costs {o - b:.0f}µs — opting out is ~free.\033[0m")

print("=" * 78)
sys.exit(0 if ok else 1)
