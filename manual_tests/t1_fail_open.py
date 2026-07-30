"""T1 — FAIL-OPEN. The claim: "a bug in Tracer never breaks your app."

    python manual_tests/t1_fail_open.py

This is the most important manual test in the suite. Everything else is a feature;
this is the promise that lets someone put Tracer in a request path at all. If any
check here fails, **do not ship** — a monitoring tool that takes down the thing it
monitors is worse than no monitoring.

Each scenario simulates a real production failure and asserts the app survives.
"""

from __future__ import annotations

import logging
import sys
import time

sys.path.insert(0, "example_codes")

import tracer
from tracer.core import Tracer
from tracer.exporters.base import BatchConfig, BatchingExporter, FanOutExporter
from tracer.types import SpanKind

logging.disable(logging.CRITICAL)  # the noise is expected; we assert on behaviour

PASS, FAIL = "\033[92m✓ PASS\033[0m", "\033[91m✗ FAIL\033[0m"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {PASS if ok else FAIL}  {name}" + (f"  — {detail}" if detail else ""))


# --------------------------------------------------------------------------
print("\n" + "=" * 78)
print("T1 — FAIL-OPEN: Tracer must never break or slow the app it observes")
print("=" * 78)


# 1. Backend is completely down
print("\n[1] Backend is DOWN (exporter raises on every call)")


class DeadBackend:
    calls = 0

    def export(self, spans):
        DeadBackend.calls += 1
        raise ConnectionRefusedError("backend is down")

    def shutdown(self):
        raise RuntimeError("even shutdown fails")


t = Tracer(exporters=[DeadBackend()], environment="test")
tracer.set_tracer(t)
try:
    with t.span(SpanKind.LLM, "call"):
        pass
    t.flush()
    check("app survives a dead backend", True)
except Exception as exc:
    check("app survives a dead backend", False, f"RAISED: {exc!r}")


# 2. Backend is down AND the app raises — the app's error must survive intact
print("\n[2] App raises WHILE the backend is down")


class Boom(ValueError):
    pass


try:
    with t.span(SpanKind.TOOL, "explode"):
        raise Boom("the application's own error")
    check("app exception propagates", False, "exception was SWALLOWED")
except Boom as exc:
    check("app exception propagates unchanged", str(exc) == "the application's own error")
except Exception as exc:
    check("app exception propagates", False, f"WRONG exception type: {type(exc).__name__}")


# 3. Circuit breaker: a dead backend must not become a retry storm
print("\n[3] Circuit breaker opens under sustained failure")

sink = DeadBackend()
batching = BatchingExporter(
    sink,
    BatchConfig(flush_interval_s=0.01, max_retries=0, circuit_threshold=3,
                circuit_cooldown_s=60),
)
DeadBackend.calls = 0
for _ in range(5):
    batching.export([tracer.Span(kind=SpanKind.CHAIN, name="s").finish()])
    batching.flush(timeout_s=0.3)
    time.sleep(0.03)

opened = batching.stats.circuit_open
before = DeadBackend.calls
batching.export([tracer.Span(kind=SpanKind.CHAIN, name="s").finish()])
batching.flush(timeout_s=0.2)
time.sleep(0.05)
stopped_calling = DeadBackend.calls == before

check("circuit opens after repeated failure", opened,
      f"consecutive_failures={batching.stats.consecutive_failures}")
check("circuit-open stops hammering the backend", stopped_calling,
      f"dropped_circuit_open={batching.stats.dropped_circuit_open}")
batching.shutdown()


# 4. Slow backend must not block the caller
print("\n[4] Backend is SLOW (2s per export) — must not block the request path")


class SlowBackend:
    def export(self, spans):
        time.sleep(2.0)

    def shutdown(self):
        pass


slow = BatchingExporter(SlowBackend(), BatchConfig(flush_interval_s=0.01))
t2 = Tracer(exporters=[slow], environment="test")
tracer.set_tracer(t2)

start = time.perf_counter()
for _ in range(20):
    with t2.span(SpanKind.LLM, "call"):
        pass
elapsed_ms = (time.perf_counter() - start) * 1000
check("20 spans against a 2s backend stay sub-50ms", elapsed_ms < 50,
      f"{elapsed_ms:.1f}ms total")


# 5. Full queue drops rather than blocking
print("\n[5] Queue is FULL — must drop, not block")

tiny = BatchingExporter(SlowBackend(), BatchConfig(max_queue_size=4, flush_interval_s=60))
start = time.perf_counter()
tiny.export([tracer.Span(kind=SpanKind.CHAIN, name="s").finish() for _ in range(500)])
drop_ms = (time.perf_counter() - start) * 1000
check("500 spans into a size-4 queue return instantly", drop_ms < 50, f"{drop_ms:.1f}ms")
check("drops are COUNTED, not silent", tiny.stats.dropped_queue_full > 0,
      f"dropped_queue_full={tiny.stats.dropped_queue_full}")


# 6. A broken processor must degrade enrichment, not lose the span
print("\n[6] A processor raises — span must still reach the exporter")


class Collect:
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)

    def shutdown(self):
        pass


class BrokenProcessor:
    def process(self, span):
        raise RuntimeError("processor bug")


c = Collect()
t3 = Tracer(exporters=[c], environment="test", processors=[BrokenProcessor()])
t3._exporter = FanOutExporter([c])
tracer.set_tracer(t3)
with t3.span(SpanKind.CHAIN, "work"):
    pass
check("span survives a broken processor", len(c.spans) == 1)


# 7. One sink failing must not affect another
print("\n[7] Multi-sink: one DOWN, one healthy")

healthy = Collect()
fan = FanOutExporter([DeadBackend(), healthy])
fan.export([tracer.Span(kind=SpanKind.CHAIN, name="a").finish()])
check("healthy sink still receives spans", len(healthy.spans) == 1)


# 8. Garbage config must not stop the app booting
print("\n[8] Garbage config")

import os
import tempfile

with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
    fh.write("exporters:\n  - type: not_a_real_exporter\n  - type: otlp\n")  # no endpoint
    path = fh.name
try:
    os.environ["TRACER_CONFIG"] = path
    tracer.init()
    check("app boots with an invalid exporter config", True)
except Exception as exc:
    check("app boots with an invalid exporter config", False, f"RAISED: {exc!r}")
finally:
    os.environ.pop("TRACER_CONFIG", None)
    os.unlink(path)


# --------------------------------------------------------------------------
print("\n" + "=" * 78)
failed = [n for n, ok, _ in results if not ok]
if failed:
    print(f"\033[91m{len(failed)} FAILURE(S) — DO NOT SHIP\033[0m")
    for n in failed:
        print(f"    - {n}")
    sys.exit(1)
print(f"\033[92mAll {len(results)} fail-open checks passed.\033[0m")
print("Tracer degraded to dropped spans and log lines. The app never broke.")
print("=" * 78)
