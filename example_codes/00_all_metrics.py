"""00. EVERY METRIC, end to end, in one script.

    python example_codes/00_all_metrics.py

No API key. The HTTP transport is stubbed; everything else — the patch, the span
tree, the token/cache/cost/latency capture — is the exact production code path.

Three calls, because different metrics come from different shapes of call:
  A. a non-streaming call  -> tokens, cache, cost, stop_reason
  B. a streaming call      -> TTFT, TTLT, ITL, jitter, p50/95/99, TPOT, TPS
  C. an agent with a tool  -> time-to-final-answer, tool-vs-model split

Then we read EVERY metric back off the spans and print it, so you can see exactly
what was captured and where it came from.
"""

from __future__ import annotations

import time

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
    Usage,
)
from anthropic.types.message import Message
from anthropic.types.raw_message_delta_event import Delta

import tracer
from tracer.exporters import ConsoleExporter
from tracer.schema import Span
from tracer.types import SpanKind

# ---------------------------------------------------------------- the collector
collected: list[Span] = []


class Collect:
    """Wraps the console exporter and keeps every span so we can read it back."""

    def __init__(self):
        self._console = ConsoleExporter()

    def export(self, spans):
        collected.extend(spans)
        self._console.export(spans)   # also print the one-line summary

    def shutdown(self):
        self._console.shutdown()


# ---------------------------------------------------------------- SETUP (3 lines)
tracer.init(exporters=[Collect()], environment="dev")
tracer.instrument_all()
tracer.bind(user_id="u-42", tenant_id="acme", feature="demo")

client = anthropic.Anthropic(api_key="not-used")


def line(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ============================================================================
# CALL A — non-streaming: tokens, cache, cost
# ============================================================================
line("A. NON-STREAMING CALL  ->  tokens, cache, cost, stop_reason")

client.messages._post = lambda *a, **k: Message(
    id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[TextBlock(type="text", text="Our refund policy is 30 days.")],
    stop_reason="end_turn", stop_sequence=None,
    usage=Usage(input_tokens=4_000, output_tokens=500,
                cache_read_input_tokens=196_000, cache_creation_input_tokens=0),
)
client.messages.create(
    model="claude-opus-4-8", max_tokens=1024,
    thinking={"type": "adaptive"}, output_config={"effort": "high"},
    messages=[{"role": "user", "content": "what is our refund policy?"}],
)


# ============================================================================
# CALL B — streaming: every latency metric
# ============================================================================
line("B. STREAMING CALL  ->  TTFT, TTLT, ITL, jitter, p50/95/99, TPOT, TPS")

start = Message(id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[], stop_reason=None, stop_sequence=None,
    usage=Usage(input_tokens=2_000, output_tokens=0,
                cache_read_input_tokens=0, cache_creation_input_tokens=0))


def streamed_events():
    yield RawMessageStartEvent(type="message_start", message=start)
    yield RawContentBlockStartEvent(type="content_block_start", index=0,
                                    content_block=TextBlock(type="text", text=""))
    time.sleep(0.15)  # 150ms of prefill before the first token (a real wait)
    yield RawContentBlockDeltaEvent(type="content_block_delta", index=0,
                                    delta=TextDelta(type="text_delta", text="The"))
    # 11 more tokens, mostly fast with one deliberate 120ms hitch
    for gap in [0.02, 0.02, 0.02, 0.12, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]:
        time.sleep(gap)
        yield RawContentBlockDeltaEvent(type="content_block_delta", index=0,
                                        delta=TextDelta(type="text_delta", text=" tok"))
    yield RawContentBlockStopEvent(type="content_block_stop", index=0)
    yield RawMessageDeltaEvent(type="message_delta",
        delta=Delta(stop_reason="end_turn", stop_sequence=None),
        usage=MessageDeltaUsage(output_tokens=12))
    yield RawMessageStopEvent(type="message_stop")


client.messages._post = lambda *a, **k: streamed_events()
with client.messages.stream(
    model="claude-opus-4-8", max_tokens=200,
    messages=[{"role": "user", "content": "explain prompt caching"}],
) as s:
    for _ in s.text_stream:   # the caller streams normally; Tracer just observes
        pass


# ============================================================================
# CALL C — an agent with a tool: agent timing + tool-vs-model split
# ============================================================================
line("C. AGENT WITH A TOOL  ->  time-to-final-answer, tool-vs-model split")

client.messages._post = lambda *a, **k: Message(
    id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[TextBlock(type="text", text="done")],
    stop_reason="end_turn", stop_sequence=None,
    usage=Usage(input_tokens=1_000, output_tokens=100,
                cache_read_input_tokens=0, cache_creation_input_tokens=0))


@tracer.tool()
def search_docs(query: str):
    time.sleep(0.20)   # a real external tool is SLOW — 200ms
    return ["doc-1", "doc-2"]


@tracer.agent("support-agent")
def run(question: str):
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": question}])
    search_docs(question)
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": "summarize"}])
    return "resolved"


run("find the refund policy")

# Tracer exports on a background thread — drain it before reading the spans.
tracer.get_tracer().flush()


# ============================================================================
# READ EVERY METRIC BACK OFF THE SPANS
# ============================================================================
llm = [s for s in collected if s.kind is SpanKind.LLM]
agent = next(s for s in collected if s.kind is SpanKind.AGENT)
a, b = llm[0], llm[1]   # A = non-streamed, B = streamed

line("METRICS CAPTURED  (read back off the spans — nothing hardcoded)")

print("""
TOKENS & CACHE          (READ off the provider's response.usage)""")
print(f"  input_tokens (uncached) : {a.llm.usage.input_tokens:,}")
print(f"  total prompt size       : {a.llm.usage.total_input_tokens:,}   <- the real number")
print(f"  output_tokens           : {a.llm.usage.output_tokens:,}")
print(f"  cache_read_tokens       : {a.llm.usage.cache_read_input_tokens:,}")
print(f"  cache_hit_ratio         : {a.llm.usage.cache_hit_ratio:.0%}")

print("""
COST                    (COMPUTED: tokens x pricing.yaml, cache at 0.1x)""")
print(f"  input                   : ${a.llm.cost.input_cost:.4f}")
print(f"  output                  : ${a.llm.cost.output_cost:.4f}")
print(f"  cache_read              : ${a.llm.cost.cache_read_cost:.4f}")
print(f"  TOTAL                    : ${a.llm.cost.total:.4f}")

print("""
REASONING               (READ off the request)""")
print(f"  effort                  : {a.llm.request.effort}")
print(f"  thinking_mode           : {a.llm.request.thinking_mode}")

print("""
LATENCY  (streamed call)  (TIMED: perf_counter per delta)""")
lb = b.llm
print(f"  TTFT  (time to 1st tok) : {lb.time_to_first_token_ms:7.1f} ms  <- 'is it alive?'")
print(f"  TTLT  (time to last)    : {lb.time_to_last_token_ms:7.1f} ms")
print(f"  ITL   mean gap          : {lb.inter_token_latency_ms:7.1f} ms")
print(f"        p50 / p95 / p99   : {lb.inter_token_latency_p50_ms:.1f} / "
      f"{lb.inter_token_latency_p95_ms:.1f} / {lb.inter_token_latency_p99_ms:.1f} ms")
print(f"  jitter (smoothness)     : {lb.inter_token_jitter_ms:7.1f} ms  <- the 120ms hitch shows here")
print(f"  TPOT  (per output tok)  : {lb.time_per_output_token_ms:7.1f} ms")
print(f"  TPS   (tokens/sec)      : {lb.output_tokens_per_second:7.1f}")

print("""
AGENT  (the run)          (TIMED wall-clock + subtree rollup)""")
ag = agent.agent
tm = agent.timing
print(f"  time-to-final-answer    : {ag.wall_clock_ms:7.0f} ms  <- what the USER waited")
print(f"  time in the MODEL       : {tm.llm_ms:7.0f} ms  ({tm.llm_ms/ag.wall_clock_ms:.0%})  across {tm.llm_calls} calls")
print(f"  time in TOOLS           : {tm.tool_ms:7.0f} ms  ({tm.tool_ms/ag.wall_clock_ms:.0%})  across {tm.tool_calls} calls")
print(f"  dominant cost           : {tm.dominant().upper()}   <- the run was tool-bound, not model-bound")
print(f"  steps / succeeded       : {ag.total_steps} / {ag.task_succeeded}")
print(f"  parallelism_ratio       : {ag.parallelism_ratio:.2f}  (1.0 = fully sequential)")

print(f"""
{'-'*78}
Every number above was READ, TIMED, or COMPUTED by Tracer from {len(collected)} spans —
no change to the app's call sites. That is the whole app, end to end.
""")
