"""1. Plain LLM calls — the three lines that turn observability on.

    python example_codes/01_llm_basic.py

Shows: token accounting, cache-aware cost, and the silent-failure detector.
No changes to your call sites — `instrument_all()` patches the SDK in place.

Everything printed below the trace is READ BACK OFF THE REAL SPANS. No number in
this script is hardcoded — change a `reply(...)` above and every figure in the
summary changes with it. (An observability demo with hardcoded output would be a
poor advertisement for the idea.)
"""

from __future__ import annotations

from _stub import MODEL, Collector, banner, foundry_client, reply

import tracer
from tracer.exporters import ConsoleExporter

# --- the entire setup ------------------------------------------------------
collector = Collector(ConsoleExporter())      # keeps the spans so we can read them back
tracer.init(exporters=[collector], environment="dev")
tracer.instrument_all()                       # patches anthropic / openai / gemini
tracer.bind(user_id="u-42", tenant_id="acme", feature="support")

# --- your existing code, unchanged ----------------------------------------
client = foundry_client(
    # 1. Cold cache: nothing cached yet.
    reply("Here's the answer.", input_tokens=4_000, output_tokens=800),
    # 2. Warm cache: 196k of a 200k prompt served from cache.
    reply("Cached answer.", input_tokens=4_000, cache_read=196_000, output_tokens=300),
    # 3. Truncated: HTTP 200, but the answer was cut off mid-sentence.
    reply("Once upon a", input_tokens=4_000, output_tokens=64, stop_reason="max_tokens"),
)


def ask(question: str) -> None:
    client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": question}],
    )


banner("1. Three LLM calls, traced automatically")

ask("What is our refund policy?")
ask("What is our refund policy?")      # same prompt -> cache hit
ask("Write me a 5000-word essay")      # gets truncated

# Tracer exports on a BACKGROUND thread — finishing a span queues it and returns,
# which is what keeps Tracer off your request latency. A short script can exit
# before the queue drains, so flush() blocks until it is empty.
# (In a long-running service you never call this; an atexit hook handles it.)
tracer.get_tracer().flush()


# ==========================================================================
# Everything below is computed from the spans we just exported.
# ==========================================================================
cold, warm, truncated = collector.llm_spans

print("\n" + "-" * 78)
print("READ BACK FROM THE SPANS (nothing here is hardcoded)")
print("-" * 78)

hdr = f"{'call':<12}{'input_tokens':>14}{'REAL prompt':>13}{'cache':>8}{'cost':>10}  stop_reason"
print("\n" + hdr)
print("  " + "-" * (len(hdr) - 2))
for name, s in (("1 cold", cold), ("2 warm", warm), ("3 truncated", truncated)):
    u, c = s.llm.usage, s.llm.cost
    flag = " ⚠" if s.llm.response.stop_reason.is_silent_failure else ""
    print(
        f"{name:<12}{u.input_tokens:>14,}{u.total_input_tokens:>13,}"
        f"{u.cache_hit_ratio:>8.0%}{'$' + format(c.total, '.4f'):>10}"
        f"  {s.llm.response.stop_reason.value}{flag}"
    )

# --- 1. the prompt-size trap ---
prompt_ratio = warm.llm.usage.total_input_tokens / cold.llm.usage.total_input_tokens
cost_ratio = warm.llm.cost.total / cold.llm.cost.total
print(
    f"""
1. THE PROMPT-SIZE TRAP
   Call 2 sent {prompt_ratio:.0f}x the prompt of call 1 \
({warm.llm.usage.total_input_tokens:,} vs {cold.llm.usage.total_input_tokens:,} tokens)
   but cost only {cost_ratio:.1f}x more (${warm.llm.cost.total:.4f} vs ${cold.llm.cost.total:.4f}),
   because {warm.llm.usage.cache_hit_ratio:.0%} was cache-read at ~0.1x the base rate.

   Both calls report input_tokens = {warm.llm.usage.input_tokens:,}. That is the
   UNCACHED REMAINDER, not the prompt size. Chart that field as "prompt size" and
   you would claim call 2 sent {warm.llm.usage.input_tokens:,} tokens when it
   actually sent {warm.llm.usage.total_input_tokens:,}."""
)

# --- 2. what the cache saved ---
u = warm.llm.usage
uncached_cost = (
    u.total_input_tokens * 5.00 / 1e6 + u.output_tokens * 25.00 / 1e6
)  # what call 2 would have cost with a cold cache
saved = uncached_cost - warm.llm.cost.total
print(
    f"""
2. WHAT THE CACHE ACTUALLY SAVED (call 2)
   uncached, this call would cost : ${uncached_cost:.4f}
   it actually cost               : ${warm.llm.cost.total:.4f}
   saved                          : ${saved:.4f}  ({saved / uncached_cost:.0%})

   A cost engine that ignored the cache multipliers would report the ${uncached_cost:.4f}."""
)

# --- 3. the silent failure ---
r = truncated.llm.response
print(
    f"""
3. THE SILENT FAILURE
   status       : {truncated.status.value}   <- HTTP 200. Your APM sees success.
   stop_reason  : {r.stop_reason.value}
   is_silent_failure : {r.stop_reason.is_silent_failure}
   what the user got : {r.completion!r}

   The answer was cut off mid-sentence and nothing errored. Only stop_reason
   catches it — and in prod this span keeps its payload even at a 10% sample,
   because silent failures are always kept."""
)

print(
    f"""
RUN TOTAL
   llm calls     : {len(collector.llm_spans)}
   prompt tokens : {collector.total_usage.total_input_tokens:,}"""
    f" (cache hit {collector.total_usage.cache_hit_ratio:.0%})"
    f"""
   total cost    : ${collector.total_cost:.4f}
"""
)
