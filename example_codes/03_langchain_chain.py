"""3. LangChain chain — structure from the callback, LLM spans from the SDK patch.

    python example_codes/03_langchain_chain.py

A RAG-ish support chain: retrieve -> prompt -> LLM -> tool. The customer's PII
flows through all of it and comes out redacted at the exporter.
"""

from __future__ import annotations

from _stub import MODEL, Collector, banner, foundry_client, reply
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool as lc_tool

import tracer
from tracer.exporters import ConsoleExporter
from tracer.integrations import TracerCallbackHandler

# --- setup -----------------------------------------------------------------
collector = Collector(ConsoleExporter())
tracer.init(exporters=[collector], environment="dev")
tracer.instrument_all()               # SDK patch owns the LLM spans
handler = TracerCallbackHandler()     # callback owns the chain structure
tracer.bind(user_id="u-77", tenant_id="acme", feature="support-chain")

client = foundry_client(
    reply("I'll refund that.", input_tokens=6_000, output_tokens=400),
    reply("Refund issued.", input_tokens=6_000, cache_read=94_000, output_tokens=120),
)

TICKET = (
    "Bob Reyes (bob.reyes@acme.com, card 4242 4242 4242 4242) "
    "was charged twice on invoice 9988776655443322."
)


# --- the chain -------------------------------------------------------------
@lc_tool
def lookup_customer(email: str) -> str:
    """Look up a customer by email."""
    return f"customer:{email} tier=gold"


def retrieve(ticket: str) -> dict:
    return {"ticket": ticket, "docs": ["refund-policy.md", "billing-faq.md"]}


def call_model(state: dict) -> dict:
    client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="You are billing support. Escalate to billing-oncall@acme.com.",
        messages=[{"role": "user", "content": state["ticket"]}],
    )
    return state


def act(state: dict) -> str:
    lookup_customer.invoke(
        {"email": "bob.reyes@acme.com"}, config={"callbacks": [handler]}
    )
    client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": "confirm the refund"}],
    )
    return "resolved"


chain = (
    RunnableLambda(retrieve).with_config(run_name="retrieve")
    | RunnableLambda(call_model).with_config(run_name="reason")
    | RunnableLambda(act).with_config(run_name="act")
)


if __name__ == "__main__":
    banner("3. LangChain chain")
    print(f"\n  ticket in: {TICKET}\n")

    result = chain.invoke(TICKET, config={"callbacks": [handler]})

    tracer.get_tracer().flush()   # drain the background export queue

    # --- read the real spans back; nothing below is hardcoded --------------
    from tracer.types import SpanKind

    llm = collector.llm_spans
    chains = collector.by_kind(SpanKind.CHAIN)
    tools = collector.by_kind(SpanKind.TOOL)
    cached = [s for s in llm if s.llm.usage.cache_read_input_tokens]

    print(f"\n  chain result: {result!r}")
    print("\n" + "-" * 78)
    print("READ BACK FROM THE SPANS")
    print("-" * 78)
    print(
        f"""
WHO PRODUCED WHAT
   chain spans : {len(chains)}   <- from the LANGCHAIN CALLBACK (structure)
   tool spans  : {len(tools)}   <- from the LANGCHAIN CALLBACK
   llm spans   : {len(llm)}   <- from the SDK PATCH (real cache tokens + cost)

   Neither duplicates the other. If the callback also built LLM spans you would
   see {len(llm) * 2} and your cost would DOUBLE. capture_llm="auto" prevents that:
   build one from the callback only when the provider's SDK is not already patched.

WHY THE SDK PATCH OWNS THE LLM SPAN
   {len(cached)} of these {len(llm)} calls hit the prompt cache."""
    )
    for s in cached:
        u = s.llm.usage
        uncached = u.total_input_tokens * 5.00 / 1e6 + u.output_tokens * 25.00 / 1e6
        print(
            f"     prompt {u.total_input_tokens:,} tokens, {u.cache_hit_ratio:.0%} cached"
            f"  ->  ${s.llm.cost.total:.4f}  (would be ${uncached:.4f} uncached)"
        )
    print(
        f"""
   LangChain's own token_usage has NO cache-token breakdown, so a cost computed
   from the callback would report the uncached figure. The SDK sees the real
   provider response — which is why it, not the callback, is the source of truth.

RUN TOTAL
   prompt tokens : {collector.total_usage.total_input_tokens:,} \
(cache hit {collector.total_usage.cache_hit_ratio:.0%})
   COST PER TASK : ${collector.total_cost:.4f}
"""
    )
