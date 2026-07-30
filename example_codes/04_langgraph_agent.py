"""4. LangGraph agent — a real plan/act/reflect loop, fully traced.

    python example_codes/04_langgraph_agent.py

LangGraph needs NO separate adapter: it runs on LangChain's callback system, so
its nodes arrive as ordinary chain events. Same handler as example 3.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from _stub import MODEL, Collector, banner, foundry_client, reply
from langgraph.graph import END, START, StateGraph

import tracer
from tracer.exporters import ConsoleExporter
from tracer.integrations import TracerCallbackHandler

collector = Collector(ConsoleExporter())
tracer.init(exporters=[collector], environment="dev")
tracer.instrument_all()
handler = TracerCallbackHandler()
tracer.bind(user_id="u-9", tenant_id="acme", feature="research-graph")

client = foundry_client(
    # plan: cold cache
    reply("Plan: search, then summarize.", input_tokens=5_000, output_tokens=600),
    # act: warm cache — the system prompt is now cached
    reply("Found 3 filings.", input_tokens=5_000, cache_read=95_000, output_tokens=300),
    # reflect: hits the token cap — a SILENT failure
    reply("The Q3 results show", input_tokens=5_000, output_tokens=64,
          stop_reason="max_tokens"),
)

SYSTEM = "You are a financial research agent. Report to analyst@acme.com."


def ask(prompt: str) -> None:
    client.messages.create(
        model=MODEL,
        max_tokens=1024,
        # Opus 4.8: adaptive thinking + effort. Omit `thinking` and it runs with
        # thinking OFF — which for a planning agent is rarely what you want.
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )


# --- graph state -----------------------------------------------------------
class State(TypedDict):
    question: str
    plan: str
    findings: list[str]
    answer: str


def plan(state: State) -> State:
    ask(f"Plan how to answer: {state['question']}")
    return {**state, "plan": "search filings, then summarize"}


def search(state: State) -> State:
    # A real tool would hit a vector store here.
    return {**state, "findings": ["10-Q Q3", "8-K Oct", "earnings call"]}


def act(state: State) -> State:
    ask(f"Using plan '{state['plan']}', analyze: {state['findings']}")
    return state


def reflect(state: State) -> State:
    ask("Write the final summary")
    return {**state, "answer": "Q3 revenue up 12%"}


graph = StateGraph(State)
graph.add_node("plan", plan)
graph.add_node("search", search)
graph.add_node("act", act)
graph.add_node("reflect", reflect)
graph.add_edge(START, "plan")
graph.add_edge("plan", "search")
graph.add_edge("search", "act")
graph.add_edge("act", "reflect")
graph.add_edge("reflect", END)
app = graph.compile()


if __name__ == "__main__":
    banner("4. LangGraph agent — plan / search / act / reflect")

    out = app.invoke(
        {"question": "what changed in the Q3 filings?", "plan": "",
         "findings": [], "answer": ""},
        config={"callbacks": [handler]},
    )

    # Background export -> drain the queue before reading the spans back.
    tracer.get_tracer().flush()

    # ======================================================================
    # Everything below is READ BACK from the real spans. Nothing hardcoded.
    # ======================================================================
    from tracer.types import SpanKind

    print(f"\n  graph returned: {out['answer']!r}")

    print("\n" + "-" * 78)
    print("THE SPAN TREE, RECONSTRUCTED FROM WHAT WAS EXPORTED")
    print("-" * 78 + "\n")

    by_id = {s.span_id: s for s in collector.spans}

    def depth_of(span) -> int:
        d, cur = 0, span
        while cur.parent_span_id and cur.parent_span_id in by_id:
            cur = by_id[cur.parent_span_id]
            d += 1
        return d

    # Print parents before children (export order is children-first).
    for s in sorted(collector.spans, key=lambda s: s.start_time):
        indent = "  " * depth_of(s)
        line = f"  {indent}{s.kind.value:<9} {s.name}"
        if s.llm:
            u, c = s.llm.usage, s.llm.cost
            line += (
                f"   in={u.total_input_tokens:,} cache={u.cache_hit_ratio:.0%}"
                f" ${c.total:.4f} {s.llm.response.stop_reason.value}"
            )
            if s.llm.response.stop_reason.is_silent_failure:
                line += " ⚠"
        print(line)

    # --- who produced which span ---
    llm = collector.llm_spans
    chains = collector.by_kind(SpanKind.CHAIN)
    from_sdk = [s for s in llm if "tracer.llm.source" not in s.attributes]

    print(
        f"""
WHO PRODUCED WHAT
   chain spans (graph nodes) : {len(chains)}   <- from the LangGraph CALLBACK
   llm spans                 : {len(llm)}   <- from the SDK PATCH ({len(from_sdk)} of {len(llm)})

   If the callback ALSO built LLM spans you would see {len(llm) * 2} of them and your
   cost would double. That is why capture_llm defaults to "auto": build one from
   the callback only when the provider's SDK is not already patched."""
    )

    # --- the silent failure, found by querying the spans ---
    silent = [
        s for s in llm
        if s.llm.response.stop_reason
        and s.llm.response.stop_reason.is_silent_failure
    ]
    print("\nSILENT FAILURES FOUND BY QUERYING THE TRACE")
    for s in silent:
        node = by_id.get(s.parent_span_id)
        print(f"   node '{node.name if node else '?'}' -> {s.llm.response.stop_reason.value}")
        print(f"   the user got: {s.llm.response.completion!r}")
    print(
        f"""
   Every node returned. The graph "succeeded". LangGraph is happy and your APM is
   green — and the summary is cut off mid-sentence. Only stop_reason catches it.

RUN TOTAL
   prompt tokens : {collector.total_usage.total_input_tokens:,} \
(cache hit {collector.total_usage.cache_hit_ratio:.0%})
   COST PER TASK : ${collector.total_cost:.4f}
"""
    )
