"""12. A pure LangGraph agent that emits REAL tokens to Prometheus.

Same shape as example 11, but there is NO stub — every LLM call hits a real model,
and the tokens/cost/cache numbers Tracer emits are the provider's real usage.

    pip install "tracer[prometheus,langgraph,anthropic]"

Set ONE of these before running:

    # (a) Claude, direct Anthropic API
    export ANTHROPIC_API_KEY=sk-ant-...

    # (b) Claude, via Azure AI Foundry
    export AZURE_FOUNDRY_RESOURCE=my-resource
    export AZURE_FOUNDRY_API_KEY=...

Then:
    python example_codes/12_langgraph_real_tokens.py

This makes REAL API calls (RUNS of them — default 3 — real spend). After the runs
it prints the real usage it captured and keeps /metrics live on :9464 so you can
scrape it with Prometheus. Ctrl+C to stop.

The ONLY difference from example 11 is the client: a real one instead of a stubbed
one. The graph, the Tracer wiring and the metrics are identical.
"""

from __future__ import annotations

import os
import sys
import time
from typing import TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph

import tracer
from tracer.exporters import PrometheusExporter
from tracer.integrations import TracerCallbackHandler
from tracer.schema import Span
from tracer.types import SpanKind

PORT = 9464
MODEL = os.environ.get("MODEL", "claude-opus-4-8")
RUNS = int(os.environ.get("RUNS", "3"))


# --------------------------------------------------------------------------
# 1. Build a REAL client (no stub). We support Anthropic-direct or Foundry.
# --------------------------------------------------------------------------
def make_client():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the env
    resource = os.environ.get("AZURE_FOUNDRY_RESOURCE")
    key = os.environ.get("AZURE_FOUNDRY_API_KEY")
    if key and resource:
        return anthropic.AnthropicFoundry(api_key=key, resource=resource)
    print(
        "No credentials found. Set ANTHROPIC_API_KEY (direct) or "
        "AZURE_FOUNDRY_RESOURCE + AZURE_FOUNDRY_API_KEY (Foundry), then re-run.\n"
        "This example makes real API calls — that is the point; it emits real tokens.",
        file=sys.stderr,
    )
    sys.exit(1)


client = make_client()


# --------------------------------------------------------------------------
# 2. Tracer setup — the SAME four lines as example 11.
# --------------------------------------------------------------------------
collected: list[Span] = []


class Collect:  # keep spans so we can print the REAL usage after the run
    def export(self, spans):
        collected.extend(spans)

    def shutdown(self):
        pass


tracer.init(exporters=[PrometheusExporter(port=PORT), Collect()], environment="dev")
tracer.instrument_all()                 # reads real response.usage off every call
handler = TracerCallbackHandler()       # LangGraph node structure
tracer.bind(feature="research-graph")


# --------------------------------------------------------------------------
# 3. The agent — a normal LangGraph graph. `ask()` makes a REAL call.
# --------------------------------------------------------------------------
SYSTEM = "You are a concise financial research assistant. Answer in one sentence."


def ask(prompt: str) -> str:
    resp = client.messages.create(
        model=MODEL, max_tokens=256,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text if resp.content else ""


@tracer.tool()
def retrieve_filings(query: str) -> list:
    # A real tool would hit a vector store / search API. Kept local so the
    # example needs no extra services — the LLM calls are the real part.
    return ["10-Q Q3", "8-K October", "earnings call transcript"]


class State(TypedDict):
    question: str
    plan: str
    findings: list
    answer: str


def plan(s: State) -> State:
    ask(f"In one line, outline how to answer: {s['question']}")
    return {**s, "plan": "search filings, then summarize"}


def search(s: State) -> State:
    return {**s, "findings": retrieve_filings(s["question"])}


def act(s: State) -> State:
    ask(f"Given {s['findings']}, what is the key change for: {s['question']}")
    return s


def reflect(s: State) -> State:
    answer = ask("Write the one-sentence final summary.")
    return {**s, "answer": answer}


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


@tracer.agent("research-graph")
def run_once(question: str) -> str:
    out = app.invoke(
        {"question": question, "plan": "", "findings": [], "answer": ""},
        config={"callbacks": [handler]},
    )
    return out["answer"]


if __name__ == "__main__":
    print(f"Making {RUNS} REAL graph runs against {MODEL}...  (metrics on :{PORT})\n")
    for i in range(RUNS):
        answer = run_once("What changed in the Q3 filings?")
        print(f"  run {i + 1}: {answer[:80]!r}")

    tracer.get_tracer().flush()

    # --- print the REAL usage Tracer captured (nothing hardcoded) ---
    llm = [s for s in collected if s.kind is SpanKind.LLM]
    print(f"\nREAL usage captured across {len(llm)} LLM calls:")
    total_in = total_out = total_cache = 0.0
    total_cost = 0.0
    for s in llm:
        u = s.llm.usage
        total_in += u.total_input_tokens
        total_out += u.output_tokens
        total_cache += u.cache_read_input_tokens
        if s.llm.cost:
            total_cost += s.llm.cost.total
    print(f"  prompt tokens : {int(total_in):,}  (of which {int(total_cache):,} cache-read)")
    print(f"  output tokens : {int(total_out):,}")
    print(f"  cost          : ${total_cost:.4f}   (real, from pricing.yaml)")

    print(f"\n/metrics live on http://localhost:{PORT}/metrics — Ctrl+C to stop.")
    print("Point Prometheus at it:  cd deploy/observability && docker compose up -d")
    try:
        while True:
            time.sleep(1)   # hold the process so Prometheus can keep scraping
    except KeyboardInterrupt:
        print("\nstopping.")
