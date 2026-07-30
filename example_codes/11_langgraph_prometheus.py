"""11. A LangGraph agent with live Prometheus metrics, end to end.

A plan/search/act/reflect LangGraph agent, instrumented by Tracer, exposing its
metrics on :9464 for Prometheus to scrape and Grafana to chart. Long-running: it
keeps driving the graph so the dashboard has live data. Offline — the LLM
transport is stubbed, no API key, no spend.

    pip install "tracer[prometheus,langgraph]"
    python example_codes/11_langgraph_prometheus.py     # leave it running

Then bring up the dashboard:
    cd deploy/observability && docker compose up -d
    open http://localhost:3000   (admin / admin)

The ONLY Tracer-specific lines are the 4 in the SETUP block below — everything
else is an ordinary LangGraph agent.
"""

from __future__ import annotations

import random
import time
from typing import TypedDict

import anthropic
from anthropic.types import Message, TextBlock, Usage
from langgraph.graph import END, START, StateGraph

import tracer
from tracer.exporters import PrometheusExporter
from tracer.integrations import TracerCallbackHandler

PORT = 9464

# ====================================================================
# SETUP — the only Tracer-specific code (4 lines)
# ====================================================================
tracer.init(exporters=[PrometheusExporter(port=PORT)], environment="dev")  # 1. expose /metrics
tracer.instrument_all()                                                    # 2. LLM spans (real cost/tokens)
handler = TracerCallbackHandler()                                          # 3. graph structure
tracer.bind(feature="research-graph")                                      # 4. (optional) attribution
# ====================================================================

# --- the model (stubbed transport; delete the _post line to go live) ---
client = anthropic.Anthropic(api_key="not-used")


def _reply(text="ok", *, out=300, cache_read=0, stop="end_turn"):
    return Message(
        id="m", type="message", role="assistant", model="claude-opus-4-8",
        content=[TextBlock(type="text", text=text)], stop_reason=stop, stop_sequence=None,
        usage=Usage(input_tokens=5_000, output_tokens=out,
                    cache_read_input_tokens=cache_read, cache_creation_input_tokens=0))


SYSTEM = "You are a financial research agent."


def ask(prompt: str) -> None:
    client.messages.create(model="claude-opus-4-8", max_tokens=1024,
                           system=SYSTEM, messages=[{"role": "user", "content": prompt}])


# --- an ordinary LangGraph agent ---
class State(TypedDict):
    question: str
    plan: str
    findings: list
    answer: str


@tracer.tool()   # a decorated tool -> TOOL spans (populates the tool panels)
def retrieve_filings(query: str) -> list:
    time.sleep(random.uniform(0.02, 0.10))   # a real retriever varies
    return ["10-Q", "8-K", "earnings call"]


def plan(s: State) -> State:
    ask(f"Plan how to answer: {s['question']}")
    return {**s, "plan": "search filings, then summarize"}


def search(s: State) -> State:
    return {**s, "findings": retrieve_filings(s["question"])}


def act(s: State) -> State:
    ask(f"Analyze findings for: {s['question']}")
    return s


def reflect(s: State) -> State:
    ask("Write the final summary")
    return {**s, "answer": "Q3 revenue up 12%"}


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


# Wrapping the whole graph run in @tracer.agent gives an AGENT span (time-to-
# final-answer, success rate) around the callback's per-node CHAIN spans. Without
# it a pure LangGraph run produces only chain + llm spans — the agent panels stay
# empty. This is the recommended pattern: decorate the entry point as the agent.
@tracer.agent("research-graph")
def run_once(question: str) -> str:
    out = app.invoke(
        {"question": question, "plan": "", "findings": [], "answer": ""},
        config={"callbacks": [handler]},
    )
    return out["answer"]


if __name__ == "__main__":
    print(f"LangGraph agent live; metrics on http://localhost:{PORT}/metrics — Ctrl+C to stop.")
    print("Dashboard:  cd deploy/observability && docker compose up -d\n")
    n = 0
    try:
        while True:
            n += 1
            # Warm cache most of the time; occasional truncation (silent failure).
            if n % 8 == 0:
                client.messages._post = lambda *a, **k: _reply("The Q3", out=6, stop="max_tokens")
            else:
                cache = 0 if n % 3 == 0 else 95_000
                client.messages._post = lambda *a, **k: _reply(cache_read=cache)
            run_once("what changed in Q3?")
            if n % 10 == 0:
                print(f"  {n} graph runs driven...")
            time.sleep(random.uniform(0.3, 0.7))
    except KeyboardInterrupt:
        print("\nstopping.")
        tracer.get_tracer().flush()
