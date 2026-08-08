"""13. LangGraph + OpenAI + Tracer, feeding an EXTERNAL Prometheus / Grafana.

Standalone — drop this into any project that has the Tracer wheel installed:

    pip install "tracer[langgraph,openai,prometheus]"
    export OPENAI_API_KEY=sk-...        # real tokens; omit for an offline demo
    python 13_langgraph_openai_prometheus.py

It exposes Tracer's metrics on :9464. YOUR own Prometheus scrapes that endpoint
and stores the series; YOUR Grafana queries that Prometheus. Nothing about the
metrics lives in this process except the current counter values.

Read the two clearly-marked TRACER blocks below — that is the entire integration.
"""

from __future__ import annotations

import os
import time
from typing import TypedDict

import openai
from langgraph.graph import END, START, StateGraph

# ════════════════════════════════════════════════════════════════════
#  TRACER — BLOCK 1 of 2 : setup (put this once, at startup)
# ════════════════════════════════════════════════════════════════════
import tracer
from tracer.exporters import PrometheusExporter
from tracer.integrations import TracerCallbackHandler

tracer.init(exporters=[PrometheusExporter(port=9464)])  # (1) expose /metrics on :9464
tracer.instrument_all()                                 # (2) auto-trace the OpenAI SDK
handler = TracerCallbackHandler()                       # (3) capture LangGraph structure
tracer.bind(feature="support-agent")                    # (4) optional labels on every span
# ════════════════════════════════════════════════════════════════════

MODEL = os.environ.get("MODEL", "gpt-4o")
OFFLINE = not os.environ.get("OPENAI_API_KEY")

client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "offline"))

# --- OFFLINE demo: stub the transport so it runs with no key/spend. Delete this
#     whole block to force real calls. (Tracer reads real usage either way.) ---
if OFFLINE:
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice
    from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

    def _fake(*a, **k):
        return ChatCompletion(
            id="c", object="chat.completion", created=0, model="gpt-4o-2024-11-20",
            choices=[Choice(index=0, finish_reason="stop",
                message=ChatCompletionMessage(role="assistant", content="Refund approved."))],
            usage=CompletionUsage(prompt_tokens=1_200, completion_tokens=60, total_tokens=1_260,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=800)))
    client.chat.completions._post = _fake


def ask(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL, max_tokens=128,
        messages=[
            {"role": "system", "content": "You are a concise support agent."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content or ""


# ════════════════════════════════════════════════════════════════════
#  TRACER — BLOCK 2 of 2 : decorate tools and the agent entry point
# ════════════════════════════════════════════════════════════════════
@tracer.tool()                       # -> TOOL spans (tool round-trip panels)
def lookup_order(order_id: str) -> dict:
    time.sleep(0.03)                 # a real tool call
    return {"order": order_id, "status": "shipped"}
# (the @tracer.agent decorator is a few lines down, on run_once)
# ════════════════════════════════════════════════════════════════════


# --- an ordinary LangGraph agent: triage -> lookup -> answer ---
class State(TypedDict):
    question: str
    order: dict
    answer: str


def triage(s: State) -> State:
    ask(f"Classify this ticket in one word: {s['question']}")
    return s


def lookup(s: State) -> State:
    return {**s, "order": lookup_order("A-123")}


def answer(s: State) -> State:
    reply = ask(f"Answer the ticket given order status {s['order']['status']}.")
    return {**s, "answer": reply}


graph = StateGraph(State)
graph.add_node("triage", triage)
graph.add_node("lookup", lookup)
graph.add_node("answer", answer)
graph.add_edge(START, "triage")
graph.add_edge("triage", "lookup")
graph.add_edge("lookup", "answer")
graph.add_edge("answer", END)
app = graph.compile()


@tracer.agent("support-agent")       # -> the AGENT span (success rate, time-to-final-answer)
def run_once(question: str) -> str:
    out = app.invoke(
        {"question": question, "order": {}, "answer": ""},
        config={"callbacks": [handler]},   # <-- pass the handler to EVERY invoke()
    )
    return out["answer"]


if __name__ == "__main__":
    mode = "OFFLINE demo (stubbed)" if OFFLINE else f"LIVE against OpenAI {MODEL}"
    print(f"LangGraph support agent — {mode}")
    print("metrics: http://localhost:9464/metrics   (point your Prometheus here)\n")
    n = 0
    try:
        while True:
            n += 1
            print(f"  run {n}: {run_once('where is my refund?')[:60]!r}")
            time.sleep(1.0)   # keep traffic flowing so the dashboard is live
    except KeyboardInterrupt:
        tracer.get_tracer().flush()
        print("\nstopped.")
