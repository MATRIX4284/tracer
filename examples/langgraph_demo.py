"""A real LangGraph agent, fully traced. No API key needed — the Anthropic
transport is stubbed, but everything else is the real code path.

    python examples/langgraph_demo.py

What to look for in the output: the LLM spans come from the **SDK patch**, not
from the LangGraph callback, so they carry real token counts, the cache
breakdown, and cost. The graph nodes come from the callback. Neither double-
counts the other.
"""

from __future__ import annotations

from typing import TypedDict

import anthropic
from anthropic.types import Message, TextBlock, Usage
from langgraph.graph import END, START, StateGraph

import tracer
from tracer.exporters import ConsoleExporter
from tracer.integrations import TracerCallbackHandler

# ---------------------------------------------------------------- setup
tracer.init(exporters=[ConsoleExporter()], environment="dev")
tracer.instrument_all()  # the SDK patch owns LLM spans
handler = TracerCallbackHandler()  # the callback owns graph structure

client = anthropic.Anthropic(api_key="not-used")


def _reply(cache_read: int, output: int, stop: str = "end_turn") -> Message:
    return Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-opus-4-8",
        content=[TextBlock(type="text", text="...")],
        stop_reason=stop,
        stop_sequence=None,
        usage=Usage(
            input_tokens=4_000,
            output_tokens=output,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=0,
        ),
    )


# Cold cache on the plan step; warm on the answer step, which also truncates.
_replies = iter([_reply(0, 900), _reply(196_000, 64, stop="max_tokens")])
client.messages._post = lambda *a, **k: next(_replies)


def ask(prompt: str) -> None:
    client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )


# ---------------------------------------------------------------- graph
class State(TypedDict):
    question: str
    plan: str
    answer: str


def plan(state: State) -> State:
    ask(f"Plan how to answer: {state['question']}")
    return {**state, "plan": "search then summarize"}


def answer(state: State) -> State:
    ask(f"Answer using plan: {state['plan']}")
    return {**state, "answer": "done"}


graph = StateGraph(State)
graph.add_node("plan", plan)
graph.add_node("answer", answer)
graph.add_edge(START, "plan")
graph.add_edge("plan", "answer")
graph.add_edge("answer", END)
app = graph.compile()


if __name__ == "__main__":
    tracer.bind(user_id="u-42", tenant_id="acme", feature="research")

    app.invoke(
        {"question": "what changed in the Q3 filings?", "plan": "", "answer": ""},
        config={"callbacks": [handler]},
    )

    tracer.get_tracer().flush()
    print(
        "\nllm spans came from the SDK patch (real cache tokens + cost);"
        "\ngraph nodes came from the LangGraph callback. No double-counting."
    )
