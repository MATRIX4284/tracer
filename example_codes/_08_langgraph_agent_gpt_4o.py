"""8. LangGraph agent on GPT-4o via Azure AI Foundry — fully traced.

    python example_codes/_08_langgraph_agent_gpt_4o.py

Same plan/search/act/reflect graph as example 4, but the model is **GPT-4o served
through Azure AI Foundry**. GPT-4o is an OpenAI model, so it flows through Tracer's
OpenAI instrumentor — `openai.AzureOpenAI` subclasses `openai.OpenAI` and reuses
the same Completions resource that `instrument_all()` patches. No separate adapter.

Tracer labels the span `provider="azure"` (accurate attribution) and prices it as
`openai` via `provider_aliases` in pricing.yaml.

## Offline (default)
Runs with no key, no spend — only the HTTP transport is stubbed. The patch, the
span tree, token normalization, cache accounting, redaction and the silent-failure
detector all run exactly as in production.

## Live
    export AZURE_FOUNDRY_RESOURCE=my-resource      # -> my-resource.services.ai.azure.com
    export AZURE_FOUNDRY_API_KEY=...
    export AZURE_FOUNDRY_GPT_MODEL=gpt-4o          # your Foundry deployment name (optional)

## Two honest notes
* **GPT-4o has no reasoning knob.** No `thinking`/`effort` — those fields stay
  `None` (NA). For reasoning metrics you'd use an o-series / GPT-5 deployment.
* **Cost is `None` until you price OpenAI.** The `openai:` block in pricing.yaml
  ships commented-out (deliberately — no guessed rates). Add it and cost appears;
  `azure` prices through the `azure -> openai` alias.
"""

from __future__ import annotations

import itertools
import os
from typing import TypedDict

import openai
from langgraph.graph import END, START, StateGraph
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

import tracer
from tracer.exporters import ConsoleExporter
from tracer.integrations import TracerCallbackHandler
from tracer.schema import Span
from tracer.types import SpanKind

# --- GPT-4o on Azure AI Foundry --------------------------------------------
MODEL = os.environ.get("AZURE_FOUNDRY_GPT_MODEL", "gpt-4o")
_RESOURCE = os.environ.get("AZURE_FOUNDRY_RESOURCE")
_API_KEY = os.environ.get("AZURE_FOUNDRY_API_KEY")
_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
LIVE = bool(_API_KEY and _RESOURCE)


def gpt_reply(
    text: str = "...",
    *,
    prompt_tokens: int = 5_000,
    cached_tokens: int = 0,
    completion_tokens: int = 500,
    finish_reason: str = "stop",
) -> ChatCompletion:
    """Build a realistic GPT-4o response (offline mode only).

    Note OpenAI's `prompt_tokens` INCLUDES the cached tokens; Tracer's OpenAI
    adapter subtracts them so `input_tokens` is the true uncached remainder.
    """
    return ChatCompletion(
        id="chatcmpl_stub", object="chat.completion", created=0, model=MODEL,
        choices=[Choice(index=0, finish_reason=finish_reason,
            message=ChatCompletionMessage(role="assistant", content=text))],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens)),
    )


def foundry_gpt_client(*replies: ChatCompletion) -> openai.AzureOpenAI:
    """GPT-4o through Azure AI Foundry.

    Live if credentials are present; otherwise a real `AzureOpenAI` client with a
    faked transport (the last reply repeats, so a loop of unknown length runs).
    """
    if LIVE:
        return openai.AzureOpenAI(
            api_key=_API_KEY,
            azure_endpoint=f"https://{_RESOURCE}.services.ai.azure.com",
            api_version=_API_VERSION,
        )

    # Offline: a real Azure client (so provider detection still says "azure"),
    # with the network call stubbed.
    client = openai.AzureOpenAI(
        api_key="not-used",
        azure_endpoint="https://example.services.ai.azure.com",
        api_version=_API_VERSION,
    )
    if not replies:
        replies = (gpt_reply(),)
    cycle = itertools.chain(replies, itertools.repeat(replies[-1]))
    client.chat.completions._post = lambda *a, **k: next(cycle)
    return client


# --- collector so we can read the spans back -------------------------------
collected: list[Span] = []


class Collect:
    def __init__(self) -> None:
        self._console = ConsoleExporter()

    def export(self, spans) -> None:
        collected.extend(spans)
        self._console.export(spans)

    def shutdown(self) -> None:
        self._console.shutdown()


# --- setup -----------------------------------------------------------------
tracer.init(exporters=[Collect()], environment="dev")
tracer.instrument_all()                 # patches openai.AzureOpenAI in place
handler = TracerCallbackHandler()       # LangGraph structure via the callback
tracer.bind(user_id="u-9", tenant_id="acme", feature="research-graph-gpt4o")

client = foundry_gpt_client(
    # plan: cold cache
    gpt_reply("Plan: search, then summarize.", prompt_tokens=5_000, completion_tokens=600),
    # act: warm cache — 95k of the 100k prompt is served from cache
    gpt_reply("Found 3 filings.", prompt_tokens=100_000, cached_tokens=95_000,
              completion_tokens=300),
    # reflect: hits the token cap — a SILENT failure (finish_reason="length")
    gpt_reply("The Q3 results show", prompt_tokens=5_000, completion_tokens=64,
              finish_reason="length"),
)

SYSTEM = "You are a financial research agent. Report to analyst@acme.com."


def ask(prompt: str) -> None:
    client.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        # GPT-4o has NO reasoning knob (no thinking/effort) — those fields stay None.
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )


# --- graph state -----------------------------------------------------------
class State(TypedDict):
    question: str
    plan: str
    findings: list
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
    mode = "LIVE via Azure AI Foundry" if LIVE else "offline (stubbed transport)"
    print("\n" + "=" * 78)
    print("8. LangGraph agent — GPT-4o via Azure AI Foundry")
    print(f"model: {MODEL}  |  provider: azure (priced as openai)  |  mode: {mode}")
    print("=" * 78)

    out = app.invoke(
        {"question": "what changed in the Q3 filings?", "plan": "",
         "findings": [], "answer": ""},
        config={"callbacks": [handler]},
    )

    tracer.get_tracer().flush()   # drain the background queue before reading

    # ======================================================================
    # Everything below is READ BACK from the real spans. Nothing hardcoded.
    # ======================================================================
    print(f"\n  graph returned: {out['answer']!r}\n")
    print("-" * 78)
    print("THE SPAN TREE, RECONSTRUCTED FROM WHAT WAS EXPORTED")
    print("-" * 78 + "\n")

    by_id = {s.span_id: s for s in collected}

    def depth_of(span) -> int:
        d, cur = 0, span
        while cur.parent_span_id and cur.parent_span_id in by_id:
            cur = by_id[cur.parent_span_id]
            d += 1
        return d

    for s in sorted(collected, key=lambda s: s.start_time):
        line = f"  {'  ' * depth_of(s)}{s.kind.value:<9} {s.name}"
        if s.llm:
            u, c = s.llm.usage, s.llm.cost
            cost = f"${c.total:.4f}" if c else "$NA"
            line += (
                f"   in={u.total_input_tokens:,} cache={u.cache_hit_ratio:.0%}"
                f" {cost} {s.llm.response.stop_reason.value}"
            )
            if s.llm.response.stop_reason.is_silent_failure:
                line += " ⚠"
        print(line)

    llm = [s for s in collected if s.kind is SpanKind.LLM]
    chains = [s for s in collected if s.kind is SpanKind.CHAIN]
    req0 = llm[0].llm.request

    print(
        f"""
WHO PRODUCED WHAT
   chain spans (graph nodes) : {len(chains)}   <- from the LangGraph CALLBACK
   llm spans                 : {len(llm)}   <- from the SDK PATCH (real usage)
   provider                  : {req0.provider}   <- Azure, priced through the azure->openai alias
   reasoning (effort)        : {req0.effort}   <- None (NA): GPT-4o has no reasoning knob"""
    )

    silent = [
        s for s in llm
        if s.llm.response.stop_reason and s.llm.response.stop_reason.is_silent_failure
    ]
    print("\nSILENT FAILURES FOUND BY QUERYING THE TRACE")
    for s in silent:
        node = by_id.get(s.parent_span_id)
        print(f"   node '{node.name if node else '?'}' -> {s.llm.response.stop_reason.value}")
        print(f"   the user got: {s.llm.response.completion!r}")

    total_in = sum(s.llm.usage.total_input_tokens for s in llm)
    priced = [s for s in llm if s.llm.cost]
    print(
        f"""
   Every node returned. The graph "succeeded" and your APM is green — and the
   summary is cut off mid-sentence. Only stop_reason catches it.

RUN TOTAL
   prompt tokens : {total_in:,}
   COST PER TASK : {'$%.4f' % sum(s.llm.cost.total for s in priced) if priced
                    else '$NA  (add an openai block to pricing.yaml — azure prices as openai)'}
"""
    )
