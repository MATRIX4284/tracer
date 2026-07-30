"""6. A custom agent — no framework at all, just the decorators.

    python example_codes/06_custom_agent.py

Most production agents are a hand-rolled while-loop, not a framework. This is the
case the decorators exist for: `@agent`, `@tool`, `@trace` put YOUR loop on the
trace, and the SDK patch fills in the LLM calls underneath.

It also shows the agent-level signals that per-call metrics cannot see:
termination_reason, step count, and task_succeeded.
"""

from __future__ import annotations

import time

from _stub import MODEL, banner, foundry_client, reply

import tracer
from tracer.exporters import ConsoleExporter
from tracer.schema import Span
from tracer.types import SpanKind, TerminationReason

# Capture spans so we can print the agent-level rollup at the end.
collected: list[Span] = []


class Tee:
    def __init__(self, inner):
        self.inner = inner

    def export(self, spans):
        collected.extend(spans)
        self.inner.export(spans)

    def shutdown(self):
        self.inner.shutdown()


tracer.init(exporters=[Tee(ConsoleExporter())], environment="dev")
tracer.instrument_all()
tracer.bind(user_id="u-1", tenant_id="acme", feature="custom-agent")

client = foundry_client(
    reply("I should search.", input_tokens=3_000, output_tokens=200),
    reply("I should search again.", input_tokens=3_000, cache_read=57_000,
          output_tokens=200),
    reply("Final answer.", input_tokens=3_000, cache_read=57_000, output_tokens=150),
)

MAX_STEPS = 5


# --- tools -----------------------------------------------------------------
@tracer.tool()
def search(query: str, top_k: int = 3) -> list[str]:
    time.sleep(0.12)   # a real external API is SLOW — this is the point below
    return [f"doc-{i}" for i in range(top_k)]


@tracer.tool(side_effecting=True)
def send_report(to: str, body: str) -> str:
    return "sent"


@tracer.trace("rerank", kind=SpanKind.RETRIEVER)
def rerank(docs: list[str]) -> list[str]:
    return sorted(docs)


# --- the agent loop --------------------------------------------------------
@tracer.agent("research-agent", version="1.2.0")
def run(question: str) -> str:
    """A plain while-loop agent. No framework."""
    from tracer.context import current

    steps = 0
    docs: list[str] = []

    while steps < MAX_STEPS:
        steps += 1

        client.messages.create(
            model=MODEL,
            max_tokens=512,
            # On Opus 4.8 the reasoning knobs are `thinking: adaptive` + `effort`.
            # `budget_tokens` is REMOVED here — sending it returns a 400.
            # And note OMITTING `thinking` runs with thinking OFF; it does not
            # default to on. Tracer records both, so a span shows what you asked.
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            system="You are a research agent. Email results to lead@acme.com.",
            messages=[{"role": "user", "content": question}],
        )

        if steps < 3:
            docs = rerank(search(question, top_k=3))
            continue

        send_report(to="lead@acme.com", body=f"Found {len(docs)} docs")
        break

    # The agent knows things the tracer cannot infer. Tell it.
    span = _current_agent_span()
    if span is not None and span.agent is not None:
        span.agent.total_steps = steps
        span.agent.max_steps = MAX_STEPS
        span.agent.max_steps_reached = steps >= MAX_STEPS
        span.agent.termination_reason = (
            TerminationReason.MAX_STEPS
            if steps >= MAX_STEPS
            else TerminationReason.GOAL_REACHED
        )
        span.agent.task_succeeded = steps < MAX_STEPS

    return "Q3 revenue up 12%"


def _current_agent_span() -> Span | None:
    """The @agent decorator owns the span; grab it from the open-span registry."""
    # In real code you would keep a handle. This keeps the example short.
    return _AGENT_SPAN[0] if _AGENT_SPAN else None


_AGENT_SPAN: list[Span] = []
_orig_start = tracer.get_tracer().start_span


def _capture(kind, name, **fields):
    span = _orig_start(kind, name, **fields)
    if kind is SpanKind.AGENT:
        _AGENT_SPAN.clear()
        _AGENT_SPAN.append(span)
    return span


tracer.get_tracer().start_span = _capture  # type: ignore[method-assign]


if __name__ == "__main__":
    banner("6. Custom agent — decorators only, no framework")

    answer = run("what changed in the Q3 filings?")

    tracer.get_tracer().flush()

    # --- the rollup that actually matters --------------------------------
    agent_span = next(s for s in collected if s.kind is SpanKind.AGENT)
    llm_spans = [s for s in collected if s.kind is SpanKind.LLM]
    total_cost = sum(s.llm.cost.total for s in llm_spans if s.llm.cost)
    usage = sum(
        (s.llm.usage for s in llm_spans[1:]), start=llm_spans[0].llm.usage
    )

    print(f"\n  answer: {answer!r}\n")
    print("  RUN-LEVEL ROLLUP (this is what a dashboard should show):")
    print(f"    run_id            : {agent_span.run_id}")
    print(f"    steps             : {agent_span.agent.total_steps}/{agent_span.agent.max_steps}")
    print(f"    termination       : {agent_span.agent.termination_reason.value}")
    print(f"    task_succeeded    : {agent_span.agent.task_succeeded}")
    print(f"    llm calls         : {len(llm_spans)}")
    print(f"    prompt tokens     : {usage.total_input_tokens:,} (cache hit {usage.cache_hit_ratio:.0%})")
    print(f"    COST PER TASK     : ${total_cost:.4f}   <- the KPI that matters")

    # --- where did the time actually GO? ---------------------------------
    t = agent_span.timing
    wall = agent_span.agent.wall_clock_ms
    print(f"\n  WHERE THE TIME WENT (read off agent_span.timing):")
    print(f"    time-to-final-answer : {wall:7.0f}ms   <- what the user waits")
    print(f"    in the model         : {t.llm_ms:7.0f}ms  ({t.llm_ms / wall:.0%})  "
          f"across {t.llm_calls} calls")
    print(f"    in TOOLS             : {t.tool_ms:7.0f}ms  ({t.tool_ms / wall:.0%})  "
          f"across {t.tool_calls} calls")
    print(f"    in retrieval         : {t.retrieval_ms:7.0f}ms  ({t.retrieval_ms / wall:.0%})")
    print(f"    orchestration/other  : {t.other_ms:7.0f}ms")
    print(f"    -> dominant cost     : {t.dominant().upper()}")
    print(f"    parallelism ratio    : {agent_span.agent.parallelism_ratio:.2f}  "
          f"(1.0 = fully sequential)")

    # --- the reasoning knobs, as recorded off the request ------------------
    req = llm_spans[0].llm.request
    print(f"\n  REASONING CONTROLS (what was actually asked for):")
    print(f"    thinking     : {req.thinking_mode}   <- None here would mean OFF")
    print(f"    effort       : {req.effort}       <- the depth/cost knob on 4.8")
    print(f"    task_budget  : {req.task_budget_tokens}       <- the loop ceiling (unset here)")
    print(f"    budget_tokens: {req.thinking_budget_tokens}       <- legacy; 400s on Opus 4.8")
    print(f"    thinking blocks seen: {sum(s.llm.thinking_blocks for s in llm_spans)}"
          f"  (thinking_tokens={llm_spans[0].llm.usage.thinking_tokens} — Anthropic does not report it)")
    print(
        """
What to notice
--------------
Cost is reported PER TASK, not per call. "Cost per API call" is a number nobody
can act on; "cost per successfully completed task" is the one that goes on a
slide. That is why @agent opens a run_id and every span below inherits it.

termination_reason and task_succeeded are agent-level truths that no per-call
metric can infer. The tracer cannot know whether your loop hit its step cap or
actually finished — so the agent tells it. A rising MAX_STEPS rate is an agent
that is flailing, and it looks like perfect success to every HTTP-level monitor.

@tool(side_effecting=True) marks the tools that write, send or spend. Those are
the ones worth alerting on when they fail, and worth gating behind approval.

WHERE THE TIME WENT is the other thing per-call metrics cannot tell you. Every
LLM span here is fast and every tool span is fast; the RUN is slow. Only the
subtree rollup says which. "The agent is slow" is usually a tool — and if you
only watch model latency you will spend a week optimising the wrong thing.

The parallelism ratio (summed / wall-clock) says whether your fan-out actually
fanned out. ~1.0 means everything ran sequentially and there is headroom on the
table; 3.0 means you really got 3x concurrency.
"""
    )
