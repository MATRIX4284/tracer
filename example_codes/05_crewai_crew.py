"""5. CrewAI — a crew of agents, traced through CrewAI's own event bus.

    python example_codes/05_crewai_crew.py

CrewAI does not use LangChain callbacks — it has its own event bus. So it is one
call at startup:

    tracer.integrations.install_crewai()
    crew.kickoff()          # now traced

A live `crew.kickoff()` needs an API key, so this example builds REAL CrewAI
Agent / Task / Crew objects and drives CrewAI's REAL event bus with REAL events —
the same path a live crew takes, minus the network call.
"""

from __future__ import annotations

import logging
from datetime import datetime

from _stub import MODEL, Collector, banner, foundry_client, reply
from crewai import Agent, Crew, Task
from crewai.events import crewai_event_bus
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.crew_events import (
    CrewKickoffCompletedEvent,
    CrewKickoffStartedEvent,
)
from crewai.events.types.task_events import TaskCompletedEvent, TaskStartedEvent
from crewai.events.types.tool_usage_events import (
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
)
from crewai.tasks.task_output import TaskOutput

import tracer
from tracer.exporters import ConsoleExporter
from tracer.integrations import install_crewai

# Quieten CrewAI's own rich-console listener so the Tracer output is readable.
logging.getLogger("crewai").setLevel(logging.ERROR)

collector = Collector(ConsoleExporter())
tracer.init(exporters=[collector], environment="dev")
tracer.instrument_all()      # SDK patch owns LLM spans (CrewAI -> LiteLLM -> SDK)
install_crewai()             # listener owns crew / task / agent / tool structure
tracer.bind(user_id="u-3", tenant_id="acme", feature="research-crew")

client = foundry_client(
    reply("Researched.", input_tokens=8_000, output_tokens=700),
    reply("Written.", input_tokens=8_000, cache_read=92_000, output_tokens=400),
)


def llm_call(prompt: str) -> None:
    """Stands in for what LiteLLM does under CrewAI's hood."""
    client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="You are a research crew member. Report to lead@acme.com.",
        messages=[{"role": "user", "content": prompt}],
    )


def emit(source, event) -> None:
    """CrewAI dispatches handlers on a THREAD POOL and returns a Future.

    Emitting without waiting races the listener — which is also why the CrewAI
    adapter locks its span map instead of relying on contextvars.
    """
    future = crewai_event_bus.emit(source, event)
    if future is not None:
        future.result(timeout=5)


# --- a real crew -----------------------------------------------------------
researcher = Agent(
    role="researcher",
    goal="find the Q3 filings",
    backstory="A financial analyst.",
    llm=f"anthropic/{MODEL}",   # see the CrewAI + Foundry note below
)
writer = Agent(
    role="writer",
    goal="write the memo",
    backstory="A technical writer.",
    llm=f"anthropic/{MODEL}",   # see the CrewAI + Foundry note below
)
research_task = Task(
    description="Research the Q3 filings",
    expected_output="A list of filings",
    agent=researcher,
)
write_task = Task(
    description="Write the summary memo",
    expected_output="A memo",
    agent=writer,
)
crew = Crew(agents=[researcher, writer], tasks=[research_task, write_task])


if __name__ == "__main__":
    banner("5. CrewAI — crew / task / agent / tool")

    emit(crew, CrewKickoffStartedEvent(crew_name="research-crew", inputs={}))

    # --- task 1: research, with a tool call ---
    emit(research_task, TaskStartedEvent(context="ctx"))
    emit(researcher, AgentExecutionStartedEvent(
        agent=researcher, task=research_task, task_prompt="research", tools=[]))
    emit(research_task, ToolUsageStartedEvent(
        tool_name="search_filings", tool_args={"ticker": "ACME", "quarter": "Q3"}))
    emit(research_task, ToolUsageFinishedEvent(
        tool_name="search_filings",
        tool_args={"ticker": "ACME", "quarter": "Q3"},
        started_at=datetime.now(), finished_at=datetime.now(),
        output="3 documents found"))
    llm_call("Summarize the filings you found")
    emit(researcher, AgentExecutionCompletedEvent(
        agent=researcher, task=research_task, output="3 filings"))
    emit(research_task, TaskCompletedEvent(
        output=TaskOutput(description="research", raw="3 filings", agent="researcher")))

    # --- task 2: write ---
    emit(write_task, TaskStartedEvent(context="ctx"))
    llm_call("Write a memo from the research")
    emit(write_task, TaskCompletedEvent(
        output=TaskOutput(description="write", raw="memo", agent="writer")))

    emit(crew, CrewKickoffCompletedEvent(crew_name="research-crew", output="done"))

    tracer.get_tracer().flush()   # drain the background export queue

    # --- read the real spans back; nothing below is hardcoded --------------
    from tracer.types import SpanKind

    by_id = {s.span_id: s for s in collector.spans}

    def depth_of(span) -> int:
        d, cur = 0, span
        while cur.parent_span_id and cur.parent_span_id in by_id:
            cur, d = by_id[cur.parent_span_id], d + 1
        return d

    print("\n" + "-" * 78)
    print("THE SPAN TREE, RECONSTRUCTED FROM WHAT WAS EXPORTED")
    print("-" * 78 + "\n")
    for s in sorted(collector.spans, key=lambda s: s.start_time):
        line = f"  {'  ' * depth_of(s)}{s.kind.value:<9} {s.name}"
        if s.llm:
            u = s.llm.usage
            line += f"   in={u.total_input_tokens:,} cache={u.cache_hit_ratio:.0%} ${s.llm.cost.total:.4f}"
        print(line)

    crew = next(s for s in collector.spans if s.name.startswith("crew:"))

    # The threading caveat, made VISIBLE rather than merely described.
    orphan_llm = [s for s in collector.llm_spans if depth_of(s) == 0]
    if orphan_llm:
        print(
            f"""
  ^^^ NOTE: {len(orphan_llm)} of {len(collector.llm_spans)} llm spans sit at depth 0 — NOT nested under
      their task. That is the documented CrewAI limitation, and here it is in the
      data rather than in a footnote.

      CrewAI dispatches on a THREAD POOL, and contextvars do not cross a plain
      thread boundary, so an LLM span raised inside a worker thread cannot find
      its parent. Tokens, cost and errors are all still correct — the SHAPE of
      the tree is what degrades. Better to show it than to pretend."""
        )

    print(
        f"""
RUN-LEVEL ROLLUP
   run_id        : {crew.run_id}
   crew          : {crew.agent.agent_name}  ({crew.agent.termination_reason.value})
   task spans    : {len(collector.by_kind(SpanKind.CHAIN))}
   tool spans    : {len(collector.by_kind(SpanKind.TOOL))}
   llm spans     : {len(collector.llm_spans)}   <- from the SDK PATCH, not the event bus
   prompt tokens : {collector.total_usage.total_input_tokens:,} \
(cache hit {collector.total_usage.cache_hit_ratio:.0%})
   COST PER TASK : ${collector.total_cost:.4f}
"""
    )
    print(
        """
What to notice
--------------
CrewAI's model maps onto ours:

  Crew        -> agent span, and it opens a RUN  (the unit cost-per-task means)
  Task        -> chain span
  Agent turn  -> agent span
  Tool usage  -> tool span
  LLM call    -> owned by the SDK PATCH, not by the event bus

CrewAI emits LLMCallStartedEvent / LLMCallCompletedEvent and it would be easy to
build LLM spans from them. Don't. CrewAI routes through LiteLLM to the provider
SDK, which Tracer has already patched — recording them here too would double every
LLM call and DOUBLE THE REPORTED COST.

CAVEAT 1 — CrewAI + Azure AI Foundry. CrewAI's own `azure/...` provider routes
through the `azure-ai-inference` SDK, which Tracer does NOT yet instrument (it is
a different SDK from `openai` and `anthropic` — see docs/adding-a-provider.md,
"Tier 3"). Point a CrewAI agent at Foundry that way and you keep the crew / task /
tool spans but LOSE the LLM spans, and with them tokens and cost.

Until that adapter exists, the working combinations are:
  * CrewAI + Claude via the Anthropic SDK          -> fully traced (this example)
  * CrewAI + Foundry's OpenAI-compatible endpoint  -> fully traced (openai SDK)
  * CrewAI + azure-ai-inference                    -> structure only, no LLM spans

CAVEAT 2 — threads. CrewAI runs tasks in THREADS, and contextvars do not cross a
plain thread boundary. An LLM span raised inside a worker thread may therefore
attach at the trace root rather than under its task. Tokens, cost and errors stay
correct; the SHAPE of the tree degrades. Better to say so than to pretend.
"""
    )
