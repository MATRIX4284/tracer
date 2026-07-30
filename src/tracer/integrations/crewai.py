"""CrewAI adapter.

CrewAI does not use LangChain's callbacks — it has its own event bus. So this is
a listener, not a callback handler:

    from tracer.integrations import install_crewai

    install_crewai()          # once, at startup
    crew.kickoff()            # now traced

## The span tree

CrewAI's model maps cleanly onto ours:

| CrewAI     | Tracer span   | Why |
|------------|---------------|-----|
| Crew       | ``agent`` (a **run**) | The unit that "task success" and "cost per task" actually mean |
| Task       | ``chain``     | One unit of work inside the crew |
| Agent exec | ``agent``     | One agent's turn |
| Tool usage | ``tool``      | |
| LLM call   | *(owned by the SDK patch)* | see below |

## LLM calls: same rule as LangChain

CrewAI emits ``LLMCallStartedEvent`` / ``LLMCallCompletedEvent``, and it would be
easy to build LLM spans from them. **Don't.** CrewAI routes through LiteLLM, which
routes to the provider SDK — which Tracer has already patched. Building a span
here too would double every LLM call and double your cost.

So the listener records structure and lets the SDK patch own the LLM span, which
also gets the cache-token breakdown CrewAI's events never carry.

## The threading caveat, stated honestly

CrewAI runs tasks in threads. ``contextvars`` do not cross a plain thread
boundary, so an LLM span raised by the SDK patch inside a worker thread may not
see the Task span as its parent — you get the LLM span, with correct tokens and
cost, but attached at the trace root rather than nested under its task.

Cost, tokens and errors are all still correct. What degrades is the *shape* of the
tree. We keep an explicit fallback parent so the common (sequential) case nests
properly, and we do not pretend the parallel case is solved.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from ..core import get_tracer
from ..schema import AgentSpanData, Span, ToolSpanData
from ..types import SpanKind, SpanStatus, TerminationReason

log = logging.getLogger(__name__)

_installed = False


class TracerCrewListener:
    """Bridges CrewAI's event bus onto Tracer spans."""

    def __init__(self) -> None:
        # CrewAI events carry no parent id, so we track open spans ourselves.
        #
        # The key is (SpanKind, id(source)) — NOT id(source) alone. The same
        # object can be the `source` of both a Task event and a Tool event, and
        # keying on the object alone lets the tool span overwrite the task span,
        # silently losing it from the trace. Namespacing by kind fixes it.
        self._spans: dict[tuple[SpanKind, int], Span] = {}
        self._crew: Span | None = None
        self._lock = threading.Lock()

    # -- helpers ----------------------------------------------------------

    def _open(
        self, kind: SpanKind, name: str, key: Any, parent: Span | None
    ) -> Span | None:
        tracer = get_tracer()
        if not tracer.enabled:
            return None
        try:
            span = tracer.start_span(kind, name)
            if parent is not None:
                span.trace_id = parent.trace_id
                span.parent_span_id = parent.span_id
                span.depth = parent.depth + 1
                span.run_id = parent.run_id
            with self._lock:
                self._spans[(kind, id(key))] = span
            return span
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer: CrewAI start hook failed: %s", exc)
            return None

    def _get(self, kind: SpanKind, key: Any) -> Span | None:
        with self._lock:
            return self._spans.get((kind, id(key)))

    def _close(
        self, kind: SpanKind, key: Any, status: SpanStatus = SpanStatus.OK
    ) -> Span | None:
        with self._lock:
            span = self._spans.pop((kind, id(key)), None)
        if span is None:
            return None
        try:
            get_tracer().end_span(span, status)
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer: CrewAI end hook failed: %s", exc)
        return span

    # -- registration -----------------------------------------------------

    def setup(self, bus: Any) -> None:
        from crewai.events.types.agent_events import (
            AgentExecutionCompletedEvent,
            AgentExecutionErrorEvent,
            AgentExecutionStartedEvent,
        )
        from crewai.events.types.crew_events import (
            CrewKickoffCompletedEvent,
            CrewKickoffFailedEvent,
            CrewKickoffStartedEvent,
        )
        from crewai.events.types.task_events import (
            TaskCompletedEvent,
            TaskFailedEvent,
            TaskStartedEvent,
        )
        from crewai.events.types.tool_usage_events import (
            ToolUsageErrorEvent,
            ToolUsageFinishedEvent,
            ToolUsageStartedEvent,
        )

        # --- crew: the RUN. Cost-per-task and success rate live here. -----
        @bus.on(CrewKickoffStartedEvent)
        def _crew_start(source: Any, event: Any) -> None:  # noqa: ANN401
            tracer = get_tracer()
            if not tracer.enabled:
                return
            try:
                import uuid

                from .. import context as ctx

                name = getattr(event, "crew_name", None) or "crew"
                run_id = uuid.uuid4().hex
                ctx.bind(run_id=run_id)

                span = tracer.start_span(SpanKind.AGENT, f"crew:{name}", run_id=run_id)
                span.agent = AgentSpanData(agent_name=str(name))
                self._crew = span
                with self._lock:
                    self._spans[(SpanKind.AGENT, id(source))] = span
                # Bridge to contextvars so same-thread LLM spans nest under the crew.
                ctx.set_current(
                    ctx.TraceContext(
                        trace_id=span.trace_id, span_id=span.span_id, run_id=run_id
                    )
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("Tracer: CrewAI kickoff hook failed: %s", exc)

        @bus.on(CrewKickoffCompletedEvent)
        def _crew_done(source: Any, event: Any) -> None:  # noqa: ANN401
            span = self._get(SpanKind.AGENT, source) or self._crew
            if span is not None and span.agent is not None:
                span.agent.termination_reason = TerminationReason.GOAL_REACHED
                span.agent.task_succeeded = True
            self._close(SpanKind.AGENT, source)
            self._crew = None

        @bus.on(CrewKickoffFailedEvent)
        def _crew_failed(source: Any, event: Any) -> None:  # noqa: ANN401
            span = self._get(SpanKind.AGENT, source) or self._crew
            if span is not None and span.agent is not None:
                span.agent.termination_reason = TerminationReason.ERROR
                span.agent.task_succeeded = False
            self._close(SpanKind.AGENT, source, SpanStatus.ERROR)
            self._crew = None

        # --- tasks --------------------------------------------------------
        @bus.on(TaskStartedEvent)
        def _task_start(source: Any, event: Any) -> None:  # noqa: ANN401
            desc = str(getattr(source, "description", "") or "task")[:80]
            span = self._open(SpanKind.CHAIN, f"task:{desc}", source, self._crew)
            if span is not None:
                span.attributes["crewai.task.description"] = str(
                    getattr(source, "description", "")
                )[:2000]

        @bus.on(TaskCompletedEvent)
        def _task_done(source: Any, event: Any) -> None:  # noqa: ANN401
            self._close(SpanKind.CHAIN, source)

        @bus.on(TaskFailedEvent)
        def _task_failed(source: Any, event: Any) -> None:  # noqa: ANN401
            self._close(SpanKind.CHAIN, source, SpanStatus.ERROR)

        # --- agent turns --------------------------------------------------
        @bus.on(AgentExecutionStartedEvent)
        def _agent_start(source: Any, event: Any) -> None:  # noqa: ANN401
            role = str(getattr(getattr(event, "agent", None), "role", "") or "agent")
            span = self._open(SpanKind.AGENT, f"agent:{role}", source, self._crew)
            if span is not None:
                span.agent = AgentSpanData(agent_name=role)

        @bus.on(AgentExecutionCompletedEvent)
        def _agent_done(source: Any, event: Any) -> None:  # noqa: ANN401
            self._close(SpanKind.AGENT, source)

        @bus.on(AgentExecutionErrorEvent)
        def _agent_failed(source: Any, event: Any) -> None:  # noqa: ANN401
            self._close(SpanKind.AGENT, source, SpanStatus.ERROR)

        # --- tools --------------------------------------------------------
        @bus.on(ToolUsageStartedEvent)
        def _tool_start(source: Any, event: Any) -> None:  # noqa: ANN401
            name = str(getattr(event, "tool_name", "") or "tool")
            span = self._open(SpanKind.TOOL, name, source, self._crew)
            if span is not None:
                args = getattr(event, "tool_args", None)
                span.tool = ToolSpanData(
                    tool_name=name,
                    arguments=args if isinstance(args, dict) else {"args": str(args)[:2000]},
                )

        @bus.on(ToolUsageFinishedEvent)
        def _tool_done(source: Any, event: Any) -> None:  # noqa: ANN401
            span = self._get(SpanKind.TOOL, source)
            if span is not None and span.tool is not None:
                span.tool.result = str(getattr(event, "output", ""))[:4000]
            self._close(SpanKind.TOOL, source)

        @bus.on(ToolUsageErrorEvent)
        def _tool_failed(source: Any, event: Any) -> None:  # noqa: ANN401
            self._close(SpanKind.TOOL, source, SpanStatus.ERROR)

        # NOTE: LLMCallStartedEvent / LLMCallCompletedEvent are deliberately NOT
        # handled. CrewAI routes through LiteLLM to the provider SDK, which Tracer
        # has already patched — recording them here would double every LLM call
        # and double the reported cost.


def install(listener: TracerCrewListener | None = None) -> TracerCrewListener:
    """Register the listener on CrewAI's global event bus. Idempotent."""
    global _installed
    try:
        from crewai.events import crewai_event_bus
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "CrewAI integration needs crewai:\n    pip install 'tracer[crewai]'"
        ) from exc

    listener = listener or TracerCrewListener()
    if _installed:
        return listener
    listener.setup(crewai_event_bus)
    _installed = True
    log.debug("Tracer: installed CrewAI event listener.")
    return listener
