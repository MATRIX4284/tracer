"""Explicit instrumentation: ``@trace``, ``@tool``, ``@agent``.

Auto-instrumentation covers the provider SDKs, but it can only see LLM calls.
The parts of an agent that make it an *agent* — the plan step, the retriever,
the tool bodies, the loop itself — are your code, and these decorators are how
they get onto the trace.

All three work on sync and async functions, and none of them change what the
wrapped function returns or raises.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
from typing import Any, Callable, TypeVar

from .core import get_tracer, origin_step
from .schema import AgentSpanData, ToolSpanData
from .types import SpanKind, SpanStatus, TerminationReason

F = TypeVar("F", bound=Callable[..., Any])


def _wrap(func: F, kind: SpanKind, name: str | None, setup, teardown) -> F:
    span_name = name or func.__name__

    if asyncio.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            with tracer.span(kind, span_name) as span:
                if setup:
                    setup(span, func, args, kwargs)
                result = await func(*args, **kwargs)
                if teardown:
                    teardown(span, result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = get_tracer()
        with tracer.span(kind, span_name) as span:
            if setup:
                setup(span, func, args, kwargs)
            result = func(*args, **kwargs)
            if teardown:
                teardown(span, result)
            return result

    return sync_wrapper  # type: ignore[return-value]


def trace(name: str | None = None, kind: SpanKind = SpanKind.CHAIN) -> Callable[[F], F]:
    """Trace an arbitrary function as a span.

        @trace("retrieve_docs", kind=SpanKind.RETRIEVER)
        def retrieve(query): ...
    """

    def decorator(func: F) -> F:
        return _wrap(func, kind, name, None, None)

    return decorator


def tool(
    name: str | None = None,
    *,
    side_effecting: bool = False,
    capture_args: bool = True,
) -> Callable[[F], F]:
    """Trace a tool implementation.

    ``side_effecting=True`` marks tools that write, send, or spend — the ones
    worth gating behind approval and worth alerting on when they fail.
    """

    def decorator(func: F) -> F:
        tool_name = name or func.__name__

        def setup(span, fn, args, kwargs):
            arguments: dict[str, Any] = {}
            if capture_args:
                try:
                    bound = inspect.signature(fn).bind_partial(*args, **kwargs)
                    arguments = dict(bound.arguments)
                except (TypeError, ValueError):
                    arguments = {"args": list(args), "kwargs": dict(kwargs)}
            span.tool = ToolSpanData(
                tool_name=tool_name,
                arguments=arguments,
                side_effecting=side_effecting,
            )

        def teardown(span, result):
            if span.tool is not None:
                span.tool.result = result
                try:
                    span.tool.result_bytes = len(str(result).encode())
                except Exception:  # noqa: BLE001
                    pass

        return _wrap(func, SpanKind.TOOL, tool_name, setup, teardown)

    return decorator


def agent(name: str | None = None, *, version: str | None = None) -> Callable[[F], F]:
    """Trace an agent run — the unit that task success and cost-per-task mean.

    The wrapped function's span opens a new ``run_id``, and its outcome sets
    ``termination_reason``: a clean return is ``GOAL_REACHED``, an exception is
    ``ERROR``. If the agent knows better (it hit a step cap, the user aborted),
    it can overwrite ``span.agent.termination_reason`` from inside.
    """

    def decorator(func: F) -> F:
        agent_name = name or func.__name__

        def setup(span, fn, args, kwargs):
            span.agent = AgentSpanData(agent_name=agent_name, agent_version=version)

        def teardown(span, result):
            if span.agent is not None and span.agent.termination_reason is None:
                span.agent.termination_reason = TerminationReason.GOAL_REACHED
                if span.agent.task_succeeded is None:
                    span.agent.task_succeeded = True

        if asyncio.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                tracer = get_tracer()
                with tracer.run(agent_name) as span:
                    setup(span, func, args, kwargs)
                    try:
                        result = await func(*args, **kwargs)
                    except Exception as exc:
                        _mark_failed(span, exc)
                        raise
                    teardown(span, result)
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = get_tracer()
            with tracer.run(agent_name) as span:
                setup(span, func, args, kwargs)
                try:
                    result = func(*args, **kwargs)
                except Exception as exc:
                    _mark_failed(span, exc)
                    raise
                teardown(span, result)
                return result

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def _mark_failed(span, exc: Exception) -> None:
    if span.agent is not None:
        span.agent.termination_reason = TerminationReason.ERROR
        span.agent.task_succeeded = False
        # Name the root-cause step in one hop. `record_error` tagged the
        # exception with the DEEPEST span that failed as it unwound past it, so
        # the agent points at the actual failing tool/model call — not itself,
        # and not an intermediate re-raise. Stays None when the agent body raised
        # directly with no sub-step to blame; that absence is honest.
        origin = origin_step(exc)
        if origin is not None:
            name, kind = origin
            span.agent.failed_step = name
            span.agent.failed_step_kind = kind.value
    span.status = SpanStatus.ERROR
