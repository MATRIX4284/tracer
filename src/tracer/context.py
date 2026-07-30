"""Span context propagation.

``contextvars`` rather than thread-locals, because agent frameworks are mostly
async: a thread-local would leak one coroutine's parent span into another's
children the moment anything ran concurrently, and the resulting trace tree
would be quietly wrong rather than obviously broken.

The context carries three separate ideas, and conflating them is a common bug:

* ``trace_id`` — one end-to-end request.
* ``run_id``   — one *task*. Cost and success are only meaningful per run, and a
  run can outlive a single trace (a retried or resumed task).
* ``span_id``  — the current parent for any span opened next.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, replace
from typing import Any

_ctx: contextvars.ContextVar["TraceContext | None"] = contextvars.ContextVar(
    "tracer_context", default=None
)


@dataclass(frozen=True)
class TraceContext:
    """Immutable. Every mutation returns a new context, so a child can never
    corrupt its parent's view — which is exactly the failure mode that makes
    concurrent traces untrustworthy."""

    trace_id: str
    span_id: str | None = None
    run_id: str | None = None
    session_id: str | None = None
    conversation_id: str | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    feature: str | None = None
    prompt_template_id: str | None = None
    prompt_version: str | None = None
    depth: int = 0
    step_index: int | None = None
    baggage: dict[str, Any] | None = None

    def child(self, span_id: str) -> "TraceContext":
        return replace(self, span_id=span_id, depth=self.depth + 1)


def current() -> TraceContext | None:
    return _ctx.get()


def set_current(ctx: TraceContext | None) -> contextvars.Token:
    return _ctx.set(ctx)


def reset(token: contextvars.Token) -> None:
    _ctx.reset(token)


def bind(**fields: Any) -> contextvars.Token:
    """Attach attribution to everything traced from here on.

    This is how a web handler labels an entire downstream agent run without
    threading ``user_id`` through twelve function signatures:

        tracer.bind(user_id=user.id, tenant_id=org.id, feature="chat")
    """
    existing = current()
    if existing is None:
        import uuid

        existing = TraceContext(trace_id=uuid.uuid4().hex)
    known = {k: v for k, v in fields.items() if hasattr(existing, k)}
    extra = {k: v for k, v in fields.items() if k not in known}
    if extra:
        baggage = {**(existing.baggage or {}), **extra}
        known["baggage"] = baggage
    return set_current(replace(existing, **known))
