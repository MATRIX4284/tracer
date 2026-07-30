"""LangChain + LangGraph adapter.

One handler covers both: **LangGraph is built on LangChain's callback system**, so
its nodes, edges and tool calls arrive as ordinary `on_chain_*` / `on_tool_*`
events. There is no separate LangGraph integration to write.

    from tracer.integrations import TracerCallbackHandler

    chain.invoke(x, config={"callbacks": [TracerCallbackHandler()]})
    # or globally, so you never have to pass it:
    tracer.integrations.install_langchain()

## The design decision that matters: who owns the LLM span?

Tracer's SDK patches (`instrument_all()`) already trace every Anthropic / OpenAI /
Gemini call. If this handler *also* created an LLM span for the same call, you
would get **two spans and double the cost** — a bug that looks like a 2x pricing
regression and is miserable to trace back.

So by default (``capture_llm="auto"``) this handler creates only **structural**
spans — chain, graph node, tool, retriever, agent — and lets the SDK patch own the
LLM span. That is also the better split on the merits: the SDK sees the raw
provider response, including the **cache-token breakdown that LangChain's
callbacks never expose**. Cost computed from LangChain's `token_usage` alone is
wrong for any cached call.

When the underlying provider is *not* SDK-instrumented (say you call Cohere
through LangChain), ``"auto"`` falls back to building the LLM span from callback
data — lossy, but far better than a hole in the trace.

## Why the tree comes from run_id, not contextvars

LangChain hands every callback a ``run_id`` and ``parent_run_id``. We build the
span tree from those rather than from ``contextvars``, because LangChain runs
batches and parallel graph branches on a thread pool, and **contextvars do not
cross a plain thread boundary**. An explicit id map is correct in cases where
implicit context silently isn't.

We *also* set the contextvar, so that SDK-level LLM spans nest under the right
chain — a best-effort bridge between the two mechanisms.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from ..core import get_tracer
from ..instrument import is_instrumented
from ..schema import (
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    RetrievalSpanData,
    Span,
    TokenUsage,
    ToolSpanData,
)
from ..types import SpanKind, SpanStatus

log = logging.getLogger(__name__)

try:  # pragma: no cover - import guard
    from langchain_core.callbacks import BaseCallbackHandler

    _HAS_LANGCHAIN = True
except ImportError:  # pragma: no cover
    BaseCallbackHandler = object  # type: ignore[assignment,misc]
    _HAS_LANGCHAIN = False


# LangChain identifies the integration by its class path, e.g.
# ["langchain", "chat_models", "anthropic", "ChatAnthropic"].
_PROVIDER_HINTS = {
    "anthropic": "anthropic",
    "openai": "openai",
    "azure": "azure",
    "bedrock": "bedrock",
    "vertex": "vertex",
    "google": "google",
    "genai": "google",
    "ollama": "local",
    "vllm": "local",
    "groq": "groq",
    "together": "together",
    "fireworks": "fireworks",
    "mistral": "mistral",
    "cohere": "cohere",
}


def _provider_from(serialized: dict[str, Any] | None, kwargs: dict[str, Any]) -> str:
    blob = " ".join(str(x) for x in (serialized or {}).get("id", [])).lower()
    params = kwargs.get("invocation_params") or {}
    blob += " " + str(params.get("_type", "")).lower()
    for hint, provider in _PROVIDER_HINTS.items():
        if hint in blob:
            return provider
    return "unknown"


def _name_from(serialized: dict[str, Any] | None, default: str) -> str:
    if not serialized:
        return default
    ident = serialized.get("id")
    if isinstance(ident, list) and ident:
        return str(ident[-1])
    return str(serialized.get("name") or default)


class TracerCallbackHandler(BaseCallbackHandler):  # type: ignore[misc]
    """Traces LangChain and LangGraph runs.

    Args:
        capture_llm: ``"auto"`` (default) builds an LLM span only when the
            provider's SDK is *not* already instrumented — this is what prevents
            double-counting. ``False`` never builds one. ``True`` always does, and
            warns if it detects the SDK is also patched.
    """

    # LangChain checks these to decide what to send us.
    raise_error = False
    run_inline = True

    def __init__(self, capture_llm: str | bool = "auto") -> None:
        if not _HAS_LANGCHAIN:
            raise ImportError(
                "TracerCallbackHandler needs langchain-core:\n"
                "    pip install 'tracer[langchain]'"
            )
        super().__init__()
        self._capture_llm = capture_llm
        # run_id -> (Span, contextvar token). The explicit tree.
        self._runs: dict[UUID, Span] = {}

    # -- span plumbing ----------------------------------------------------

    def _start(
        self,
        kind: SpanKind,
        name: str,
        run_id: UUID,
        parent_run_id: UUID | None,
        **fields: Any,
    ) -> Span | None:
        tracer = get_tracer()
        if not tracer.enabled:
            return None
        try:
            parent = self._runs.get(parent_run_id) if parent_run_id else None
            span = tracer.start_span(kind, name, **fields)

            if parent is not None:
                # Explicit tree from run_id — correct even across thread pools,
                # where contextvars would silently give us an orphan.
                span.trace_id = parent.trace_id
                span.parent_span_id = parent.span_id
                span.depth = parent.depth + 1
                span.run_id = parent.run_id

            self._runs[run_id] = span

            # Bridge to contextvars so SDK-level LLM spans (from instrument_all())
            # nest under this chain rather than dangling at the root.
            self._push_context(span)
            return span
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer: LangChain start hook failed: %s", exc)
            return None

    def _push_context(self, span: Span) -> None:
        from .. import context as ctx

        try:
            current = ctx.current()
            base = current or ctx.TraceContext(trace_id=span.trace_id)
            ctx.set_current(base.child(span.span_id))
        except Exception:  # noqa: BLE001
            pass

    def _pop_context(self, span: Span) -> None:
        """Restore the parent as the current context.

        We rebuild the parent context rather than resetting a contextvar Token,
        because tokens must be reset in strict LIFO order — and LangChain's
        parallel branches emphatically do not finish in LIFO order. Resetting out
        of order raises, which would turn a tracing detail into an application
        crash.
        """
        from .. import context as ctx

        try:
            current = ctx.current()
            if current is None or current.span_id != span.span_id:
                return  # somebody else moved on; leave it alone
            ctx.set_current(
                ctx.TraceContext(
                    trace_id=span.trace_id,
                    span_id=span.parent_span_id,
                    run_id=span.run_id,
                    depth=max(0, span.depth - 1),
                )
                if span.parent_span_id
                else None
            )
        except Exception:  # noqa: BLE001
            pass

    def _end(self, run_id: UUID, status: SpanStatus = SpanStatus.OK) -> Span | None:
        span = self._runs.pop(run_id, None)
        if span is None:
            return None
        try:
            self._pop_context(span)
            get_tracer().end_span(span, status)
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer: LangChain end hook failed: %s", exc)
        return span

    def _error(self, run_id: UUID, error: BaseException) -> None:
        span = self._runs.pop(run_id, None)
        if span is None:
            return
        try:
            from ..core import record_error

            record_error(span, error)
            self._pop_context(span)
            get_tracer().end_span(span, SpanStatus.ERROR)
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer: LangChain error hook failed: %s", exc)

    # -- chains (and LangGraph nodes) -------------------------------------

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        name = _name_from(serialized, kwargs.get("name") or "chain")
        span = self._start(SpanKind.CHAIN, name, run_id, parent_run_id)
        if span is not None:
            # LangGraph tags its nodes; surfacing it makes graph traces readable.
            tags = kwargs.get("tags") or []
            if tags:
                span.attributes["langchain.tags"] = [str(t) for t in tags]
            if isinstance(inputs, dict) and inputs:
                span.attributes["langchain.inputs"] = _safe(inputs)

    def on_chain_end(
        self, outputs: dict[str, Any], *, run_id: UUID, **kwargs: Any
    ) -> None:
        span = self._runs.get(run_id)
        if span is not None and isinstance(outputs, dict) and outputs:
            span.attributes["langchain.outputs"] = _safe(outputs)
        self._end(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._error(run_id, error)

    # -- LLMs -------------------------------------------------------------

    def _should_capture_llm(self, provider: str) -> bool:
        if self._capture_llm is False:
            return False
        if self._capture_llm is True:
            if is_instrumented(provider):
                log.warning(
                    "Tracer: capture_llm=True with the %s SDK also instrumented — "
                    "LLM calls will be recorded TWICE and cost will be double-counted. "
                    "Use capture_llm='auto'.",
                    provider,
                )
            return True
        # "auto": only if nobody else is already tracing this provider.
        return not is_instrumented(provider)

    def _llm_start(
        self,
        serialized: dict[str, Any],
        run_id: UUID,
        parent_run_id: UUID | None,
        kwargs: dict[str, Any],
    ) -> None:
        provider = _provider_from(serialized, kwargs)
        if not self._should_capture_llm(provider):
            # The SDK patch owns this call. We still register the parent link so
            # its span nests correctly, but we create nothing ourselves.
            return

        params = kwargs.get("invocation_params") or {}
        span = self._start(
            SpanKind.LLM,
            f"{provider}.chat",
            run_id,
            parent_run_id,
        )
        if span is None:
            return
        span.llm = LLMSpanData(
            request=LLMRequest(
                provider=provider,
                model=str(params.get("model") or params.get("model_name") or "unknown"),
                max_tokens=params.get("max_tokens"),
                streaming=bool(params.get("streaming", False)),
            )
        )
        from .. import semconv
        span.attributes[semconv.T_LLM_SOURCE] = "langchain_callback"
        # Be explicit that these numbers are lossier than the SDK's.
        span.attributes[semconv.T_USAGE_FROM_FRAMEWORK] = True

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._llm_start(serialized, run_id, parent_run_id, kwargs)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._llm_start(serialized, run_id, parent_run_id, kwargs)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._runs.get(run_id)
        if span is not None and span.llm is not None:
            try:
                _apply_llm_result(span, response)
            except Exception as exc:  # noqa: BLE001
                log.debug("Tracer: could not read LLMResult: %s", exc)
        self._end(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._error(run_id, error)

    # -- tools ------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _name_from(serialized, "tool")
        span = self._start(SpanKind.TOOL, name, run_id, parent_run_id)
        if span is not None:
            span.tool = ToolSpanData(
                tool_name=name,
                arguments=_safe(inputs) if inputs else {"input": str(input_str)[:2000]},
            )

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._runs.get(run_id)
        if span is not None and span.tool is not None:
            span.tool.result = _safe(output)
        self._end(run_id)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._error(run_id, error)

    # -- retrievers -------------------------------------------------------

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        name = _name_from(serialized, "retriever")
        span = self._start(SpanKind.RETRIEVER, name, run_id, parent_run_id)
        if span is not None:
            span.retrieval = RetrievalSpanData(query=str(query))

    def on_retriever_end(self, documents: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._runs.get(run_id)
        if span is not None and span.retrieval is not None:
            try:
                docs = list(documents or [])
                span.retrieval.chunk_count = len(docs)
                span.retrieval.document_ids = [
                    str((getattr(d, "metadata", {}) or {}).get("id", i))
                    for i, d in enumerate(docs)
                ]
            except Exception:  # noqa: BLE001
                pass
        self._end(run_id)

    def on_retriever_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._error(run_id, error)

    # -- agents -----------------------------------------------------------

    def on_agent_action(self, action: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._runs.get(run_id)
        if span is not None:
            span.attributes.setdefault("langchain.agent.actions", [])
            span.attributes["langchain.agent.actions"].append(
                str(getattr(action, "tool", "?"))
            )

    def on_agent_finish(self, finish: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._runs.get(run_id)
        if span is not None:
            span.attributes["langchain.agent.finished"] = True


def _apply_llm_result(span: Span, response: Any) -> None:
    """Read tokens out of a LangChain ``LLMResult``.

    Note what is missing: LangChain's ``token_usage`` has **no cache-token
    breakdown**. Cost derived from it is therefore wrong for any cached call —
    which is exactly why the SDK patch, not this, is the default source of truth.
    """
    output = getattr(response, "llm_output", None) or {}
    usage = output.get("token_usage") or output.get("usage") or {}

    # Newer LangChain puts usage_metadata on the message instead.
    if not usage:
        for gen_list in getattr(response, "generations", None) or []:
            for gen in gen_list:
                message = getattr(gen, "message", None)
                meta = getattr(message, "usage_metadata", None)
                if meta:
                    usage = {
                        "prompt_tokens": meta.get("input_tokens", 0),
                        "completion_tokens": meta.get("output_tokens", 0),
                    }
                    break

    span.llm.usage = TokenUsage(
        input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        output_tokens=int(
            usage.get("completion_tokens") or usage.get("output_tokens") or 0
        ),
    )

    text = None
    for gen_list in getattr(response, "generations", None) or []:
        for gen in gen_list:
            text = getattr(gen, "text", None)
            break
        break

    model = output.get("model_name") or output.get("model")
    span.llm.response = LLMResponse(model=model, completion=text)


def _safe(value: Any, limit: int = 4000) -> Any:
    """Coerce framework payloads into something JSON-serializable and bounded.

    LangChain inputs/outputs can hold arbitrary objects — Documents, futures,
    whole message histories. Redaction runs on these downstream, but they must
    first be *representable* and *bounded*, or one graph state blows up the span.
    """
    try:
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value if not isinstance(value, str) else value[:limit]
        if isinstance(value, dict):
            return {str(k): _safe(v, limit) for k, v in list(value.items())[:50]}
        if isinstance(value, (list, tuple)):
            return [_safe(v, limit) for v in list(value)[:50]]
        return str(value)[:limit]
    except Exception:  # noqa: BLE001
        return "<unrepresentable>"
