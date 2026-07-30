"""Auto-instrumentation for Google Gemini (``google-genai``).

**This module is the reference template for adding a provider.** Every provider
instrumentor answers the same four questions, and nothing else in Tracer changes:

1.  What did the caller ask for?          -> ``_request_from``
2.  What tokens did it burn?              -> ``_usage_from``   (the hard one)
3.  Why did generation stop?              -> ``_FINISH_REASONS``
4.  Where do I hook the SDK?              -> ``instrument()``

Gemini's specifics, and why each one matters:

* ``prompt_token_count`` is the **total** prompt, cached tokens included — the
  OpenAI convention, the opposite of Anthropic's. So we subtract, exactly as the
  OpenAI adapter does.

* ``thoughts_token_count`` is a real reasoning-token count. **Anthropic has no
  such field.** This is the one case where adding a provider forced a schema
  change (``TokenUsage.thinking_tokens``) rather than just a new adapter — a
  provider that measures something nobody else measures is precisely when the
  core model has to grow.

* Gemini has a much richer refusal vocabulary than either of the others
  (``SAFETY``, ``RECITATION``, ``BLOCKLIST``, ``SPII``, ``PROHIBITED_CONTENT``…).
  All of them collapse to ``StopReason.REFUSAL`` for alerting, and the original
  value is preserved in ``stop_details`` so nothing is lost.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import wrapt

from .. import latency, payloads
from ..core import get_tracer
from ..schema import (
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    TokenUsage,
    namespace_effort,
)
from ..types import SpanKind, SpanStatus, StopReason

log = logging.getLogger(__name__)

_PROVIDER = "google"
_patched = False

# Gemini's finish reasons -> ours. Everything safety-shaped becomes REFUSAL so a
# single alert covers "the model declined", while stop_details keeps the exact
# reason for triage.
_FINISH_REASONS = {
    "STOP": StopReason.END_TURN,
    "MAX_TOKENS": StopReason.MAX_TOKENS,
    "SAFETY": StopReason.REFUSAL,
    "RECITATION": StopReason.REFUSAL,
    "BLOCKLIST": StopReason.REFUSAL,
    "PROHIBITED_CONTENT": StopReason.REFUSAL,
    "SPII": StopReason.REFUSAL,
    "IMAGE_SAFETY": StopReason.REFUSAL,
    "IMAGE_PROHIBITED_CONTENT": StopReason.REFUSAL,
    "MALFORMED_FUNCTION_CALL": StopReason.TOOL_USE,
}


def _request_from(kwargs: dict[str, Any]) -> LLMRequest:
    config = kwargs.get("config") or {}
    get = config.get if isinstance(config, dict) else lambda k, d=None: getattr(
        config, k, d
    )

    # Gemini is the only provider with BOTH a token budget and a level knob.
    thinking_cfg = get("thinking_config", None)
    thinking_mode = None
    budget = None
    level = None
    include_thoughts = None
    if thinking_cfg is not None:
        _tc = (
            thinking_cfg.get
            if isinstance(thinking_cfg, dict)
            else lambda k, d=None: getattr(thinking_cfg, k, d)
        )
        budget = _tc("thinking_budget")
        level = _tc("thinking_level")
        include_thoughts = _tc("include_thoughts")

        # 0 = DISABLED, -1 = AUTOMATIC, anything else = an explicit ceiling.
        # Anthropic has no equivalent on current models; OpenAI has none at all.
        if budget == 0:
            thinking_mode = "disabled"
        elif budget == -1:
            thinking_mode = "dynamic"
        elif budget is not None or level is not None:
            thinking_mode = "enabled"

        level = getattr(level, "name", level)  # enum -> str

    tools = get("tools", None) or []
    names: list[str] = []
    for t in tools:
        decls = (
            t.get("function_declarations")
            if isinstance(t, dict)
            else getattr(t, "function_declarations", None)
        ) or []
        for d in decls:
            name = d.get("name") if isinstance(d, dict) else getattr(d, "name", None)
            if name:
                names.append(name)

    system_instruction = get("system_instruction", None)

    return LLMRequest(
        provider=_PROVIDER,
        model=str(kwargs.get("model", "unknown")),
        max_tokens=get("max_output_tokens", None),
        streaming=False,
        tools_offered=names,
        thinking_mode=thinking_mode,
        # Gemini's `thinking_level` is the same CONCEPT as Anthropic's `effort`
        # and OpenAI's `reasoning_effort` — normalized onto one field name.
        # google:HIGH — Gemini's 4-level scale, kept distinct from the others.
        effort=namespace_effort(_PROVIDER, level),
        # And unlike either of them, Gemini keeps a real token budget.
        thinking_budget_tokens=budget if budget not in (None, -1, 0) else None,
        thinking_display=(
            None if include_thoughts is None
            else ("summarized" if include_thoughts else "omitted")
        ),
        reasoning_native={
            k: v
            for k, v in {
                "thinking_config.thinking_level": level,
                "thinking_config.thinking_budget": budget,
                "thinking_config.include_thoughts": include_thoughts,
            }.items()
            if v is not None
        },
        # Gemini calls the prompt `contents`, and the system prompt lives on the
        # config object rather than the top level.
        system_prompt=(
            str(system_instruction)[: payloads.MAX_FIELD_CHARS]
            if system_instruction
            else None
        ),
        messages=payloads.capture_messages(kwargs.get("contents")),
    )


def _usage_from(usage: Any) -> TokenUsage:
    """Normalize Gemini's usage_metadata onto our schema.

    Two normalizations happen here, and both are the reason a shared schema is
    worth having at all:

    * ``prompt_token_count`` includes cached tokens; our ``input_tokens`` is the
      uncached remainder. Subtract.
    * ``thoughts_token_count`` is a real count, so we can populate
      ``thinking_tokens`` — which stays ``None`` for Anthropic, because Anthropic
      genuinely does not report it.
    """
    if usage is None:
        return TokenUsage()

    prompt = getattr(usage, "prompt_token_count", 0) or 0
    candidates = getattr(usage, "candidates_token_count", 0) or 0
    cached = getattr(usage, "cached_content_token_count", 0) or 0
    thoughts = getattr(usage, "thoughts_token_count", None)

    # Gemini bills reasoning tokens as output but reports them separately from
    # candidates_token_count. Fold them in so `output_tokens` means the same
    # thing across every provider: everything generated, reasoning included.
    output = candidates + (thoughts or 0)

    return TokenUsage(
        input_tokens=max(0, prompt - cached),  # clamp: never emit a negative count
        output_tokens=output,
        cache_read_input_tokens=cached,
        thinking_tokens=thoughts,
    )


def _apply_response(span, response: Any) -> None:
    if span.llm is None or response is None:
        return

    span.llm.usage = _usage_from(getattr(response, "usage_metadata", None))

    candidates = getattr(response, "candidates", None) or []
    first = candidates[0] if candidates else None

    raw_finish = getattr(first, "finish_reason", None)
    raw_finish = getattr(raw_finish, "name", raw_finish)  # enum -> str
    stop_reason = _FINISH_REASONS.get(str(raw_finish)) if raw_finish else None

    text = None
    tool_calls: list[dict[str, Any]] = []
    content = getattr(first, "content", None)
    for part in getattr(content, "parts", None) or []:
        if getattr(part, "text", None):
            text = (text or "") + part.text
        fn = getattr(part, "function_call", None)
        if fn is not None:
            tool_calls.append(
                {"name": getattr(fn, "name", None), "input": getattr(fn, "args", None)}
            )

    # Preserve the exact Gemini reason. `SAFETY` and `RECITATION` both alert as
    # REFUSAL, but they are very different problems to debug.
    stop_details = {"category": str(raw_finish)} if raw_finish else None

    span.llm.response = LLMResponse(
        model=getattr(response, "model_version", None),
        completion=text,
        stop_reason=stop_reason,
        stop_details=stop_details,
        tool_calls=tool_calls,
        request_id=getattr(response, "response_id", None),
    )


class _StreamProxy(wrapt.ObjectProxy):
    """Observe a streamed generation without consuming it.

    Gemini sends cumulative ``usage_metadata`` on chunks, so the last one wins —
    unlike Anthropic, where final usage arrives on a single `message_delta`.
    """

    def __init__(self, wrapped, span, tracer) -> None:
        super().__init__(wrapped)
        self._self_span = span
        self._self_tracer = tracer
        self._self_timer = latency.StreamTimer()
        self._self_done = False

    def _self_observe(self, chunk: Any) -> None:
        try:
            self._self_timer.mark_token()
            _apply_response(self._self_span, chunk)
        except Exception as exc:  # noqa: BLE001
            log.debug("Tracer failed to observe Gemini chunk: %s", exc)

    def __iter__(self):
        try:
            for chunk in self.__wrapped__:
                self._self_observe(chunk)
                yield chunk
        finally:
            self._self_finish()

    async def __aiter__(self):
        try:
            async for chunk in self.__wrapped__:
                self._self_observe(chunk)
                yield chunk
        finally:
            self._self_finish()

    def _self_finish(self) -> None:
        if not self._self_done:
            self._self_done = True
            if self._self_span.llm:
                latency.apply(self._self_span.llm, self._self_timer)
            self._self_tracer.end_span(self._self_span)


def _open_span(kwargs: dict[str, Any], streaming: bool = False):
    tracer = get_tracer()
    span = tracer.start_span(SpanKind.LLM, "google.generate_content")
    request = _request_from(kwargs)
    request.streaming = streaming
    span.llm = LLMSpanData(request=request)
    return tracer, span


def _generate(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return wrapped(*args, **kwargs)

    tracer, span = _open_span(kwargs)
    try:
        result = wrapped(*args, **kwargs)
    except Exception as exc:
        from ..core import record_error

        record_error(span, exc)
        tracer.end_span(span, SpanStatus.ERROR)
        raise

    _apply_response(span, result)
    tracer.end_span(span)
    return result


async def _generate_async(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return await wrapped(*args, **kwargs)

    tracer, span = _open_span(kwargs)
    try:
        result = await wrapped(*args, **kwargs)
    except Exception as exc:
        from ..core import record_error

        record_error(span, exc)
        tracer.end_span(span, SpanStatus.ERROR)
        raise

    _apply_response(span, result)
    tracer.end_span(span)
    return result


def _generate_stream(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return wrapped(*args, **kwargs)

    tracer, span = _open_span(kwargs, streaming=True)
    stream = wrapped(*args, **kwargs)
    return _StreamProxy(stream, span, tracer)


def instrument() -> None:
    global _patched
    if _patched:
        return
    try:
        import google.genai.models  # noqa: F401
    except ImportError:
        log.debug("Tracer: google-genai not installed; skipping instrumentation.")
        return

    wrapt.wrap_function_wrapper(
        "google.genai.models", "Models.generate_content", _generate
    )
    wrapt.wrap_function_wrapper(
        "google.genai.models", "AsyncModels.generate_content", _generate_async
    )
    wrapt.wrap_function_wrapper(
        "google.genai.models", "Models.generate_content_stream", _generate_stream
    )
    _patched = True
    log.debug("Tracer: instrumented google-genai SDK.")


def uninstrument() -> None:
    global _patched
    if not _patched:
        return
    from google.genai.models import AsyncModels, Models

    for cls, attr in (
        (Models, "generate_content"),
        (AsyncModels, "generate_content"),
        (Models, "generate_content_stream"),
    ):
        # __dict__, not getattr — see the note in instrument/anthropic.py.
        func = cls.__dict__.get(attr)
        if isinstance(func, wrapt.FunctionWrapper):
            setattr(cls, attr, func.__wrapped__)
    _patched = False
