"""Auto-instrumentation for the OpenAI SDK.

The interesting part of this module is the token normalization, because the two
providers do not mean the same thing by "input tokens":

*   **Anthropic** ``usage.input_tokens`` **excludes** cached tokens — it is the
    uncached remainder, with ``cache_read_input_tokens`` reported alongside.
*   **OpenAI** ``usage.prompt_tokens`` **includes** cached tokens, with
    ``prompt_tokens_details.cached_tokens`` telling you how many of them were
    cached.

Same word, opposite meaning. A dashboard that unions the two providers on their
raw field names is silently comparing different quantities, and its cache and
cost numbers are wrong for one of them. Tracer's schema is defined on the
Anthropic semantics (uncached remainder), so we subtract here:

    input_tokens = prompt_tokens - cached_tokens

That subtraction is the whole reason a normalizing schema is worth having.
"""

from __future__ import annotations

import logging
from typing import Any

import wrapt

from .. import latency, payloads, semconv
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

_PROVIDER = "openai"
_patched = False

# Most "open-source model" deployments speak the OpenAI wire protocol: vLLM,
# Ollama's /v1 endpoint, Together, Groq, Fireworks, Anyscale, OpenRouter, TGI,
# LM Studio, LiteLLM. They therefore go through THIS instrumentor already — no
# new adapter needed.
#
# But they must not be *labelled* "openai", or two things break: your
# cost-by-provider dashboard attributes self-hosted inference to OpenAI, and the
# pricing engine tries to bill a local Llama at GPT rates. So we identify the
# backend from the client's base_url.
_HOST_PROVIDERS = {
    "api.openai.com": "openai",
    "api.together.xyz": "together",
    "api.groq.com": "groq",
    "api.fireworks.ai": "fireworks",
    "openrouter.ai": "openrouter",
    "api.deepseek.com": "deepseek",
    "api.mistral.ai": "mistral",
    "generativelanguage.googleapis.com": "google",  # Gemini's OpenAI-compat shim
    # Azure. `openai.AzureOpenAI` subclasses `OpenAI` and reuses the very same
    # Completions resource, so Azure OpenAI and Azure AI Foundry calls already
    # flow through this instrumentor.
    #
    # These MUST be matched by suffix, not treated as unknown hosts: the host is
    # `<your-resource>.openai.azure.com`, so falling through to the
    # `openai-compatible:<host>` label would mint a NEW provider string for every
    # Azure resource in the org — a cardinality explosion that would shred any
    # group-by-provider dashboard.
    ".openai.azure.com": "azure",
    ".services.ai.azure.com": "azure",
    ".cognitiveservices.azure.com": "azure",
    ".azure-api.net": "azure",
}

# Anything on a private/local address is self-hosted inference — vLLM, Ollama,
# TGI, LM Studio. There is no per-token price for these; see pricing.yaml.
_LOCAL_HINTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal")


def _detect_provider(instance: Any) -> str:
    """Infer the real backend from the client's base_url.

    Falls back to 'openai' when we cannot tell, which is the safe default for an
    unmodified client.
    """
    try:
        base_url = str(getattr(getattr(instance, "_client", None), "base_url", "") or "")
        if not base_url:
            return _PROVIDER
        host = base_url.split("://", 1)[-1].split("/", 1)[0].split(":")[0]

        if any(hint in host for hint in _LOCAL_HINTS):
            return "local"
        for known, provider in _HOST_PROVIDERS.items():
            if known in host:
                return provider
        # An unrecognized private host is still almost certainly self-hosted.
        if host.endswith(".local") or host.startswith(("10.", "192.168.", "172.")):
            return "local"
        return f"openai-compatible:{host}"
    except Exception:  # noqa: BLE001
        return _PROVIDER

# OpenAI's finish_reason vocabulary mapped onto ours. Note `length` -> MAX_TOKENS:
# both mean "we truncated your answer and returned 200 OK".
_FINISH_REASONS = {
    "stop": StopReason.END_TURN,
    "length": StopReason.MAX_TOKENS,
    "tool_calls": StopReason.TOOL_USE,
    "function_call": StopReason.TOOL_USE,
    "content_filter": StopReason.REFUSAL,
}


# Open-weight reasoning models served over the OpenAI protocol. Each family
# spells "think harder" differently, so we read the NATIVE term and publish a
# canonical one.
#
# | family    | how you turn reasoning on            | reasoning in the response |
# |-----------|--------------------------------------|---------------------------|
# | DeepSeek  | pick an -R1 / -reasoner model        | `reasoning_content`       |
# | Qwen/QwQ  | chat_template_kwargs.enable_thinking | `reasoning_content`       |
# | Llama     | NA — no native reasoning mode        | NA                        |
# | GPT o/5   | reasoning_effort                     | reasoning_tokens (count)  |
#
# Llama is the honest NA here: it has no reasoning toggle, so those fields stay
# None rather than being invented.
_REASONING_MODEL_HINTS = ("-r1", "r1-", "reasoner", "qwq", "thinking", "-o1", "-o3")


def _model_family(model: str) -> str | None:
    """Which open-weight family this is, for attribution.

    Model IDs are messy in the wild (`meta-llama/Llama-3-70B`,
    `deepseek-ai/DeepSeek-R1`, `Qwen/Qwen3-32B`, a local finetune with any name
    at all), so this is a best-effort hint recorded as metadata — never used for
    pricing, where a wrong guess would produce a wrong number.
    """
    m = model.lower()
    # MOST SPECIFIC FIRST. `mistralai/Mixtral-8x7B` contains both "mixtral" and
    # "mistral" (inside the org name "mistralai"), so a looser match ordered
    # first would label a Mixtral as a Mistral — silently, and forever.
    for family in ("deepseek", "mixtral", "mistral", "qwen", "llama", "phi",
                   "gemma", "falcon", "yi-", "command-r", "gpt-oss"):
        if family in m:
            return family.rstrip("-")
    return None


def _reasoning_from(kwargs: dict[str, Any]) -> tuple:
    """Read whichever native reasoning term this backend uses.

    Returns (effort, thinking_mode, budget, native_terms).
    """
    native: dict[str, Any] = {}
    effort = mode = None
    budget = None

    # The OpenAI SDK rejects unknown top-level kwargs, so EVERY vLLM/SGLang
    # extension has to travel inside `extra_body`. That is where Qwen's thinking
    # toggle actually lives — look only at the top level and you will conclude,
    # wrongly, that Qwen has no reasoning control at all.
    extra = kwargs.get("extra_body") or {}
    if not isinstance(extra, dict):
        extra = {}

    def _look(key: str) -> tuple[Any, str]:
        """Top level first, then extra_body — the two places a param can hide.

        Always returns a non-None name, so callers can record it unconditionally
        once they have checked the value.
        """
        if kwargs.get(key) is not None:
            return kwargs[key], key
        if extra.get(key) is not None:
            return extra[key], f"extra_body.{key}"
        return None, key

    # --- OpenAI o-series / GPT-5: reasoning_effort ---
    value, where = _look("reasoning_effort")
    if value is not None:
        effort, mode = value, "enabled"
        native[where] = value

    # --- OpenAI Responses-style nested reasoning config ---
    reasoning = kwargs.get("reasoning") or extra.get("reasoning")
    if isinstance(reasoning, dict):
        if (e := reasoning.get("effort")) is not None:
            effort, mode = e, "enabled"
            native["reasoning.effort"] = e
        if (s := reasoning.get("summary")) is not None:
            native["reasoning.summary"] = s

    # --- Qwen3 / QwQ on vLLM: a chat-template kwarg, normally inside extra_body.
    #     Undiscoverable unless you know it exists — which is the point of
    #     recording it on the span.
    ctk, ctk_where = _look("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk:
        enabled = bool(ctk["enable_thinking"])
        mode = "enabled" if enabled else "disabled"
        native[f"{ctk_where}.enable_thinking"] = ctk["enable_thinking"]

    # --- vLLM / SGLang / Together: an explicit reasoning token ceiling ---
    for key in ("max_reasoning_tokens", "thinking_budget", "reasoning_max_tokens"):
        value, where = _look(key)
        if value is not None:
            budget = value
            mode = mode or "enabled"
            native[where] = value

    # --- DeepSeek-R1 and friends: reasoning is implied by the MODEL, with no
    #     request parameter at all. The only signal is the model id.
    if mode is None:
        model = str(kwargs.get("model", "")).lower()
        if any(h in model for h in _REASONING_MODEL_HINTS):
            mode = "enabled"
            native["implied_by_model"] = kwargs.get("model")

    return effort, mode, budget, native


def _request_from(kwargs: dict[str, Any], provider: str = _PROVIDER) -> LLMRequest:
    tools = kwargs.get("tools") or []
    names = []
    for t in tools:
        if isinstance(t, dict):
            fn = t.get("function") or {}
            names.append(fn.get("name") or t.get("type", "?"))

    _effort, _thinking_mode, _budget, _native = _reasoning_from(kwargs)
    if (family := _model_family(str(kwargs.get("model", "")))):
        _native["model_family"] = family
    return LLMRequest(
        provider=provider,
        model=str(kwargs.get("model", "unknown")),
        max_tokens=kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
        streaming=bool(kwargs.get("stream", False)),
        # Canonical `effort`, read from whichever native term this backend uses.
        # openai:high is that scale's MAXIMUM; anthropic:high is mid-range.
        # The prefix is what stops a dashboard silently averaging the two.
        effort=namespace_effort(provider, _effort),
        thinking_mode=_thinking_mode,
        thinking_budget_tokens=_budget,
        # The native vocabulary, preserved: canonical for dashboards, native so
        # the span still says what was literally sent.
        reasoning_native=_native,
        tools_offered=names,
        # Captured here, scrubbed by the redaction processor before any exporter
        # sees it, and dropped entirely on spans the sampler does not select.
        messages=payloads.capture_messages(kwargs.get("messages")),
    )


def _usage_from(usage: Any) -> TokenUsage:
    """Normalize OpenAI's usage onto our (Anthropic-semantics) schema."""
    if usage is None:
        return TokenUsage()

    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0

    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0 if details else 0
    cache_write = getattr(details, "cache_write_tokens", 0) or 0 if details else 0

    # OpenAI DOES report reasoning tokens — `completion_tokens_details.
    # reasoning_tokens` — where Anthropic reports nothing at all. Same field as
    # Gemini's thoughts_token_count once normalized, so a mixed-provider run can
    # finally answer "how much am I spending on reasoning?" for the providers
    # that will tell us, and honestly say None for the one that won't.
    #
    # These are a SUBSET of completion_tokens, not an addition — do not sum them.
    completion_details = getattr(usage, "completion_tokens_details", None)
    reasoning = (
        getattr(completion_details, "reasoning_tokens", None)
        if completion_details
        else None
    )

    # The normalization. OpenAI's prompt_tokens is the TOTAL; our input_tokens
    # is the uncached remainder, so the cached portion has to come out.
    # max(0, ...) guards against a provider reporting cached > prompt, which
    # would otherwise produce a negative token count and a negative cost.
    uncached = max(0, prompt - cached - cache_write)

    return TokenUsage(
        input_tokens=uncached,
        output_tokens=completion,
        cache_read_input_tokens=cached,
        cache_creation_input_tokens=cache_write,
        thinking_tokens=reasoning,
    )


def _reasoning_text(message: Any) -> str | None:
    """DeepSeek-R1 and vLLM/SGLang reasoning parsers return the chain of thought
    as `reasoning_content` on the message — a NON-STANDARD field the OpenAI SDK
    keeps only because its models allow extras.

    Also try `reasoning`, which some gateways use instead. Anthropic exposes this
    as thinking BLOCKS and OpenAI's own models expose only a token COUNT, so this
    is a third shape for the same idea.
    """
    if message is None:
        return None
    for attr in ("reasoning_content", "reasoning"):
        if (v := getattr(message, attr, None)) and isinstance(v, str):
            return v
    extra = getattr(message, "model_extra", None) or {}
    for key in ("reasoning_content", "reasoning"):
        if isinstance(extra.get(key), str):
            return extra[key]
    return None


def _apply_completion(span, completion: Any) -> None:
    if span.llm is None or completion is None:
        return

    span.llm.usage = _usage_from(getattr(completion, "usage", None))

    choices = getattr(completion, "choices", None) or []
    first = choices[0] if choices else None
    message = getattr(first, "message", None)

    # Open-weight reasoning models return the chain of thought as text rather
    # than a token count. Measure it the same way we do Anthropic's thinking
    # blocks, so the derived signal is consistent across providers.
    if (reasoning := _reasoning_text(message)) is not None:
        span.llm.thinking_blocks = 1
        span.llm.thinking_chars = len(reasoning)

    stop_reason = None
    raw_finish = getattr(first, "finish_reason", None)
    if raw_finish:
        stop_reason = _FINISH_REASONS.get(raw_finish)

    tool_calls = []
    for call in (getattr(message, "tool_calls", None) or []):
        fn = getattr(call, "function", None)
        tool_calls.append(
            {
                "id": getattr(call, "id", None),
                "name": getattr(fn, "name", None),
                "input": getattr(fn, "arguments", None),
            }
        )

    span.llm.response = LLMResponse(
        model=getattr(completion, "model", None),
        completion=getattr(message, "content", None),
        stop_reason=stop_reason,
        tool_calls=tool_calls,
        request_id=getattr(completion, "id", None),
    )


class _StreamProxy(wrapt.ObjectProxy):
    """Observe a streamed completion without consuming it.

    OpenAI only sends a usage chunk when the caller passes
    ``stream_options={"include_usage": True}``. Without it there is no token
    count on a streamed call — from anyone, not just us. We record what arrives
    and leave the gap visible rather than inventing a number.
    """

    def __init__(self, wrapped, span, tracer) -> None:
        super().__init__(wrapped)
        self._self_span = span
        self._self_tracer = tracer
        self._self_timer = latency.StreamTimer()
        self._self_done = False

    def _self_observe(self, chunk: Any) -> None:
        try:
            span = self._self_span
            choices_now = getattr(chunk, "choices", None) or []
            if choices_now and getattr(choices_now[0], "delta", None) is not None:
                self._self_timer.mark_token()

            usage = getattr(chunk, "usage", None)
            if usage is not None and span.llm:
                span.llm.usage = _usage_from(usage)

            choices = getattr(chunk, "choices", None) or []
            if choices and span.llm:
                raw_finish = getattr(choices[0], "finish_reason", None)
                if raw_finish:
                    reason = _FINISH_REASONS.get(raw_finish)
                    if span.llm.response is None:
                        span.llm.response = LLMResponse(
                            model=getattr(chunk, "model", None)
                        )
                    span.llm.response.stop_reason = reason
        except Exception as exc:  # noqa: BLE001
            log.debug("Tracer failed to observe OpenAI chunk: %s", exc)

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
            if (
                self._self_span.llm
                and self._self_span.llm.usage.total_tokens == 0
            ):
                # Make the blind spot explicit rather than reporting a confident zero.
                self._self_span.attributes[semconv.T_USAGE_UNAVAILABLE] = True
                self._self_span.attributes[semconv.T_USAGE_HINT] = (
                    'pass stream_options={"include_usage": True} to get token counts '
                    "on streamed OpenAI calls"
                )
            self._self_tracer.end_span(self._self_span)


def _open_span(kwargs: dict[str, Any], instance: Any = None):
    tracer = get_tracer()
    provider = _detect_provider(instance)
    # Name the span after the real backend, so "vllm.chat.completions.create"
    # and "openai.chat.completions.create" are distinguishable at a glance.
    span = tracer.start_span(SpanKind.LLM, f"{provider}.chat.completions.create")
    span.llm = LLMSpanData(request=_request_from(kwargs, provider))
    return tracer, span


def _create_sync(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return wrapped(*args, **kwargs)

    tracer, span = _open_span(kwargs, instance)
    try:
        result = wrapped(*args, **kwargs)
    except Exception as exc:
        from ..core import record_error

        record_error(span, exc)
        tracer.end_span(span, SpanStatus.ERROR)
        raise

    if kwargs.get("stream"):
        return _StreamProxy(result, span, tracer)

    _apply_completion(span, result)
    tracer.end_span(span)
    return result


async def _create_async(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return await wrapped(*args, **kwargs)

    tracer, span = _open_span(kwargs, instance)
    try:
        result = await wrapped(*args, **kwargs)
    except Exception as exc:
        from ..core import record_error

        record_error(span, exc)
        tracer.end_span(span, SpanStatus.ERROR)
        raise

    if kwargs.get("stream"):
        return _StreamProxy(result, span, tracer)

    _apply_completion(span, result)
    tracer.end_span(span)
    return result


def instrument() -> None:
    global _patched
    if _patched:
        return
    try:
        import openai.resources.chat.completions  # noqa: F401
    except ImportError:
        log.debug("Tracer: openai SDK not installed; skipping instrumentation.")
        return

    wrapt.wrap_function_wrapper(
        "openai.resources.chat.completions", "Completions.create", _create_sync
    )
    wrapt.wrap_function_wrapper(
        "openai.resources.chat.completions", "AsyncCompletions.create", _create_async
    )
    _patched = True
    log.debug("Tracer: instrumented openai SDK.")


def uninstrument() -> None:
    global _patched
    if not _patched:
        return
    from openai.resources.chat.completions import AsyncCompletions, Completions

    for cls in (Completions, AsyncCompletions):
        # __dict__, not getattr — see the note in instrument/anthropic.py.
        func = cls.__dict__.get("create")
        if isinstance(func, wrapt.FunctionWrapper):
            setattr(cls, "create", func.__wrapped__)
    _patched = False
