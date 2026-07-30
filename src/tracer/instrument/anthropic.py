"""Auto-instrumentation for the Anthropic SDK.

Patches ``Messages.create`` / ``AsyncMessages.create`` (streaming and not) and
the ``Messages.stream`` / ``AsyncMessages.stream`` helpers, so an existing
application gets full LLM tracing with a single ``tracer.init()`` and no code
changes.

Two things here are load-bearing and easy to get wrong:

**Streaming usage arrives on ``message_delta``, not ``message_stop``.** An
instrumentor that only hooks the last event reports zero tokens for every
streamed call. We accumulate from ``message_start`` (initial usage) and
``message_delta`` (final output tokens).

**We never consume the user's stream.** The proxy observes events as the caller
pulls them, and on exit reads ``current_message_snapshot`` — a non-consuming
accessor. Draining a stream the caller abandoned early would change their
behaviour and their bill.
"""

from __future__ import annotations

import logging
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
from ..types import CacheTTL, SpanKind, SpanStatus, StopReason

log = logging.getLogger(__name__)

_PROVIDER = "anthropic"
_patched = False

# Claude is served through several clouds, and every one of them reuses the same
# `Messages` resource class — `AnthropicFoundry`, `AnthropicBedrockMantle`,
# `AnthropicVertex` and `AnthropicAWS` all subclass it without overriding
# `create()`. So they are ALREADY instrumented by the patch below; nothing extra
# is needed to trace them.
#
# What they DO need is to be told apart. Labelling every one of them "anthropic"
# means you cannot answer "how much are we spending on Bedrock?" — the spend is
# real, but it is invisible as a category.
#
# So the span records the platform as its provider, and `provider_aliases` in
# pricing.yaml maps it back to `anthropic` for rate lookup. Accurate attribution
# and correct pricing, without duplicating the rate table four times.
_CLIENT_PLATFORMS = {
    "AnthropicBedrockMantle": "bedrock",
    "AnthropicBedrock": "bedrock",
    "AnthropicVertex": "vertex",
    "AnthropicFoundry": "foundry",
    "AnthropicAWS": "aws",
}


def _detect_platform(instance: Any) -> str:
    """Which cloud served this call. Falls back to the first-party API."""
    try:
        client = getattr(instance, "_client", None)
        name = type(client).__name__ if client is not None else ""
        # Async variants are prefixed, e.g. AsyncAnthropicBedrockMantle.
        if name.startswith("Async"):
            name = name[len("Async") :]
        return _CLIENT_PLATFORMS.get(name, _PROVIDER)
    except Exception:  # noqa: BLE001
        return _PROVIDER


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------


def _cache_ttl(kwargs: dict[str, Any]) -> CacheTTL:
    """Which TTL was requested — it sets the cache-write cost multiplier, so it
    has to be read off the request, not guessed at pricing time."""
    blocks: list[Any] = []
    system = kwargs.get("system")
    if isinstance(system, list):
        blocks.extend(system)
    for message in kwargs.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            blocks.extend(content)
    for block in blocks:
        if isinstance(block, dict):
            cc = block.get("cache_control") or {}
            if isinstance(cc, dict) and cc.get("ttl") == "1h":
                return CacheTTL.ONE_HOUR
    return CacheTTL.FIVE_MINUTES


def _request_from(kwargs: dict[str, Any], provider: str = _PROVIDER) -> LLMRequest:
    tools = kwargs.get("tools") or []
    tool_names = [
        t.get("name") or t.get("type", "?") for t in tools if isinstance(t, dict)
    ]
    thinking = kwargs.get("thinking") or {}
    output_config = kwargs.get("output_config") or {}
    if not isinstance(thinking, dict):
        thinking = {}
    if not isinstance(output_config, dict):
        output_config = {}

    # The modern budget: a ceiling for a whole agentic loop that the model is
    # AWARE of and paces itself against. Nested inside output_config, unlike the
    # legacy budget_tokens which sat on `thinking`. Easy to miss, and it is the
    # only "budget" that exists on current models.
    task_budget = output_config.get("task_budget") or {}
    if not isinstance(task_budget, dict):
        task_budget = {}

    return LLMRequest(
        provider=provider,
        model=str(kwargs.get("model", "unknown")),
        max_tokens=kwargs.get("max_tokens"),
        stop_sequences=list(kwargs.get("stop_sequences") or []),
        streaming=bool(kwargs.get("stream", False)),
        # Namespaced: anthropic's `high` is mid-range on a 5-level scale, while
        # OpenAI's `high` is its maximum. Bare values would merge in a GROUP BY.
        effort=namespace_effort(provider, output_config.get("effort")),
        thinking_mode=thinking.get("type"),
        thinking_display=thinking.get("display"),
        reasoning_native={
            k: v
            for k, v in {
                "output_config.effort": output_config.get("effort"),
                "thinking.type": thinking.get("type"),
                "thinking.display": thinking.get("display"),
                "thinking.budget_tokens": thinking.get("budget_tokens"),
                "output_config.task_budget.total": task_budget.get("total"),
            }.items()
            if v is not None
        },
        # Legacy, pre-4.7 only. Captured because seeing it on a span against a
        # CURRENT model instantly explains an otherwise mysterious 400.
        thinking_budget_tokens=thinking.get("budget_tokens"),
        task_budget_tokens=task_budget.get("total"),
        speed=kwargs.get("speed"),
        tools_offered=tool_names,
        beta_flags=list(kwargs.get("betas") or []),
        # The prompt itself. Captured here and scrubbed downstream: the redaction
        # processor runs before any exporter sees the span, and the sampler drops
        # these entirely on spans it does not select. Capturing at the SDK
        # boundary is the only place we see the *actual* bytes sent to the model
        # — a framework's view of "the prompt" is a reconstruction.
        system_prompt=_system_text(kwargs.get("system")),
        messages=payloads.capture_messages(kwargs.get("messages")),
    )


def _system_text(system: Any) -> str | None:
    """`system` is either a string or a list of content blocks."""
    if system is None:
        return None
    if isinstance(system, str):
        return system[: payloads.MAX_FIELD_CHARS]
    if isinstance(system, list):
        parts = [
            str(b.get("text", "")) for b in system if isinstance(b, dict)
        ]
        return "\n".join(p for p in parts if p)[: payloads.MAX_FIELD_CHARS] or None
    return str(system)[: payloads.MAX_FIELD_CHARS]


def _apply_usage(span_data: LLMSpanData, usage: Any, ttl: CacheTTL) -> None:
    """Copy the provider's usage object onto our schema.

    Note there is no thinking-token field to copy — extended thinking is billed
    inside ``output_tokens``. Reasoning cost is derived from the thinking blocks
    we count in ``_apply_message``, not read from the API.
    """
    if usage is None:
        return
    span_data.usage = TokenUsage(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0)
        or 0,
        cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_ttl=ttl,
    )


def _apply_message(span, message: Any, ttl: CacheTTL) -> None:
    """Record a completed Message onto the span."""
    if span.llm is None or message is None:
        return

    _apply_usage(span.llm, getattr(message, "usage", None), ttl)

    stop_reason = None
    raw_stop = getattr(message, "stop_reason", None)
    if raw_stop:
        try:
            stop_reason = StopReason(raw_stop)
        except ValueError:
            log.debug("Unknown Anthropic stop_reason %r", raw_stop)

    stop_details = getattr(message, "stop_details", None)
    if stop_details is not None and hasattr(stop_details, "model_dump"):
        stop_details = stop_details.model_dump()

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    thinking_blocks = 0
    thinking_chars = 0
    fell_back = False

    for block in getattr(message, "content", None) or []:
        btype = getattr(block, "type", None)
        if btype == "text":
            text_parts.append(getattr(block, "text", "") or "")
        elif btype == "thinking":
            thinking_blocks += 1
            thinking_chars += len(getattr(block, "thinking", "") or "")
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": getattr(block, "id", None),
                    "name": getattr(block, "name", None),
                    "input": getattr(block, "input", None),
                }
            )
        elif btype == "fallback":
            # Another model declined and this one took over. Top-level usage
            # then under-reports true spend — flag it so cost is not trusted
            # blindly.
            fell_back = True

    span.llm.thinking_blocks = thinking_blocks
    span.llm.thinking_chars = thinking_chars

    usage = getattr(message, "usage", None)
    iterations = getattr(usage, "iterations", None) or []
    if iterations:
        try:
            iterations = [
                i.model_dump() if hasattr(i, "model_dump") else dict(i)
                for i in iterations
            ]
        except Exception:  # noqa: BLE001
            iterations = []

    span.llm.response = LLMResponse(
        model=getattr(message, "model", None),
        completion="".join(text_parts) or None,
        stop_reason=stop_reason,
        stop_details=stop_details,
        tool_calls=tool_calls,
        request_id=getattr(message, "_request_id", None) or getattr(message, "id", None),
        inference_geo=getattr(usage, "inference_geo", None),
        fell_back=fell_back,
        iterations=iterations,
    )


# --------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------


class _EventRecorder:
    """Observes raw stream events without altering them."""

    def __init__(self, span, ttl: CacheTTL) -> None:
        self.span = span
        self.ttl = ttl
        self.timer = latency.StreamTimer()

    def finalize(self) -> None:
        """Compute the derived latency metrics once the stream is done.

        Deferred to here on purpose: TPOT and TPS are computed from the
        provider's authoritative `output_tokens`, which only arrives on
        `message_delta` at the END of the stream.
        """
        if self.span.llm:
            latency.apply(self.span.llm, self.timer)

    def observe(self, event: Any) -> None:
        try:
            etype = getattr(event, "type", None)

            if etype == "content_block_delta":
                # One mark per delta -> TTFT, ITL, jitter, TPOT, TPS all fall out.
                self.timer.mark_token()

            elif etype == "message_start":
                message = getattr(event, "message", None)
                if message is not None and self.span.llm:
                    _apply_usage(self.span.llm, getattr(message, "usage", None), self.ttl)
                    self.span.llm.response = LLMResponse(
                        model=getattr(message, "model", None),
                        request_id=getattr(message, "id", None),
                    )

            elif etype == "message_delta":
                # Final usage lands HERE, not on message_stop. This is the line
                # that separates a working streaming instrumentor from one that
                # reports zero tokens on every streamed call.
                usage = getattr(event, "usage", None)
                if usage is not None and self.span.llm:
                    existing = self.span.llm.usage
                    self.span.llm.usage = TokenUsage(
                        input_tokens=getattr(usage, "input_tokens", None)
                        or existing.input_tokens,
                        output_tokens=getattr(usage, "output_tokens", 0) or 0,
                        cache_creation_input_tokens=(
                            getattr(usage, "cache_creation_input_tokens", None)
                            or existing.cache_creation_input_tokens
                        ),
                        cache_read_input_tokens=(
                            getattr(usage, "cache_read_input_tokens", None)
                            or existing.cache_read_input_tokens
                        ),
                        cache_ttl=self.ttl,
                    )
                delta = getattr(event, "delta", None)
                raw_stop = getattr(delta, "stop_reason", None)
                if raw_stop and self.span.llm and self.span.llm.response:
                    try:
                        self.span.llm.response.stop_reason = StopReason(raw_stop)
                    except ValueError:
                        pass
        except Exception as exc:  # noqa: BLE001 - observation must never break the stream
            log.debug("Tracer failed to observe stream event: %s", exc)


class _StreamProxy(wrapt.ObjectProxy):
    """Wraps a raw ``Stream`` from ``create(stream=True)``.

    Everything is forwarded; we only watch what goes past and close the span
    when the caller is done.
    """

    def __init__(self, wrapped, span, recorder, tracer) -> None:
        super().__init__(wrapped)
        self._self_span = span
        self._self_recorder = recorder
        self._self_tracer = tracer
        self._self_closed = False

    def __iter__(self):
        try:
            for event in self.__wrapped__:
                self._self_recorder.observe(event)
                yield event
        finally:
            self._self_finish()

    async def __aiter__(self):
        try:
            async for event in self.__wrapped__:
                self._self_recorder.observe(event)
                yield event
        finally:
            self._self_finish()

    def _self_finish(self) -> None:
        if not self._self_closed:
            self._self_closed = True
            self._self_recorder.finalize()
            self._self_tracer.end_span(self._self_span)


class _StreamManagerProxy(wrapt.ObjectProxy):
    """Wraps the ``.stream()`` context manager.

    **Hook `_iterator`, not `__iter__`.** The obvious design — return a proxy of
    the MessageStream and override `__iter__` — silently records NOTHING for the
    most common idiom in the SDK::

        with client.messages.stream(...) as s:
            for text in s.text_stream:   # <- never touches our __iter__

    `MessageStream.__init__` does `self.text_stream = self.__stream_text__()`,
    creating a generator **bound to the real object at construction time**. A
    proxy's `__iter__` is bypassed entirely, and you get a span with zero tokens,
    zero cost and no latency — which looks like a working integration.

    But `__iter__` and `text_stream` both pull from one choke point,
    `self._iterator`. Wrapping that covers every access path, so we hand back the
    real MessageStream rather than a proxy of it.

    On exit we read ``current_message_snapshot`` — non-consuming, so a caller who
    breaks out early keeps exactly the behaviour (and the bill) they would have
    had without Tracer installed. We keep our own reference to the stream from
    ``__enter__``: the manager stores it under a name-mangled private attribute
    (``_MessageStreamManager__stream``), and reaching for that would be a second
    silent-null bug the day the SDK renames it.
    """

    def __init__(self, wrapped, span, recorder, tracer) -> None:
        super().__init__(wrapped)
        self._self_span = span
        self._self_recorder = recorder
        self._self_tracer = tracer
        self._self_stream = None

    def _self_hook(self, stream):
        """Splice the recorder into the stream's single iteration choke point."""
        self._self_stream = stream
        try:
            original = stream._iterator

            def observed():
                for event in original:
                    self._self_recorder.observe(event)
                    yield event

            stream._iterator = observed()
        except Exception as exc:  # noqa: BLE001 - never break the caller's stream
            log.debug("Tracer could not hook the stream iterator: %s", exc)
        return stream

    def __enter__(self):
        return self._self_hook(self.__wrapped__.__enter__())

    def __exit__(self, exc_type, exc, tb):
        self._self_close(exc_type, exc)
        return self.__wrapped__.__exit__(exc_type, exc, tb)

    async def __aenter__(self):
        return self._self_hook(await self.__wrapped__.__aenter__())

    async def __aexit__(self, exc_type, exc, tb):
        self._self_close(exc_type, exc)
        return await self.__wrapped__.__aexit__(exc_type, exc, tb)

    def _self_close(self, exc_type, exc) -> None:
        span = self._self_span
        try:
            if self._self_stream is not None:
                snapshot = getattr(
                    self._self_stream, "current_message_snapshot", None
                )
                if snapshot is not None:
                    _apply_message(span, snapshot, self._self_recorder.ttl)
        except Exception as exc_inner:  # noqa: BLE001
            log.debug("Tracer could not snapshot stream: %s", exc_inner)

        self._self_recorder.finalize()

        if exc_type is not None:
            from ..core import record_error

            record_error(span, exc)
            self._self_tracer.end_span(span, SpanStatus.ERROR)
        else:
            self._self_tracer.end_span(span)


# --------------------------------------------------------------------------
# Patches
# --------------------------------------------------------------------------


def _open_span(kwargs: dict[str, Any], instance: Any = None):
    tracer = get_tracer()
    platform = _detect_platform(instance)
    request = _request_from(kwargs, platform)
    span = tracer.start_span(SpanKind.LLM, f"{platform}.messages.create")
    span.llm = LLMSpanData(request=request)
    return tracer, span, _cache_ttl(kwargs)


def _create_sync(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return wrapped(*args, **kwargs)

    tracer, span, ttl = _open_span(kwargs, instance)
    try:
        result = wrapped(*args, **kwargs)
    except Exception as exc:
        from ..core import record_error

        record_error(span, exc)
        tracer.end_span(span, SpanStatus.ERROR)
        raise  # the application's exception passes through untouched

    if kwargs.get("stream"):
        return _StreamProxy(result, span, _EventRecorder(span, ttl), tracer)

    _apply_message(span, result, ttl)
    tracer.end_span(span)
    return result


async def _create_async(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return await wrapped(*args, **kwargs)

    tracer, span, ttl = _open_span(kwargs, instance)
    try:
        result = await wrapped(*args, **kwargs)
    except Exception as exc:
        from ..core import record_error

        record_error(span, exc)
        tracer.end_span(span, SpanStatus.ERROR)
        raise

    if kwargs.get("stream"):
        return _StreamProxy(result, span, _EventRecorder(span, ttl), tracer)

    _apply_message(span, result, ttl)
    tracer.end_span(span)
    return result


def _stream_helper(wrapped, instance, args, kwargs):
    tracer = get_tracer()
    if not tracer.enabled:
        return wrapped(*args, **kwargs)

    tracer, span, ttl = _open_span(kwargs, instance)
    if span.llm is not None:
        span.llm.request.streaming = True
    manager = wrapped(*args, **kwargs)
    return _StreamManagerProxy(manager, span, _EventRecorder(span, ttl), tracer)


def instrument() -> None:
    """Patch the Anthropic SDK. Idempotent; a no-op if the SDK is absent."""
    global _patched
    if _patched:
        return
    try:
        import anthropic.resources.messages as messages  # noqa: F401
    except ImportError:
        log.debug("Tracer: anthropic SDK not installed; skipping instrumentation.")
        return

    wrapt.wrap_function_wrapper(
        "anthropic.resources.messages", "Messages.create", _create_sync
    )
    wrapt.wrap_function_wrapper(
        "anthropic.resources.messages", "AsyncMessages.create", _create_async
    )
    wrapt.wrap_function_wrapper(
        "anthropic.resources.messages", "Messages.stream", _stream_helper
    )
    wrapt.wrap_function_wrapper(
        "anthropic.resources.messages", "AsyncMessages.stream", _stream_helper
    )

    # The BETA namespace is a SEPARATE class that does NOT subclass the standard
    # one and defines its own create(). Patching only the standard namespace
    # therefore leaves every beta feature completely untraced — silently, with no
    # error: zero tokens, zero cost, no span at all.
    #
    # That is not a niche path. It is where these live:
    #   * task budgets      (the modern agentic-loop token ceiling)
    #   * fast mode         (`speed="fast"`)
    #   * compaction        (long conversations)
    #   * context editing
    #   * the MCP connector
    #
    # i.e. exactly the features a serious agent deployment uses.
    for target in (
        ("Messages.create", _create_sync),
        ("AsyncMessages.create", _create_async),
        ("Messages.stream", _stream_helper),
        ("AsyncMessages.stream", _stream_helper),
    ):
        try:
            wrapt.wrap_function_wrapper(
                "anthropic.resources.beta.messages.messages", target[0], target[1]
            )
        except Exception as exc:  # noqa: BLE001
            # The beta surface moves faster than the stable one. If a name is
            # gone, degrade to "beta untraced" rather than breaking startup.
            log.debug("Tracer: could not instrument beta %s: %s", target[0], exc)

    _patched = True
    log.debug("Tracer: instrumented anthropic SDK (standard + beta).")


def uninstrument() -> None:
    """Undo the patches. Primarily for tests."""
    global _patched
    if not _patched:
        return
    from anthropic.resources.messages import AsyncMessages, Messages

    targets = [
        (Messages, "create"),
        (AsyncMessages, "create"),
        (Messages, "stream"),
        (AsyncMessages, "stream"),
    ]

    # The beta namespace must be unwrapped too, or a re-instrument stacks
    # wrappers and every beta call gets counted twice.
    try:
        from anthropic.resources.beta.messages.messages import (
            AsyncMessages as BetaAsyncMessages,
        )
        from anthropic.resources.beta.messages.messages import Messages as BetaMessages

        targets += [
            (BetaMessages, "create"),
            (BetaAsyncMessages, "create"),
            (BetaMessages, "stream"),
            (BetaAsyncMessages, "stream"),
        ]
    except ImportError:  # pragma: no cover
        pass

    for cls, attr in targets:
        # Read from __dict__, NOT getattr: wrapt's FunctionWrapper is a
        # descriptor, so getattr(cls, attr) hands back a *BoundFunctionWrapper*
        # and the isinstance check silently misses. The patch then survives
        # "uninstrument" and wrappers stack on the next instrument() call.
        func = cls.__dict__.get(attr)
        if isinstance(func, wrapt.FunctionWrapper):
            setattr(cls, attr, func.__wrapped__)
    _patched = False
