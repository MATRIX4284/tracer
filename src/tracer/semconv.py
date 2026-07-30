"""Mapping from our :class:`Span` onto OpenTelemetry GenAI semantic conventions.

This module is the reason Tracer data is portable. Anything an existing backend
already understands (Jaeger, Tempo, Datadog, Langfuse, Phoenix) is emitted under
the standard ``gen_ai.*`` keys. Everything the semconv does not model — cache
tokens, cost breakdown, agent trajectory, stop-reason detail — goes under our
own ``tracer.*`` namespace so it never collides with a future semconv key.

Keep the two namespaces strictly separated. Putting a Tracer-specific field
under ``gen_ai.*`` is how you end up incompatible with the ecosystem you joined
it for.
"""

from __future__ import annotations

from typing import Any

from .schema import Span
from .types import SpanKind

# --- OpenTelemetry GenAI semantic conventions -----------------------------
GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_ID = "gen_ai.response.id"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"

# --- Tracer extensions ----------------------------------------------------
# Everything the GenAI semconv does not model.
T_RUN_ID = "tracer.run_id"
T_SESSION_ID = "tracer.session_id"
T_USER_ID = "tracer.user_id"
T_TENANT_ID = "tracer.tenant_id"
T_FEATURE = "tracer.feature"
T_ENVIRONMENT = "tracer.environment"
T_RELEASE = "tracer.release"
T_PROMPT_TEMPLATE_ID = "tracer.prompt.template_id"
T_PROMPT_VERSION = "tracer.prompt.version"
T_STEP_INDEX = "tracer.step_index"

T_CACHE_CREATION_TOKENS = "tracer.usage.cache_creation_input_tokens"
T_CACHE_READ_TOKENS = "tracer.usage.cache_read_input_tokens"
T_TOTAL_INPUT_TOKENS = "tracer.usage.total_input_tokens"
T_CACHE_HIT_RATIO = "tracer.usage.cache_hit_ratio"
T_THINKING_BLOCKS = "tracer.usage.thinking_blocks"
T_THINKING_TOKENS = "tracer.usage.thinking_tokens"
T_EFFORT = "tracer.request.effort"
T_THINKING_MODE = "tracer.request.thinking_mode"
T_THINKING_DISPLAY = "tracer.request.thinking_display"
T_TASK_BUDGET = "tracer.request.task_budget_tokens"
T_REASONING_NATIVE = "tracer.request.reasoning_native"
"""The provider's OWN term+value, JSON-encoded. Canonical fields group across
providers; this one says what was literally sent."""
T_THINKING_BUDGET = "tracer.request.thinking_budget_tokens"
"""Gemini: current. Anthropic: legacy pre-4.7 — its presence on a current model
explains a 400. OpenAI: NA."""
"""Only emitted when the provider actually reports it (Gemini does, Anthropic
does not). Absent means 'not measured', which is different from zero."""

T_COST_TOTAL = "tracer.cost.total"
T_COST_INPUT = "tracer.cost.input"
T_COST_OUTPUT = "tracer.cost.output"
T_COST_CACHE_WRITE = "tracer.cost.cache_write"
T_COST_CACHE_READ = "tracer.cost.cache_read"

T_TTFT_MS = "tracer.latency.time_to_first_token_ms"
T_TTLT_MS = "tracer.latency.time_to_last_token_ms"
T_DECODE_MS = "tracer.latency.decode_ms"
T_ITL_MS = "tracer.latency.inter_token_latency_ms"
T_ITL_P50_MS = "tracer.latency.inter_token_latency_p50_ms"
T_ITL_P95_MS = "tracer.latency.inter_token_latency_p95_ms"
T_ITL_P99_MS = "tracer.latency.inter_token_latency_p99_ms"
T_JITTER_MS = "tracer.latency.inter_token_jitter_ms"
T_TPOT_MS = "tracer.latency.time_per_output_token_ms"
T_TPS = "tracer.latency.output_tokens_per_second"
T_STREAM_DELTAS = "tracer.latency.stream_delta_count"
T_STOP_REASON = "tracer.response.stop_reason"
T_SILENT_FAILURE = "tracer.response.silent_failure"
T_REFUSAL_CATEGORY = "tracer.response.refusal_category"
T_FELL_BACK = "tracer.response.fell_back"
T_RETRY_COUNT = "tracer.retry_count"

T_ERROR_TYPE = "tracer.error.type"
T_ERROR_RETRYABLE = "tracer.error.retryable"
T_ERROR_STATUS = "tracer.error.status_code"

T_TOOL_HALLUCINATED = "tracer.tool.hallucinated"
T_TOOL_SCHEMA_INVALID = "tracer.tool.schema_validation_failed"

T_AGENT_STEPS = "tracer.agent.total_steps"
T_AGENT_TERMINATION = "tracer.agent.termination_reason"
T_AGENT_SUCCESS = "tracer.agent.task_succeeded"
T_AGENT_LOOP = "tracer.agent.loop_detected"
T_AGENT_WALL_CLOCK = "tracer.agent.wall_clock_ms"
T_AGENT_SUMMED = "tracer.agent.summed_span_ms"
T_AGENT_PARALLELISM = "tracer.agent.parallelism_ratio"

# Subtree timing — where the time in this span's children went. Present on any
# span with children, so it serves both agent runs and individual turns.
T_TIMING_LLM_MS = "tracer.timing.llm_ms"
T_TIMING_TOOL_MS = "tracer.timing.tool_ms"
T_TIMING_RETRIEVAL_MS = "tracer.timing.retrieval_ms"
T_TIMING_GUARDRAIL_MS = "tracer.timing.guardrail_ms"
T_TIMING_OTHER_MS = "tracer.timing.other_ms"
T_TIMING_SUMMED_MS = "tracer.timing.summed_ms"
T_TIMING_DOMINANT = "tracer.timing.dominant"
"""One word for "why was this slow?" — llm | tool | retrieval | guardrail | other."""
T_TIMING_LLM_CALLS = "tracer.timing.llm_calls"
T_TIMING_TOOL_CALLS = "tracer.timing.tool_calls"

T_PAYLOADS_REDACTED = "tracer.payloads_redacted"

# Names set by PROCESSORS and INTEGRATIONS. These were previously written as raw
# string literals at the emit site — which meant the attribute vocabulary lived
# in two places, and a typo in one of them was invisible (the string just becomes
# a different attribute and a dashboard query silently returns nothing). Every
# `tracer.*` name now has exactly one home: here.
T_CACHE_SUSPECTED_MISS = "tracer.cache.suspected_miss"
"""A large prompt that hit the cache 0% — usually a silent invalidator."""
T_PII_TYPES = "tracer.pii.types"
T_PII_COUNT = "tracer.pii.count"
T_REDACTION_FAILED = "tracer.redaction.failed"
"""Redaction raised, so payloads were stripped wholesale (fail-closed)."""
T_SAMPLING_REASON = "tracer.sampling.reason"
T_PAYLOADS_DROPPED = "tracer.payloads_dropped"
"""Span kept, but payloads dropped by sampling — tokens/cost still present."""
T_LLM_SOURCE = "tracer.llm.source"
"""Which layer produced this LLM span, e.g. 'langchain_callback'."""
T_USAGE_FROM_FRAMEWORK = "tracer.usage.from_framework"
"""Tokens came from a framework callback, not the SDK — lossier, no cache split."""
T_USAGE_UNAVAILABLE = "tracer.usage.unavailable"
T_USAGE_HINT = "tracer.usage.hint"
"""How to fix a missing count, e.g. the OpenAI streaming include_usage note."""

# GenAI's operation vocabulary is narrower than our span kinds, so kinds it has
# no word for fall back to their own name under gen_ai.operation.name.
_OPERATION_BY_KIND = {
    SpanKind.LLM: "chat",
    SpanKind.EMBEDDING: "embeddings",
    SpanKind.AGENT: "invoke_agent",
    SpanKind.TOOL: "execute_tool",
}


def operation_name(kind: SpanKind) -> str:
    return _OPERATION_BY_KIND.get(kind, kind.value)


def to_otel_attributes(span: Span) -> dict[str, Any]:
    """Flatten a span into OTel attributes.

    Nulls are dropped rather than emitted — an attribute that is present but
    empty is harder to query than one that is simply absent.
    """
    attrs: dict[str, Any] = {
        GEN_AI_OPERATION_NAME: operation_name(span.kind),
        T_ENVIRONMENT: span.environment,
    }

    _set(attrs, T_RUN_ID, span.run_id)
    _set(attrs, T_SESSION_ID, span.session_id)
    _set(attrs, T_USER_ID, span.user_id)
    _set(attrs, T_TENANT_ID, span.tenant_id)
    _set(attrs, T_FEATURE, span.feature)
    _set(attrs, T_RELEASE, span.release)
    _set(attrs, T_PROMPT_TEMPLATE_ID, span.prompt_template_id)
    _set(attrs, T_PROMPT_VERSION, span.prompt_version)
    _set(attrs, T_STEP_INDEX, span.step_index)
    _set(attrs, T_PAYLOADS_REDACTED, span.payloads_redacted)

    if span.llm:
        attrs.update(_llm_attributes(span.llm))
    if span.tool:
        _set(attrs, GEN_AI_TOOL_NAME, span.tool.tool_name)
        _set(attrs, T_TOOL_HALLUCINATED, span.tool.hallucinated)
        _set(attrs, T_TOOL_SCHEMA_INVALID, span.tool.schema_validation_failed)
    if span.agent:
        _set(attrs, GEN_AI_AGENT_NAME, span.agent.agent_name)
        _set(attrs, T_AGENT_STEPS, span.agent.total_steps)
        _set(attrs, T_AGENT_LOOP, span.agent.loop_detected)
        _set(attrs, T_AGENT_SUCCESS, span.agent.task_succeeded)
        _set(attrs, T_AGENT_WALL_CLOCK, span.agent.wall_clock_ms)
        _set(attrs, T_AGENT_SUMMED, span.agent.summed_span_ms)
        _set(attrs, T_AGENT_PARALLELISM, span.agent.parallelism_ratio)
        if span.agent.termination_reason:
            attrs[T_AGENT_TERMINATION] = span.agent.termination_reason.value
    if span.timing:
        t = span.timing
        _set(attrs, T_TIMING_LLM_MS, t.llm_ms or None)
        _set(attrs, T_TIMING_TOOL_MS, t.tool_ms or None)
        _set(attrs, T_TIMING_RETRIEVAL_MS, t.retrieval_ms or None)
        _set(attrs, T_TIMING_GUARDRAIL_MS, t.guardrail_ms or None)
        _set(attrs, T_TIMING_OTHER_MS, t.other_ms or None)
        _set(attrs, T_TIMING_SUMMED_MS, t.summed_ms or None)
        _set(attrs, T_TIMING_DOMINANT, t.dominant())
        _set(attrs, T_TIMING_LLM_CALLS, t.llm_calls or None)
        _set(attrs, T_TIMING_TOOL_CALLS, t.tool_calls or None)
    if span.error:
        attrs[T_ERROR_TYPE] = span.error.error_type.value
        attrs[T_ERROR_RETRYABLE] = span.error.is_retryable
        _set(attrs, T_ERROR_STATUS, span.error.status_code)

    for score in span.scores:
        attrs[f"tracer.score.{score.name}"] = score.value

    attrs.update(span.attributes)
    return attrs


def _llm_attributes(llm) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        GEN_AI_SYSTEM: llm.request.provider,
        GEN_AI_REQUEST_MODEL: llm.request.model,
    }
    _set(attrs, GEN_AI_REQUEST_MAX_TOKENS, llm.request.max_tokens)
    # Reasoning controls. `effort` is the strongest single predictor of cost, so
    # it belongs on every LLM span you might later group by.
    _set(attrs, T_EFFORT, llm.request.effort)
    _set(attrs, T_THINKING_MODE, llm.request.thinking_mode)
    _set(attrs, T_THINKING_DISPLAY, llm.request.thinking_display)
    _set(attrs, T_TASK_BUDGET, llm.request.task_budget_tokens)
    # A dict, so the OTLP sanitizer JSON-encodes it rather than dropping it.
    _set(attrs, T_REASONING_NATIVE, llm.request.reasoning_native or None)
    _set(attrs, T_THINKING_BUDGET, llm.request.thinking_budget_tokens)

    u = llm.usage
    attrs[GEN_AI_USAGE_INPUT_TOKENS] = u.input_tokens
    attrs[GEN_AI_USAGE_OUTPUT_TOKENS] = u.output_tokens
    # The standard input_tokens key carries the provider's uncached-remainder
    # semantics, so we publish the real prompt size alongside it. A dashboard
    # built on gen_ai.usage.input_tokens alone under-reports prompt size on any
    # cached call.
    attrs[T_TOTAL_INPUT_TOKENS] = u.total_input_tokens
    attrs[T_CACHE_CREATION_TOKENS] = u.cache_creation_input_tokens
    attrs[T_CACHE_READ_TOKENS] = u.cache_read_input_tokens
    attrs[T_CACHE_HIT_RATIO] = u.cache_hit_ratio
    _set(attrs, T_THINKING_BLOCKS, llm.thinking_blocks or None)
    # _set drops None, so a provider that does not report reasoning tokens emits
    # no attribute at all rather than a misleading zero.
    _set(attrs, T_THINKING_TOKENS, u.thinking_tokens)

    if llm.cost:
        attrs[T_COST_TOTAL] = llm.cost.total
        attrs[T_COST_INPUT] = llm.cost.input_cost
        attrs[T_COST_OUTPUT] = llm.cost.output_cost
        attrs[T_COST_CACHE_WRITE] = llm.cost.cache_write_cost
        attrs[T_COST_CACHE_READ] = llm.cost.cache_read_cost

    # Streaming latency. All None on a non-streamed call, and _set drops None —
    # so a non-streamed span emits no latency attrs rather than a misleading 0.
    _set(attrs, T_TTFT_MS, llm.time_to_first_token_ms)
    _set(attrs, T_TTLT_MS, llm.time_to_last_token_ms)
    _set(attrs, T_DECODE_MS, llm.decode_ms)
    _set(attrs, T_ITL_MS, llm.inter_token_latency_ms)
    _set(attrs, T_ITL_P50_MS, llm.inter_token_latency_p50_ms)
    _set(attrs, T_ITL_P95_MS, llm.inter_token_latency_p95_ms)
    _set(attrs, T_ITL_P99_MS, llm.inter_token_latency_p99_ms)
    _set(attrs, T_JITTER_MS, llm.inter_token_jitter_ms)
    _set(attrs, T_TPOT_MS, llm.time_per_output_token_ms)
    _set(attrs, T_TPS, llm.output_tokens_per_second)
    _set(attrs, T_STREAM_DELTAS, llm.stream_delta_count)
    _set(attrs, T_RETRY_COUNT, llm.retry_count or None)

    if llm.response:
        r = llm.response
        _set(attrs, GEN_AI_RESPONSE_MODEL, r.model)
        _set(attrs, GEN_AI_RESPONSE_ID, r.request_id)
        _set(attrs, T_FELL_BACK, r.fell_back or None)
        if r.stop_reason:
            attrs[GEN_AI_RESPONSE_FINISH_REASONS] = [r.stop_reason.value]
            attrs[T_STOP_REASON] = r.stop_reason.value
            attrs[T_SILENT_FAILURE] = r.stop_reason.is_silent_failure
            if r.stop_details:
                _set(attrs, T_REFUSAL_CATEGORY, r.stop_details.get("category"))
    return attrs


def _set(attrs: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        attrs[key] = value
