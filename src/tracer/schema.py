"""The span schema — the data model everything else in Tracer depends on.

Design notes worth knowing before you change anything here:

* ``TokenUsage.input_tokens`` mirrors the provider's field, which is the
  *uncached remainder* of the prompt, not the whole prompt. Use
  :attr:`TokenUsage.total_input_tokens` for prompt size. Getting this wrong is
  the most common cost-dashboard bug in LLM observability.

* There is no thinking-token field on the provider's usage object — extended
  thinking is billed inside ``output_tokens``. :attr:`LLMSpanData.thinking_blocks`
  and ``thinking_chars`` let you *derive* a reasoning-cost estimate, but they
  are our own measurements, not the provider's accounting.

* Sampling parameters (``temperature``/``top_p``/``top_k``) are deliberately
  absent from :class:`LLMRequest`. Current Anthropic models reject them outright;
  ``effort`` is the modern knob and the strongest single predictor of call cost.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .types import (
    CacheTTL,
    ErrorType,
    GuardrailAction,
    SpanKind,
    SpanStatus,
    StopReason,
    TerminationReason,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return uuid.uuid4().hex


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


# --------------------------------------------------------------------------
# Tokens and cost
# --------------------------------------------------------------------------


class TokenUsage(_Base):
    """Token accounting for a single LLM call.

    The four fields map 1:1 onto the provider's ``usage`` object. Everything
    else is derived, precisely so that no caller has to remember the
    relationships.
    """

    input_tokens: int = 0
    """Uncached prompt tokens ONLY. This is not the prompt size."""

    output_tokens: int = 0
    """All generated tokens, including thinking tokens."""

    cache_creation_input_tokens: int = 0
    """Prompt tokens written to cache this call. Billed above base rate."""

    cache_read_input_tokens: int = 0
    """Prompt tokens served from cache. Billed well below base rate."""

    cache_ttl: CacheTTL = CacheTTL.FIVE_MINUTES
    """Which TTL was used, which sets the cache-write multiplier."""

    thinking_tokens: int | None = None
    """Reasoning tokens, WHERE THE PROVIDER REPORTS THEM.

    Deliberately nullable, because providers genuinely differ here and the
    distinction matters:

    * **Gemini** reports ``thoughts_token_count`` — an exact count.
    * **Anthropic** reports nothing. Thinking is billed inside ``output_tokens``
      with no separate counter, so the honest value is ``None``, not ``0``.

    ``None`` means "this provider does not tell us"; ``0`` means "it told us,
    and the answer was zero". Collapsing those two into ``0`` would make an
    Anthropic call look like it did no reasoning, which is a claim we cannot
    make. Use :attr:`LLMSpanData.thinking_blocks` as the fallback signal there.

    Where reported, these tokens are a SUBSET of ``output_tokens`` — do not add
    them on top, or you will double-count both tokens and cost.
    """

    @property
    def total_input_tokens(self) -> int:
        """The actual prompt size. This is the number you want on a dashboard."""
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float:
        """Fraction of the prompt served from cache. Zero across repeated
        identical-prefix calls means a silent cache invalidator is costing you
        roughly 10x on every request."""
        total = self.total_input_tokens
        return self.cache_read_input_tokens / total if total else 0.0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Roll usage up across the calls in a run."""
        # None + None stays None (nobody reported); None + N becomes N. Summing
        # a run that mixes Anthropic and Gemini calls therefore reports the
        # reasoning tokens we actually know about, and does not silently imply
        # the Anthropic calls did none.
        if self.thinking_tokens is None and other.thinking_tokens is None:
            thinking = None
        else:
            thinking = (self.thinking_tokens or 0) + (other.thinking_tokens or 0)

        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_creation_input_tokens=(
                self.cache_creation_input_tokens + other.cache_creation_input_tokens
            ),
            cache_read_input_tokens=(
                self.cache_read_input_tokens + other.cache_read_input_tokens
            ),
            thinking_tokens=thinking,
            cache_ttl=self.cache_ttl,
        )


class Cost(_Base):
    """Cost of one call, broken out so the cache lines are visible.

    They are broken out on purpose: cache reads and writes are priced at very
    different multiples of the base rate, and collapsing them into one number
    hides the biggest cost lever you have.
    """

    input_cost: float = 0.0
    output_cost: float = 0.0
    cache_write_cost: float = 0.0
    cache_read_cost: float = 0.0
    currency: str = "USD"

    @property
    def total(self) -> float:
        return (
            self.input_cost
            + self.output_cost
            + self.cache_write_cost
            + self.cache_read_cost
        )

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            input_cost=self.input_cost + other.input_cost,
            output_cost=self.output_cost + other.output_cost,
            cache_write_cost=self.cache_write_cost + other.cache_write_cost,
            cache_read_cost=self.cache_read_cost + other.cache_read_cost,
            currency=self.currency,
        )


# --------------------------------------------------------------------------
# Per-kind payloads
# --------------------------------------------------------------------------


class LLMRequest(_Base):
    provider: str
    model: str
    max_tokens: int | None = None
    stop_sequences: list[str] = Field(default_factory=list)
    streaming: bool = False

    # --- reasoning / thinking controls ------------------------------------
    #
    # The three providers disagree on almost everything here — different names,
    # different units, and each supports a control the others simply do not have.
    # These fields are the NORMALIZED view; `NA` in the table means the provider
    # has no such concept, so the field stays None rather than being faked.
    #
    # | concept          | Anthropic (opus-4-8)   | OpenAI            | Gemini            |
    # |------------------|------------------------|-------------------|-------------------|
    # | depth knob       | output_config.effort   | reasoning_effort  | thinking_level    |
    # |                  | low..max (5 levels)    | low/med/high      | MINIMAL..HIGH     |
    # | token budget     | NA (removed on 4.7+;   | NA                | thinking_budget   |
    # |                  | budget_tokens pre-4.7) |                   | (0=off, -1=auto)  |
    # | agentic-loop cap | task_budget (beta)     | NA                | NA                |
    # | reasoning tokens | NA (billed inside      | reasoning_tokens  | thoughts_token_   |
    # |   reported?      | output_tokens)         |                   | count             |
    # | show reasoning   | thinking.display       | NA (chat API)     | include_thoughts  |
    #
    # Read that table before "adding a thinking budget": on current Anthropic
    # models there ISN'T one — sending budget_tokens returns a 400.

    effort: str | None = None
    """Depth/cost knob, **namespaced by provider**: ``"<provider>:<value>"``.

        anthropic:xhigh    openai:high    google:HIGH

    One canonical FIELD (so there is one column to query) with a NAMESPACED VALUE
    (so the incomparable scales cannot silently merge).

    That prefix is load-bearing. The scales are not the same size:

    | provider  | native term        | scale                              |
    |-----------|--------------------|------------------------------------|
    | Anthropic | `output_config.effort` | low, medium, high, xhigh, max  (5) |
    | OpenAI    | `reasoning_effort`     | low, medium, high              (3) |
    | Gemini    | `thinking_level`       | MINIMAL, LOW, MEDIUM, HIGH     (4) |

    So a bare ``"high"`` means **OpenAI's maximum** but only **Anthropic's
    mid-range**. Store the bare value and `GROUP BY effort` quietly averages those
    together — a chart that looks fine and means nothing. Prefixed, they land in
    separate buckets and the mistake becomes impossible rather than merely
    documented.

    Use :attr:`effort_value` for the bare value, or `reasoning_native` for the
    provider's own parameter name.
    """

    thinking_mode: str | None = None
    """adaptive | disabled | enabled | dynamic.

    On Anthropic, `enabled` only appears pre-4.7; current models are `adaptive`
    or nothing — and **nothing means thinking was OFF**, since omitting the
    parameter does not default it on. That is the first thing to check when
    someone asks why quality dropped."""

    thinking_display: str | None = None
    """Was the reasoning meant to be visible?

    * **Anthropic**: `thinking.display` — omitted | summarized. Defaults to
      `omitted` on Opus 4.8/4.7, so blocks stream with EMPTY text. If a product
      renders reasoning and shows nothing, look here first.
    * **Gemini**: `thinking_config.include_thoughts` (bool → summarized/omitted)
    * **OpenAI**: **NA** on chat completions.
    """

    thinking_budget_tokens: int | None = None
    """A ceiling on REASONING tokens for a single response. Cross-provider:

    * **Gemini**: `thinking_config.thinking_budget` — current and supported.
      `0` disables thinking; `-1` means automatic.
    * **Anthropic**: `thinking.budget_tokens` — **LEGACY, pre-4.7 only.** Removed
      on Opus 4.7/4.8, where sending it returns a **400**. Captured anyway,
      because seeing it on a span against a current model instantly explains a
      400 nobody else can account for.
    * **OpenAI**: **NA** — no token-budget concept; use `reasoning_effort`.

    Do not read `None` on Anthropic as "no reasoning budget was set" — on current
    models the concept does not exist. `effort` is the knob."""

    reasoning_native: dict[str, Any] = Field(default_factory=dict)
    """The provider's OWN term and value, exactly as sent.

    The fields above are canonical, so a dashboard can group across providers.
    This keeps the native vocabulary alongside them, so a span still answers
    "what did I literally send?" — e.g.::

        {"reasoning_effort": "high"}                 # OpenAI
        {"output_config.effort": "xhigh"}            # Anthropic
        {"thinking_config.thinking_budget": 8192}    # Gemini
        {"chat_template_kwargs.enable_thinking": True}  # Qwen3 on vLLM

    Canonical for aggregation, native for debugging. Normalizing away the native
    term entirely would make a span useless for reproducing the call."""

    task_budget_tokens: int | None = None
    """**Anthropic only** (beta `task-budgets-2026-03-13`, min 20,000). NA on
    OpenAI and Gemini.

    A different thing from every other budget here: a ceiling for a whole AGENTIC
    LOOP that the model is AWARE of and paces itself against — not a per-response
    cap, and not reasoning-specific. Distinct from `max_tokens`, which is enforced
    and which the model cannot see.

    A run that keeps landing near its task budget is being constrained; one that
    uses 10% of it has a budget that does nothing."""

    speed: str | None = None  # standard | fast

    system_prompt: str | None = None
    system_prompt_hash: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)

    tools_offered: list[str] = Field(default_factory=list)
    tool_choice: str | None = None
    tools_schema_hash: str | None = None
    """Changes here invalidate the entire prompt cache — worth watching."""

    response_format: dict[str, Any] | None = None
    beta_flags: list[str] = Field(default_factory=list)

    @property
    def effort_value(self) -> str | None:
        """The bare effort, with the provider prefix stripped.

        Use this when you already know the provider — e.g. filtering one
        provider's traffic. Use :attr:`effort` when grouping across providers,
        where the prefix is what stops the scales merging.
        """
        if not self.effort:
            return None
        return self.effort.split(":", 1)[1] if ":" in self.effort else self.effort

    @property
    def effort_provider(self) -> str | None:
        """Whose scale :attr:`effort_value` is measured on."""
        if not self.effort or ":" not in self.effort:
            return None
        return self.effort.split(":", 1)[0]


def namespace_effort(provider: str, value: Any) -> str | None:
    """Build the namespaced effort value: ``"<provider>:<value>"``.

    One helper so all three instrumentors agree on the format. A provider that
    invented its own prefix would defeat the point.
    """
    if value is None:
        return None
    value = getattr(value, "name", value)  # tolerate enums (Gemini's ThinkingLevel)
    # Strip any cloud suffix: bedrock/vertex/foundry all serve Anthropic's scale,
    # so they must land in the SAME bucket as anthropic — the scale belongs to the
    # model vendor, not to whoever is hosting it.
    base = _EFFORT_SCALE_OWNER.get(provider, provider)
    return f"{base}:{value}"


# Which vendor's effort SCALE a provider is actually using. Bedrock-hosted Claude
# uses Anthropic's 5-level scale, so grouping it separately from direct Anthropic
# would fragment the very comparison the prefix exists to enable.
_EFFORT_SCALE_OWNER = {
    "bedrock": "anthropic",
    "vertex": "anthropic",
    "foundry": "anthropic",
    "aws": "anthropic",
    "azure": "openai",
    "gemini": "google",
}


class LLMResponse(_Base):
    model: str | None = None
    """The model that ACTUALLY served this. Not always the one requested —
    server-side fallbacks can silently swap it."""

    completion: str | None = None
    structured_output: dict[str, Any] | None = None

    stop_reason: StopReason | None = None
    stop_details: dict[str, Any] | None = None
    """Populated only when stop_reason is REFUSAL. Null otherwise — guard it."""

    tool_calls: list[dict[str, Any]] = Field(default_factory=list)

    request_id: str | None = None
    """Provider-side request id. Log it; it is what you hand the provider to
    trace a failure end to end."""

    inference_geo: str | None = None
    fell_back: bool = False
    """True when a fallback model served the response. When set, top-level
    usage under-reports the true cost — see iterations."""

    iterations: list[dict[str, Any]] = Field(default_factory=list)
    """Per-attempt billing records when fallbacks fired."""


class LLMSpanData(_Base):
    request: LLMRequest
    response: LLMResponse | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost: Cost | None = None

    # --- latency (streaming only; None on non-streamed calls) -------------
    # See tracer/latency.py for how each is measured and what it is for.

    time_to_first_token_ms: float | None = None
    """TTFT — "is it alive yet?". NOTE: this is queue wait + prefill + first
    decode. Those cannot be separated from outside the server; anyone reporting a
    clean client-side "prefill latency" is guessing."""

    time_to_last_token_ms: float | None = None
    """TTLT — the full wait for a complete answer."""

    decode_ms: float | None = None
    """TTLT − TTFT: the generation phase with the initial wait removed."""

    inter_token_latency_ms: float | None = None
    """ITL/TBT mean — how smooth the stream feels. Measured between *deltas*,
    which approximate but do not exactly equal tokens."""

    inter_token_latency_p50_ms: float | None = None
    """The TYPICAL gap. mean >> p50 means a few stalls are dragging the average
    and the median token is actually fine."""

    inter_token_latency_p95_ms: float | None = None
    """The tail gap. A good mean with a bad p95 is a stream that visibly hitches."""

    inter_token_latency_p99_ms: float | None = None
    """The worst gaps WITHIN this response. Meaningful only on a long one — with
    4 gaps, p95 == p99 == max. `stream_delta_count` tells you which case you have.

    NOTE this is a within-call percentile over inter-token gaps. The cross-call
    "p99 TTFT across all requests" is your backend's job — we emit exact per-call
    values so it can slice them by user/tenant/model. See tracer/latency.py."""

    inter_token_jitter_ms: float | None = None
    """Std-dev of the inter-token gaps — "fast" vs "smooth". Two streams can share
    a TPS while one arrives evenly and the other stutters."""

    time_per_output_token_ms: float | None = None
    """TPOT — steady-state decode, first token excluded. Computed from the
    provider's authoritative output_tokens, so exact rather than estimated."""

    output_tokens_per_second: float | None = None
    """TPS — the headline "how fast does it type" number, over the decode phase."""

    stream_delta_count: int | None = None
    """How many deltas we saw. Kept so you can tell how much data the ITL and
    jitter estimates are based on — 3 deltas is not a distribution."""

    thinking_blocks: int = 0
    """Count of thinking content blocks. Our measurement, not the provider's —
    there is no thinking-token counter on the API."""

    thinking_chars: int = 0

    retry_count: int = 0
    rate_limit_remaining: int | None = None
    """Headroom, from the provider's rate-limit headers. A leading indicator
    where 429 count is a lagging one."""


class ToolSpanData(_Base):
    tool_name: str
    tool_version: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    result_bytes: int | None = None
    result_tokens: int | None = None
    truncated: bool = False

    side_effecting: bool = False
    approval_required: bool = False
    approval_granted: bool | None = None

    schema_validation_failed: bool = False
    hallucinated: bool = False
    """The model called a tool that is not in the registry."""

    external_status_code: int | None = None


class RetrievalSpanData(_Base):
    query: str | None = None
    rewritten_query: str | None = None
    embedding_model: str | None = None
    index_name: str | None = None
    index_version: str | None = None
    top_k: int | None = None
    filters: dict[str, Any] = Field(default_factory=dict)

    document_ids: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    reranker_model: str | None = None

    chunk_count: int = 0
    context_tokens: int = 0

    context_utilization: float | None = None
    """Fraction of retrieved context that demonstrably influenced the answer.
    Low utilization means you are paying for tokens that do nothing."""

    citation_groundedness: float | None = None


class SubtreeTiming(_Base):
    """Where the time in this span's subtree actually went.

    Attaches to any span with children — an agent run (time-to-final-answer) or a
    single chain/graph node (turn latency). It answers the question every "the
    agent is slow" investigation starts with: **was it the model, or a tool?**

    Usually it is a tool, and per-call metrics cannot tell you that: an LLM span
    and a tool span each look fine on their own while the *run* takes 40 seconds.
    """

    llm_ms: float = 0.0
    """Total time inside model inference, anywhere in the subtree."""

    tool_ms: float = 0.0
    """Total time inside tool execution. The usual culprit."""

    retrieval_ms: float = 0.0
    embedding_ms: float = 0.0
    guardrail_ms: float = 0.0
    """Guardrails sit in the hot path, so their own latency is a real cost."""

    other_ms: float = 0.0
    """Chains, graph nodes, sub-agents — orchestration overhead."""

    summed_ms: float = 0.0
    """Sum of every descendant's duration."""

    child_count: int = 0
    llm_calls: int = 0
    tool_calls: int = 0

    @property
    def parallelism_ratio(self) -> float | None:
        """``summed_ms / wall_clock_ms``, set by the processor that knows both.

        Computed there rather than here because this model doesn't know its own
        span's duration. See :attr:`AgentSpanData.parallelism_ratio`.
        """
        return None

    def dominant(self) -> str | None:
        """Which category ate the most time. The one-word answer to "why slow?"."""
        buckets = {
            "llm": self.llm_ms,
            "tool": self.tool_ms,
            "retrieval": self.retrieval_ms,
            "embedding": self.embedding_ms,
            "guardrail": self.guardrail_ms,
            "other": self.other_ms,
        }
        top = max(buckets, key=lambda k: buckets[k])
        return top if buckets[top] > 0 else None


class AgentSpanData(_Base):
    agent_name: str
    agent_version: str | None = None

    total_steps: int = 0
    max_steps: int | None = None
    max_steps_reached: bool = False

    termination_reason: TerminationReason | None = None
    task_succeeded: bool | None = None
    """The ground truth for 'task success rate' — the metric that matters."""

    failed_step: str | None = None
    """When the run failed, the name of the step whose exception propagated out —
    the ORIGINATING failure (deepest span on the unwind path), not an intermediate
    re-raise. ``None`` when the run succeeded, or when the agent body raised
    directly with no sub-step to blame. This is what makes 'which step fails runs
    most' a one-hop ``GROUP BY`` instead of a walk down every trace tree."""

    failed_step_kind: str | None = None
    """The kind of :attr:`failed_step` (``tool`` / ``llm`` / ``retriever`` /
    ``chain`` …), so a failure can be attributed to *tools vs. the model* without
    joining back to the child span."""

    loop_detected: bool = False
    repeated_tool_calls: int = 0
    subagents_spawned: int = 0
    handoffs: int = 0
    human_interventions: int = 0
    recovery_events: int = 0

    wall_clock_ms: float | None = None
    """**Time-to-final-answer** — what a user of an agent actually experiences.
    Not the sum of the LLM calls: it includes tools, retrieval and orchestration."""

    summed_span_ms: float | None = None
    """Sum of every descendant's duration. Compare with wall_clock_ms:
    summed > wall_clock means work ran in PARALLEL; summed ≈ wall_clock means it
    was all sequential and there is headroom on the table."""

    parallelism_ratio: float | None = None
    """``summed_span_ms / wall_clock_ms``. 1.0 = fully sequential. 3.0 = you got
    ~3x concurrency. Below 1.0 means real time went somewhere no span covered —
    orchestration overhead, or a gap in your instrumentation."""


class GuardrailSpanData(_Base):
    guardrail_name: str
    action: GuardrailAction = GuardrailAction.ALLOW
    injection_score: float | None = None
    jailbreak_detected: bool = False
    pii_types: list[str] = Field(default_factory=list)
    pii_count: int = 0
    policy_violation: str | None = None


class ErrorInfo(_Base):
    error_type: ErrorType = ErrorType.UNKNOWN
    status_code: int | None = None
    message: str | None = None
    provider_code: str | None = None
    stack_trace: str | None = None
    retry_count: int = 0
    retry_after_s: float | None = None
    fallback_model_used: str | None = None

    @property
    def is_retryable(self) -> bool:
        return self.error_type.is_retryable


class EvalScore(_Base):
    """A quality judgement. Always produced out of band, on a sample — an eval
    is itself an LLM call and must never sit in the request path."""

    name: str
    value: float
    rubric_id: str | None = None
    judge_model: str | None = None
    judge_version: str | None = None
    explanation: str | None = None
    scored_at: datetime = Field(default_factory=_now)


# --------------------------------------------------------------------------
# The span
# --------------------------------------------------------------------------


class Span(_Base):
    """One unit of work. Spans form a tree per trace; the tree per ``run_id``
    is the agent trajectory."""

    # Identity
    trace_id: str = Field(default_factory=_new_id)
    span_id: str = Field(default_factory=_new_id)
    parent_span_id: str | None = None

    kind: SpanKind
    name: str

    # Timing
    start_time: datetime = Field(default_factory=_now)
    end_time: datetime | None = None
    status: SpanStatus = SpanStatus.OK

    # Attribution — the keys every rollup groups by
    run_id: str | None = None
    """The top-level task. Cost and success are only meaningful per run."""

    session_id: str | None = None
    conversation_id: str | None = None
    turn_index: int | None = None
    user_id: str | None = None
    tenant_id: str | None = None
    feature: str | None = None

    # Deployment
    environment: str = "dev"
    release: str | None = None
    git_sha: str | None = None

    # Prompt versioning — the drift layer depends entirely on these
    prompt_template_id: str | None = None
    prompt_version: str | None = None

    # Position in the trajectory
    depth: int = 0
    step_index: int | None = None

    # Kind-specific payload (exactly one is set, matching `kind`)
    llm: LLMSpanData | None = None
    tool: ToolSpanData | None = None
    retrieval: RetrievalSpanData | None = None
    agent: AgentSpanData | None = None
    guardrail: GuardrailSpanData | None = None

    timing: SubtreeTiming | None = None
    """Where the time in this span's subtree went — model vs tools vs retrieval.

    Set on any span that has children, so it serves both agent-level
    time-to-final-answer AND per-turn latency (a LangGraph node is a chain span;
    its timing block is that turn's breakdown)."""

    error: ErrorInfo | None = None
    scores: list[EvalScore] = Field(default_factory=list)

    attributes: dict[str, Any] = Field(default_factory=dict)
    """Escape hatch for anything the schema does not model."""

    payloads_redacted: bool = False
    """Set by the redaction processor. An exporter seeing False in a non-dev
    environment is a bug — redaction runs before any exporter sees the span."""

    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time).total_seconds() * 1000

    def finish(self, status: SpanStatus = SpanStatus.OK) -> "Span":
        self.end_time = _now()
        self.status = status
        return self
