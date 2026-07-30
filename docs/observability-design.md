# Tracer — LLM & Agent Observability Layer

**Status:** design, pre-implementation
**Goal:** a Python library that can be dropped into *any* LLM stack or agent architecture and produce a complete, queryable picture of what the system did, how well it did it, what it cost, and how that is changing over time.

---

## Part 0 — Why LLM observability is not just APM

Traditional observability assumes: deterministic units of work, a status code that tells you if it worked, and cost proportional to time. None of that holds here.

| Assumption in classic APM | What actually happens in an LLM/agent stack |
|---|---|
| Same input → same output | Non-deterministic. Two identical calls can diverge. |
| HTTP 200 means success | A 200 can carry a confidently wrong answer, a refusal, or a truncated response. **Failure is usually silent.** |
| Latency is one number | You have time-to-first-token, inter-token latency, and total — and they matter to different people. |
| Cost ≈ time × instance | Cost is per-token, varies 25× between models, and is heavily distorted by cache hits. |
| The call graph is static | The agent *decides* its own call graph at runtime. You can't know the shape in advance. |
| The unit of work is the request | The unit that matters is the **task**, which may span dozens of requests. |

Every design decision below falls out of those six rows.

---

## Part 1 — The nine kinds of observability

Think of these as layers. Most tools only do 1–3. The interesting ones are 4–9.

### 1. Structural (tracing) — *what happened, in what order*
The backbone. A tree of spans: `agent run → llm call → tool call → retrieval → sub-agent`. Parent/child causality, timing, status. Everything else hangs off this. Build on **OpenTelemetry GenAI semantic conventions** so any backend (Jaeger, Tempo, Datadog, Langfuse, Phoenix) can read it.

### 2. Operational (metrics) — *is it up, is it fast, is it erroring*
Aggregatable time series: latency percentiles, throughput, error rate by class, retry rate, concurrency, rate-limit headroom. This is RED/USE, adapted.

### 3. Payload (I/O capture) — *what was actually said*
The real prompts, completions, tool arguments, retrieved chunks. Enormously valuable for debugging, and simultaneously your biggest PII, storage, and cost problem. Needs redaction and sampling as first-class features, not bolt-ons.

### 4. Quality / semantic — *was the output any good*
The layer that has no equivalent in classic APM. Groundedness, hallucination rate, instruction adherence, format validity, LLM-as-judge scores. Runs **out-of-band** on a sample, never in the request path.

### 5. Behavioral / trajectory — *did the agent behave sanely*
Only meaningful at the level of a whole run: step count, loop detection, tool-selection accuracy, recovery-from-error, plan drift, termination reason. This is where agents actually fail, and where per-call metrics tell you nothing.

### 6. Safety / guardrail — *is anyone attacking it, is it leaking*
Prompt-injection attempts, jailbreaks, PII in input and output, secret leakage, policy violations, refusal and over-refusal rates. Note that guardrails sit in the hot path, so their own latency is a metric you must track.

### 7. Cost / FinOps — *where is the money going*
Token economics attributed down to user, tenant, feature, and — critically — **per successfully completed task**, not per API call. Cache hit rate is the single biggest lever here and deserves its own dashboard.

### 8. Retrieval / RAG — *did we give the model the right context*
Chunk relevance, retrieval recall, context utilization (how much of what you injected actually influenced the answer), citation groundedness, empty-result rate.

### 9. Drift — *is it quietly getting worse*
Prompt version changes, model version changes (including **silent provider-side updates**), input distribution shift, output distribution shift, score decay on a canary eval set. This is the layer that catches the regression nobody deployed.

A tenth cross-cutting concern: **feedback** — thumbs up/down, regenerations, user edits, downstream business outcomes. It is not a layer so much as the ground truth that lets you validate layers 4 and 5.

---

## Part 2 — The parameter catalog

Everything below is a candidate field. Not all of it is worth capturing on day one; Part 4 says what to build first.

### 2.1 Span / trace identity (every span, all types)

| Field | Notes |
|---|---|
| `trace_id`, `span_id`, `parent_span_id` | OTel-compatible |
| `span_kind` | `agent` \| `llm` \| `tool` \| `retriever` \| `embedding` \| `reranker` \| `guardrail` \| `memory` \| `chain` |
| `name`, `start_time`, `end_time`, `duration_ms` | |
| `status` | `ok` \| `error` \| `cancelled` |
| `run_id` | The top-level *task* — the unit that actually matters |
| `session_id`, `conversation_id`, `turn_index` | |
| `user_id`, `tenant_id`, `feature` | Cost + quality attribution keys |
| `environment`, `release`, `git_sha` | |
| `agent_name`, `agent_version` | |
| `prompt_template_id`, `prompt_version` | Essential for drift; see §2.9 |
| `depth`, `step_index` | Position in the agent trajectory |

### 2.2 LLM call — request

`provider`, `model_id`, `model_version`, `max_tokens`, `stop_sequences`, `streaming`, `system_prompt` (+ hash), `messages` (roles, count), `tools_offered` (names, count, schema hash), `tool_choice`, `response_format` / output schema, `effort`, `thinking_mode`, `speed`, `beta_flags`.

> **Provider caveat (Anthropic, Opus 4.7+ / Sonnet 5 / Fable 5):** `temperature`, `top_p`, `top_k` are *rejected* on current models, and `thinking.budget_tokens` is removed in favour of `thinking: {type: "adaptive"}` + `output_config.effort`. Your schema must not assume sampling params exist. Capture `effort` (`low`…`max`) instead — it is the modern equivalent knob and it is the strongest single predictor of cost per call.

### 2.3 LLM call — response

- `completion` (text and/or structured output)
- `stop_reason` — **this is your primary silent-failure detector.** Anthropic values: `end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `pause_turn`, `refusal`, `model_context_window_exceeded`. A rising `max_tokens` rate means you are truncating answers mid-thought and nobody has noticed. A rising `refusal` rate means a content or safety shift.
- `stop_details` — populated **only** when `stop_reason == "refusal"` (`category`, `explanation`); `null` otherwise. Guard before reading.
- `tool_calls_emitted` (names, ids, arg payloads), `tool_call_count`
- `request_id` — from the `request-id` response header (exposed as `response._request_id` in the Python SDK). Log this; it is what you give Anthropic to trace a failure end-to-end.
- `response_model` — the model that *actually served* the response, which is not always the one you asked for (see fallbacks, §2.13).

### 2.4 Tokens — the real field names

This is where most homegrown layers get it wrong. The Anthropic `usage` object gives you:

| Field | Meaning |
|---|---|
| `input_tokens` | **Uncached remainder only** — not total input |
| `output_tokens` | Everything generated, **including thinking tokens** |
| `cache_creation_input_tokens` | Written to cache this call (billed ~1.25× at 5-min TTL, ~2× at 1-hour) |
| `cache_read_input_tokens` | Served from cache (billed ~0.1×) |

Three consequences:

1. **Total prompt size = `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`.** If you chart `input_tokens` alone and call it "prompt size", you will report a 4K prompt for an agent that actually sent 200K. This is the single most common cost-dashboard bug.
2. **There is no `thinking_tokens` field.** Extended thinking is billed inside `output_tokens`. If you want to attribute cost to reasoning, you must derive it: count and measure the `thinking`-type content blocks yourself. Anything claiming to read a thinking-token counter off the API is fabricating it.
3. **`cache_read_input_tokens == 0` across repeated identical-prefix calls is an alarm, not a neutral fact.** It means a silent cache invalidator (a timestamp in the system prompt, unsorted JSON, a varying tool list) is costing you ~10× on every request. This deserves a first-class detector.

Derived metrics worth computing: cache hit ratio, tokens/second, output/input ratio, thinking-block count and share.

### 2.5 Latency

`time_to_first_token` (TTFT), inter-token latency p50/p95, total generation time, queue/wait time, provider time vs. network overhead, and — for agents — **wall-clock run time vs. sum of span durations** (the gap tells you how much parallelism you're actually getting).

Streaming gives you these for free if you timestamp the SSE events: `message_start` → `content_block_start` → `content_block_delta`* → `content_block_stop` → `message_delta` (carries final `stop_reason` **and** `usage`) → `message_stop`. **Note that final token usage arrives on `message_delta`, not `message_stop`** — a streaming instrumentor that only hooks the last event will report zero tokens for every streamed call.

### 2.6 Cost

Per-call: input cost, output cost, cache-write cost, cache-read cost. Rolled up: cost per run, per session, per user, per tenant, per feature, and the KPI that actually matters — **cost per successfully completed task**.

The pricing table needs to be data, not code, and versioned by date. Current Anthropic rates ($/1M tokens):

| Model | Input | Output |
|---|---|---|
| `claude-opus-4-8` | $5.00 | $25.00 |
| `claude-opus-4-7` | $5.00 | $25.00 |
| `claude-sonnet-5` | $3.00 | $15.00 |
| `claude-sonnet-4-6` | $3.00 | $15.00 |
| `claude-haiku-4-5` | $1.00 | $5.00 |
| `claude-fable-5` | $10.00 | $50.00 |

Multipliers: cache read ≈ 0.1×, cache write ≈ 1.25× (5-min TTL) or 2× (1-hour TTL), batch API ≈ 0.5×. A cost engine that ignores the cache multipliers will misprice a cached agent by an order of magnitude.

### 2.7 Errors & reliability

Classify, don't just count. Anthropic's taxonomy:

| Status | Type | Retryable |
|---|---|---|
| 400 | `invalid_request_error` | No |
| 401 | `authentication_error` | No |
| 403 | `permission_error` | No |
| 404 | `not_found_error` | No |
| 413 | `request_too_large` | No |
| 429 | `rate_limit_error` | **Yes** |
| 500 | `api_error` | **Yes** |
| 529 | `overloaded_error` | **Yes** |

Capture alongside: `retry_count`, backoff duration, whether a fallback model was used, and the `retry-after` / `x-ratelimit-*` headers (they let you chart **rate-limit headroom**, which is a leading indicator where 429 count is a lagging one).

### 2.8 Tool calls

`tool_name`, `tool_version`, arguments (raw + post-validation), schema validation failures, latency, success/failure, exception type, return payload size (bytes **and** tokens), whether truncation was applied, whether the tool is side-effecting, external API status code, approval required/granted/denied.

Agent-specific signals that only exist here:
- **Hallucinated tool name** — model called a tool not in the registry.
- **Tool-selection accuracy** — was this the right tool for the step (requires a judge or labels).
- **Argument malformation rate** — a strong signal that your tool schema is confusing.

### 2.9 Retrieval / RAG

Query (original + rewritten), embedding model + dimension, index name + version, `top_k`, filters, retrieved doc IDs with scores and ranks, reranker model and scores, chunk count, context tokens injected, retrieval latency, empty-result rate.

The two that matter most and are almost never captured:
- **Context utilization** — what fraction of the retrieved context demonstrably influenced the answer. Low utilization means you are paying for tokens that do nothing.
- **Citation groundedness** — were the answer's citations actually supported by the retrieved chunks.

### 2.10 Agent trajectory

Total steps; `max_steps` hit?; loop detection (repeated identical tool calls, repeated states); plan produced and plan revisions; sub-agents spawned and fan-out depth; handoff count; human interventions; **termination reason** (`goal_reached` \| `max_steps` \| `error` \| `timeout` \| `user_abort`); backtracking/recovery events; steps-to-success distribution.

### 2.11 Quality / evals

Judge score(s) with rubric ID, judge model, judge version. Groundedness, answer relevance, hallucination flag, coherence, JSON/schema parse success rate, instruction adherence, refusal and over-refusal rate, toxicity/bias, self-consistency across N samples (variance as a cheap uncertainty proxy), and regression vs. a pinned baseline prompt version.

**Design rule: evals run asynchronously, out of band, on a sample.** They are LLM calls themselves — they cost money and add latency. Nothing in the eval path may block a user request.

### 2.12 Safety

Prompt-injection score, jailbreak flag, PII detected (types + count, separately for input and output), secrets in payloads, policy violation category, guardrail action (`allow` \| `redact` \| `block` \| `rewrite`), guardrail latency, guardrail false-positive rate.

### 2.13 Provider-specific signals worth capturing

- **`usage.iterations`** — when server-side refusal fallbacks are enabled, this is the per-attempt billing record. Top-level `usage` covers only the attempt that produced the returned message, so a cost engine that reads only top-level `usage` will *under-report* any request that fell back.
- **`fallback` content blocks** — mark the switch point where one model declined and another took over.
- **`usage.speed`** — reports whether fast mode actually served the request.
- **`inference_geo`** — where inference physically ran (data-residency compliance evidence).
- **`container_id`** — for code-execution reuse tracking.

### 2.14 Drift

Prompt version + diff; model alias vs. pinned version; input embedding distribution shift (PSI or cosine drift vs. a baseline); output length distribution drift; token-cost-per-task drift; score drift on a canary eval set; and **silent provider-update detection** — same prompt, same params, output distribution moved.

---

## Part 3 — Golden signals

If you track only eight things, track these. Note how few of them are per-call.

1. **Task success rate** (not call success rate)
2. **Cost per *successful* task**
3. **p95 TTFT and p95 end-to-end run latency**
4. **Token split** — input / output / cache-read / cache-write, with cache hit ratio
5. **Error + retry rate, by class** (429 vs. 529 vs. 400 are three different problems)
6. **`stop_reason` distribution** — the silent-failure canary
7. **Tool failure rate + hallucinated-tool rate**
8. **Groundedness / hallucination rate on a sampled eval**

---

## Part 4 — The Python stack

### Design principles (non-negotiable)

1. **Fail-open.** Observability must never break the app. Every hook is wrapped; exporter failures are swallowed and circuit-broken. A tracing bug taking down production is the classic way these projects die.
2. **Zero added latency.** Nothing blocks the user request. Batched, background, async export. Evals and judges are strictly out-of-band.
3. **Vendor-neutral wire format.** Emit OpenTelemetry spans using the GenAI semantic conventions. This is what lets the same instrumentation feed Jaeger, Grafana Tempo, Datadog, Langfuse, or Phoenix without a rewrite — and it means you're never the only consumer of your own format.
4. **Framework-agnostic core, framework-specific adapters.** The core knows nothing about LangChain.
5. **Payload capture is opt-in and redacted by default.** Assume PII is present until proven otherwise.

### Layered architecture

```
┌──────────────────────────────────────────────────────────────┐
│  Adapters      decorators (@trace/@tool/@agent) · SDK auto-   │
│                patch (anthropic, openai, litellm) ·           │
│                LangChain/LangGraph/CrewAI callbacks           │
├──────────────────────────────────────────────────────────────┤
│  Core          Span/Trace model (pydantic) · context          │
│                propagation (contextvars, async-safe) ·        │
│                sampler · registry                             │
├──────────────────────────────────────────────────────────────┤
│  Processors    token enrichment · cost engine (versioned      │
│                pricing table) · PII redaction · cache-miss    │
│                detector · loop detector · eval trigger        │
├──────────────────────────────────────────────────────────────┤
│  Exporters     OTLP · ClickHouse · Postgres · stdout · file · │
│                Kafka   (pluggable, batched, circuit-broken)   │
├──────────────────────────────────────────────────────────────┤
│  Eval runtime  async online judges (sampled) · offline batch  │
│                replay · regression harness                    │
├──────────────────────────────────────────────────────────────┤
│  Storage       ClickHouse (spans/metrics — high cardinality)  │
│                Postgres (metadata, annotations, feedback)     │
│                object store (large payloads, by reference)    │
├──────────────────────────────────────────────────────────────┤
│  Surface       FastAPI query API · trace waterfall UI ·       │
│                cost + quality dashboards · alerting           │
└──────────────────────────────────────────────────────────────┘
```

### Concrete library choices

| Concern | Choice | Why |
|---|---|---|
| Span model & wire format | `opentelemetry-sdk` + GenAI semconv | Interop; don't invent a format |
| Schemas | `pydantic` v2 | Validation + fast serialization |
| Async-safe context | `contextvars` | Correct under asyncio and threads |
| Monkeypatching | `wrapt` | Preserves signatures; safest patching |
| Token counting fallback | Anthropic `messages.count_tokens` | **Not `tiktoken`** — it is OpenAI's tokenizer and undercounts Claude by 15–20%+ |
| Redaction | `presidio` or regex + `scrubadub` | PII detection before export |
| Span store | ClickHouse (`clickhouse-connect`) | High-cardinality, cheap columnar scans |
| Metadata / feedback | Postgres | Relational, needs transactions |
| Query API | FastAPI | |
| Dashboards | Grafana first, custom UI later | Don't build a UI before the data model is stable |

### Integration surfaces (how "any stack" actually works)

- **Explicit:** `@trace`, `@agent`, `@tool` decorators and a `with tracer.span(...)` context manager. Always works, requires code changes.
- **Auto-instrumentation:** `wrapt`-patch the provider SDKs (`anthropic`, `openai`, `litellm`). Zero code changes, covers 80% of the value.
- **Framework callbacks:** LangChain `BaseCallbackHandler`, LlamaIndex, LangGraph, CrewAI. Map their native events onto our span kinds.
- **Proxy mode (optional, later):** an OpenAI/Anthropic-compatible HTTP proxy. Catches non-Python callers and closed-source components at the cost of a network hop.

### Phased build

| Phase | Deliverable | Why this order |
|---|---|---|
| **0** | Span/trace schema, span kinds, versioned pricing table | Everything downstream depends on the data model; getting it wrong is expensive later |
| **1** | `Exporter` protocol + decorators + Anthropic/OpenAI auto-instrumentation + stdout & OTLP exporters | Smallest thing that produces a real trace — and the exporter interface must exist here (see §5.2), not be retrofitted |
| **2** | Token + cost enrichment, cache-miss detector, redaction, sampling | Turns traces into a cost story |
| **3** | Framework adapters (LangChain, LangGraph, CrewAI) | Makes "drop into any stack" true |
| **4** | *(optional / parallel)* ClickHouse exporter + query API | The self-hosted path. Behind the same interface, so it doesn't block anything |
| **5** | Online sampled evals + LLM-as-judge | The quality layer |
| **6** | Dashboards, alerting, drift detection | Makes it operable |
| **7** | Replay / regression harness | Makes it a safety net for prompt changes |

Phases 0–2 are where the differentiated value is. Most teams stop at phase 1 and wonder why their observability doesn't tell them anything useful.

---

## Part 5 — Settled decisions

### 5.1 Schema: OpenTelemetry GenAI semantic conventions

Spans are emitted as standard OTel spans using the GenAI semconv. LLM-specific fields the semconv doesn't cover (cache tokens, `stop_reason`, effort, trajectory metrics) go into namespaced custom attributes under `tracer.*`. We are never the only possible consumer of our own data.

### 5.2 Backend: user-configurable, both paths supported

The backend is **not** a build-time decision — it is a runtime config choice the user makes. Tracer ships both:

- **Path A — export to an existing platform.** Emit OTLP to Langfuse / Phoenix / Datadog / Tempo. Zero infrastructure for the user; works on day one. This is the default.
- **Path B — self-hosted.** ClickHouse span store + Postgres metadata + FastAPI query API + Grafana dashboards. For users who want full control and no vendor.

This makes the **exporter interface the most important abstraction in the codebase** and it must exist from Phase 1, not be retrofitted. Design implications:

- A single `Exporter` protocol (`export(spans) -> None`, `shutdown()`), with batching, retry, and circuit-breaking implemented once in a `BatchingExporter` wrapper that every concrete exporter composes with. Concrete exporters stay dumb.
- Multiple exporters can be active simultaneously (fan-out) — e.g. OTLP to Langfuse *and* ClickHouse, or stdout in dev alongside OTLP.
- Selection is declarative config, not code:

```yaml
# tracer.yaml
exporters:
  - type: otlp
    endpoint: https://cloud.langfuse.com/api/public/otel
    headers: { Authorization: "Basic ${LANGFUSE_KEY}" }
  - type: clickhouse          # optional second sink
    dsn: ${CLICKHOUSE_DSN}
```

Equivalent env-var and programmatic (`Tracer(exporters=[...])`) forms both resolve to the same config object. One exporter failing must never affect the others, or the app.

Consequence for the roadmap: **Phase 4 (ClickHouse backend) becomes optional/parallel rather than blocking.** Phase 1 ships OTLP + stdout, which is already useful; the self-hosted path can land on its own timeline behind the same interface.

### 5.3 Payload capture: environment-dependent

| Environment | Behaviour |
|---|---|
| `dev` / `local` | Full payload capture, no sampling. Redaction still runs (so redaction bugs surface in dev, not prod). |
| `staging` / `prod` | Sampled (configurable rate, default 10%) **and** redacted before export. |

Redaction runs in the processor pipeline *before* any exporter sees the span, so no exporter can leak an unredacted payload. Large payloads are stored by reference in an object store rather than inlined into the span.

### 5.4 Core: async-first with a sync shim

Most agent frameworks are async; `contextvars` gives us correct propagation across both. Sync callers get a thin wrapper.
