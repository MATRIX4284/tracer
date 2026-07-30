# Tracer — Sales Pitch

**An observability layer for LLM and agent stacks.** Drop it into any Python LLM
application and get a complete, correct picture of what the system did, how well
it did it, what it cost, and how that is changing — across every provider,
framework, and cloud you use, feeding whatever backend you already own.

---

## The one-line pitch

> Correct cost accounting and silent-failure detection, across every provider and
> framework you use, feeding whatever backend you already own — fail-open by
> design, so a bug in the observability layer never breaks your app.

## The wedge (lead every demo with this)

**Run it against the customer's real traffic and show them their cost number is
wrong.** It's concrete, it's money, and it's the one claim they can verify in
minutes and cannot argue with. Everything else is reinforcement.

---

## The 5 USPs

### 1. Correct cost accounting — the competitors are wrong in ways nobody notices

This is the strongest differentiator.

- Providers report `input_tokens` as the **uncached remainder**, not the prompt
  size. A 200k-token prompt against a warm cache reports `4,000`.
- Cache reads cost **~0.1×** the base rate; cache writes **~1.25–2×**.
- A tool that charts the raw field, or ignores the cache multipliers, **misprices
  a cached agent by ~8×** — and always in the same direction, so nobody notices.

This is not theoretical. Switching our own examples to Azure AI Foundry surfaced a
bug where the engine overcharged cloud-hosted calls **5×** (it billed cache reads
at the full input rate) — caught, fixed, and pinned with a regression test.

**Pitch:** *"Your current dashboard is probably wrong about cost, and you can't
tell, because it's wrong in the same direction every time. We'll show you the gap
on your own traffic in ten minutes."*

### 2. Silent-failure detection — the failure mode every APM misses

A `200 OK` can carry a truncated answer, a refusal, or a confidently wrong one.

- `stop_reason` is a **first-class field**, not a buried attribute
  (`max_tokens` / `refusal` / `context_window_exceeded` = a 200 with no usable
  answer).
- Silent failures are **always kept**, even at a 1% payload sample — a uniform
  sample of a rare failure is a failure you never see.
- The demo **finds** them by querying the trace, rather than asserting them.

Every HTTP-level monitor calls a truncated answer a success. The user got half a
sentence. This is the metric that catches the regression before the customer
complains.

### 2b. The full latency picture — including the two metrics that explain complaints

Cost is one half of "is this good?"; **latency is the half users actually feel.**
Tracer captures the complete streaming picture per call, and — because it sits
in-process rather than behind a proxy — it measures what the user experienced, not
what a middlebox saw.

**Captured today, on every streamed call:**

| Metric | What it answers |
|---|---|
| **TTFT** — time to first token | *"Is it alive yet?"* The initial wait users feel |
| **TTLT** — time to last token | The full wait for a complete answer |
| **ITL / TBT** — inter-token latency | How **smooth** the stream feels |
| **ITL p95** | The tail gap — where the visible hitches live |
| **Jitter** — std-dev of gaps | **"Fast" vs "smooth"** — see below |
| **TPOT** — time per output token | Steady-state decode, first token excluded |
| **TPS** — output tokens/sec | The headline "how fast does it type" number |
| **decode_ms** | TTLT − TTFT: the generation phase alone |

The identity ties them together and is checkable on any span:
`TTLT ≈ TTFT + (output_tokens × TPOT)`.

**Jitter is the differentiator.** Two streams can post an identical TPS while one
arrives evenly and the other lurches. Only variance tells them apart — and only the
stuttering one generates complaints. Almost nothing else reports it. Same for
**ITL p95**: a good mean with a bad p95 is a stream that visibly hitches, and
averages hide exactly the thing users escalate.

**Agent-level latency**, which is what a user of an agent actually experiences:

- **Turn latency** — one agent step including its tool calls (span duration).
- **Time-to-final-answer** — wall-clock across the whole multi-step loop
  (`agent.wall_clock_ms`).
- **Tool round-trip vs. model inference**, separated — because "the agent is slow"
  is usually a tool, not the model, and the span tree shows which.

**Percentiles (p50/p95/p99) are the backend's job, correctly.** Tracer emits exact
per-call values; your backend aggregates. That is the right split — pre-aggregating
in the client would destroy the ability to slice by user, tenant, or model later.

**What we deliberately do NOT claim** (this is the honesty point in miniature):

- **Queue time cannot be separated from prefill client-side.** TTFT = queue wait +
  prefill + first decode, and from outside the server there is no way to split
  them. Anyone reporting a clean client-side "prefill latency" is guessing. We
  report TTFT as the composite it actually is, and say so in the field docs.
- **ITL is measured between *deltas*, not tokens** — an accurate model of felt
  smoothness, an approximation of true per-token gaps. So TPOT and TPS are computed
  from the provider's **authoritative** `output_tokens` instead, and are exact.
  Each metric uses the best data available for the question it answers, and
  `stream_delta_count` ships alongside so you can see how much data a jitter
  estimate rests on.
- **Aggregate server throughput, RPS, and cold-start** are server/infra metrics, not
  visible from a client-side library. We don't pretend otherwise.

> **This section exists because we found our own bug.** `inter_token_latency_ms` was
> *declared on the schema for two phases and never once populated* — a dashboard
> would have shown `null` forever, or someone would have built an alert on a field
> that is always empty. Auditing it before writing this page turned a dead field
> into a working metric, with tests asserting each one is *actually computed*.

### 3. No vendor lock-in, at either end

- **OTel-native wire format:** the same instrumentation feeds Langfuse *or*
  Phoenix *or* Datadog *or* Tempo *or* self-hosted ClickHouse — a runtime config
  choice, not a rebuild.
- **No vendor SDK in the dependency tree.**

The competitors are mostly *destinations* trying to own your data. Tracer is a
*layer* that works with whatever destination the customer already bought. This
flips the usual objection ("we already use Datadog") into a reason to adopt.

### 4. Provider-, cloud-, and framework-neutral — one layer for a mixed stack

- **Providers:** Anthropic, OpenAI, Gemini, and every OpenAI-compatible backend
  (vLLM, Ollama, Groq, Together, Fireworks, OpenRouter, LM Studio).
- **Clouds:** Azure OpenAI, Azure AI Foundry, Amazon Bedrock, Google Vertex —
  attributed by platform, but still priced correctly as the underlying model.
- **Frameworks:** LangChain, LangGraph, CrewAI, and plain hand-rolled agent loops.

Critically, it **normalizes** across them. OpenAI's `prompt_tokens` *includes*
cached tokens; Anthropic's `input_tokens` *excludes* them — same word, opposite
meaning. Tracer reconciles them so a cross-provider dashboard compares like with
like. Most tools are strong on one provider and weak everywhere else.

### 5. Safe payload capture — by construction, not by hope

- Redaction is the **last processor before export**, so it is *structurally
  impossible* for an exporter to receive an unredacted payload.
- It **runs in dev too** — a redaction bug can't hide until production.
- Credit cards are **Luhn-validated**, so your 16-digit order IDs and invoice
  numbers survive as data instead of being destroyed as false positives.
- **Payload sampling is separate from span sampling** — store 10% of prompts while
  keeping **100% of the cost**.

For a regulated customer (finance, healthcare), *"we can't turn on payload capture
because of PII"* is the exact blocker this removes.

---

## The differentiator underneath all five: honest output

Every USP above is really one principle applied five ways — **Tracer refuses to
print a confident wrong number.** That is the property that separates an
observability tool you can act on from one that quietly misleads you.

Concretely, "honest output" means:

- **It reports the real prompt size, not the provider's misleading field.** The
  number on the dashboard is the number that actually happened.
- **It refuses to guess a cost it cannot verify.** An unknown model returns
  `None` and lands in `unknown_models` as a metric — never a fabricated dollar
  figure. A missing cost is recoverable; a wrong one silently corrupts every
  report it touches.
- **A `200 OK` with a truncated answer is reported as a silent failure,** not as
  success. The tool tells you the uncomfortable truth your APM hides.
- **Self-hosted inference is priced at `$0.00` — honestly labelled as incomplete,
  not disguised as free.** The docs say plainly that GPU-hours are the real cost
  and this engine can't model them, rather than inventing a per-token rate.
- **The examples compute every figure from the real spans** — nothing is
  hardcoded. Change an input and every number in the output changes with it. An
  observability demo with faked output would be a poor advertisement for the idea.
- **Known limitations are shown in the data, not buried in a footnote.** The
  CrewAI threading caveat, for instance, is *detected and printed* by the example
  itself: "2 of 2 llm spans sit at depth 0 — here it is in the data rather than in
  a footnote."
- **It refuses to report a metric it cannot honestly measure.** Client-side, queue
  time cannot be separated from prefill — so TTFT is reported as the composite it
  actually is, rather than inventing a "prefill latency" breakdown. Inter-token
  latency is labelled as measured between *deltas*, while throughput uses the
  provider's authoritative token counts. Each number says what it really is.

**Why this is better:** an observability tool exists to be trusted. The moment it
prints one confident wrong number — a mispriced cached call, a truncated answer
marked "success", a fabricated cost for an unknown model — you stop being able to
trust *any* of its numbers, and the whole tool is worthless. A tool that says "I
don't know" when it doesn't know, and "this looks wrong" when it does, is one you
can actually build decisions on. Honest output isn't a feature; it's the entire
point of the category, and it's the thing most tools quietly get wrong.

---

## Current flaws (state these plainly — honesty is the brand)

Leading with these builds more trust than hiding them, and every one is narrow.

### Maturity

- **It's young.** 184 tests and a clean design, but it has not run a year in
  someone's production. The competitors have polished UIs and years of hardening.
  Tracer is the **engine**; the self-hosted UI and dashboards are still roadmap.

### Missing capability

- **No quality / eval layer yet.** LLM-as-judge scoring, groundedness, and
  hallucination detection are designed (Phase 5) but not built. If a customer's #1
  need is judge scoring *today*, it isn't ready.
- **No drift detection yet.** Prompt/model-version drift and score decay on a
  canary set are Phase 6, not shipped.
- **Self-hosted backend is partial.** The OTLP path (export to an existing
  platform) is complete; the self-hosted ClickHouse store + query API + dashboards
  are roadmap.

### What we found by auditing ourselves

- **Three declared-but-dead schema fields** (`inter_token_latency_ms`,
  `wall_clock_ms`, `summed_span_ms`) survived two phases without ever being
  populated — a dashboard would have shown `null` forever. Found while writing this
  page, because the claim had to be verified before it could be printed. Two are now
  implemented with tests asserting they are *actually computed*; the third
  (`summed_span_ms`) needs child aggregation and is honestly left to the backend
  rather than faked.
- **A 5× cloud mispricing bug** (cache multipliers not normalized for
  Foundry/Bedrock/Vertex) — found by switching the examples to Azure AI Foundry.
- **Prompt payloads were never captured at all**, which made "no PII leaked"
  vacuously true — found while building the redaction example.

Each of these is a bug the honesty discipline *caught*, not a bug it prevented.
That is the argument for the discipline: the same audit applied to a competitor's
cost column is the demo.

### Known technical limitations (documented, not hidden)

- **Cross-thread span nesting degrades.** Framework spans nest correctly across
  threads (explicit `run_id` tree), but an LLM span raised by the SDK patch inside
  a worker thread finds its parent via `contextvars`, which don't cross a plain
  thread boundary. In parallel batches / parallel CrewAI tasks it may attach at the
  trace root. **Tokens, cost, and errors stay correct — only the shape of the tree
  degrades.**
- **CrewAI via `azure-ai-inference` loses LLM spans.** CrewAI's `azure/...`
  provider routes through a different SDK that Tracer doesn't yet instrument. You
  keep the crew/task/tool structure but lose tokens and cost for those calls.
  Workarounds (Anthropic SDK path, or Foundry's OpenAI-compatible endpoint) are
  fully traced.
- **OpenAI / Gemini models ship unpriced.** Their cost returns `None` until rates
  are added to `pricing.yaml` — a deliberate choice not to ship numbers we
  couldn't verify. A two-minute fix per provider, but not done out of the box.
- **Streamed OpenAI calls report no tokens** unless the caller passes
  `stream_options={"include_usage": True}` — an OpenAI API property, not ours. The
  span is tagged `tracer.usage.unavailable` rather than reporting a confident zero.

---

## Competitive framing

| Competitor | The weakness Tracer exploits |
|---|---|
| **Langfuse / Phoenix** | Great UIs, but they're *destinations* — cost is computed from raw provider fields (cache-blind), and you adopt *their* backend. Tracer feeds them **and fixes the numbers**. |
| **Datadog / traditional APM** | Blind to `stop_reason`, token economics, and agent trajectory. A green dashboard over a truncated answer. |
| **LangSmith** | Excellent for LangChain, weak/absent for a mixed provider + cloud + framework stack. Tracer is neutral. |
| **Helicone** | Proxy-based — a network hop, and it only sees what flows through the proxy. Tracer patches in-process: zero added latency, and it sees the **real cache tokens**. |

---

## Who buys this, and why now

- **Teams running agents in production** — they feel silent failures and runaway
  cost first, and no APM helps.
- **Mixed-stack shops** — Claude on Bedrock *and* a self-hosted Llama *and* a
  LangGraph agent, wanting one consistent view.
- **Already invested in a backend** (Datadog, Grafana, Langfuse) and unwilling to
  rip it out — Tracer feeds it rather than replacing it.
- **Regulated industries** blocked on payload capture by PII rules — redaction by
  construction removes the blocker.
