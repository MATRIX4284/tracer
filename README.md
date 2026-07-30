# Tracer

An observability layer for LLM and agent stacks. Drop it into any Python LLM app
or agent framework and get a complete picture of what the system did, how well it
did it, what it cost, and how that is changing.

Works with **Anthropic, OpenAI, Gemini**, every **OpenAI-compatible** backend
(vLLM, Ollama, Groq, Together, Fireworks, OpenRouter, LM Studio), and the clouds
(**Azure OpenAI, Azure AI Foundry, Bedrock, Vertex**) — with no vendor SDK in the
dependency tree.

- **Design & metric catalog:** [`docs/observability-design.md`](docs/observability-design.md)
- **Adding a provider:** [`docs/adding-a-provider.md`](docs/adding-a-provider.md)
- **Reasoning/thinking matrix:** [`docs/reasoning-matrix.md`](docs/reasoning-matrix.md) — what each provider calls it, and where it's NA
- **Manual testing plan:** [`docs/TESTING.md`](docs/TESTING.md)

---

## Why

Classic APM assumes deterministic work, a status code that means success, and cost
proportional to time. None of that holds here, and each assumption breaks a metric
you rely on:

| Assumption | What actually happens |
|---|---|
| `200 OK` means success | A 200 can carry a **truncated** answer, a refusal, or a confidently wrong one. Failure is usually **silent** — so `stop_reason` is a first-class field. |
| `input_tokens` = prompt size | It is the **uncached remainder**. A 200k-token prompt against a warm cache reports `4000`. Charting that as prompt size is the most common cost-dashboard bug there is. |
| Cost ∝ tokens | Cache reads cost ~0.1×, writes ~1.25–2×. Ignoring the multipliers **misprices a cached agent by ~8×**. |
| Providers agree on terms | They don't. Anthropic's `input_tokens` *excludes* cached tokens; OpenAI's and Gemini's *include* them. Same word, opposite meaning. |

Tracer normalizes all of it onto one schema.

---

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e .            # core — pydantic, pyyaml, wrapt only

# provider SDKs — install only what you actually call:
.venv/bin/pip install -e ".[anthropic]"   # or [openai] (covers vLLM/Ollama/Groq/DeepSeek/Azure), [gemini]
.venv/bin/pip install -e ".[otel]"        # + OTLP exporter (Langfuse/Phoenix/Jaeger/Datadog)
.venv/bin/pip install -e ".[langchain]"   # or [crewai]

.venv/bin/pip install -e ".[all]"         # everything, one line
.venv/bin/pip install -e ".[dev]"         # everything + tests
```

The core depends on **three** packages (`pydantic`, `pyyaml`, `wrapt`). Every
provider SDK, framework, and the OTLP exporter is an optional extra — so tracing
Anthropic never drags in CrewAI.

---

## Quickstart

Three lines. No changes to your call sites.

```python
import tracer
from tracer.exporters import ConsoleExporter

tracer.init(exporters=[ConsoleExporter()])   # 1. where spans go
tracer.instrument_all()                      # 2. patch anthropic / openai / gemini
tracer.bind(user_id="u-42", tenant_id="acme")# 3. attribution for everything downstream

# ...your existing code is now traced, priced, and attributed.
```

**Run the demo** (needs no API key — the transport is stubbed):

```bash
.venv/bin/python examples/agent_demo.py
```

```
[tracer] llm    anthropic.messages.create  model=claude-opus-4-8  in=4000   out=800  cost=$0.0400  stop=end_turn
[tracer] tool   search_docs
[tracer] llm    anthropic.messages.create  model=claude-opus-4-8  in=200000 out=64   cache_hit=98%  cost=$0.1196  stop=max_tokens ⚠
[tracer] agent  research-agent
```

Read that second LLM line: it sent a **50× larger prompt** but cost only **3× more**,
because 98% was served from cache. And it came back **truncated** — `stop=max_tokens`
on an HTTP 200. Neither fact is visible to a conventional APM.

---

## Configuration

Three ways, resolved in this order (**last wins**):

1. `tracer.yaml` (or the path in `$TRACER_CONFIG`)
2. `TRACER_*` environment variables
3. arguments to `tracer.init(...)`

### A. `tracer.yaml` — the usual way

```yaml
environment: prod            # dev | staging | prod
release: 2026.07.13
git_sha: ${GIT_SHA}          # ${VAR} is expanded from the environment

exporters:                   # sinks fan out; one failing never affects another
  - type: otlp
    endpoint: https://cloud.langfuse.com/api/public/otel
    headers:
      Authorization: "Basic ${LANGFUSE_KEY}"   # secrets stay in the env, not the file
    service_name: my-agent

  - type: console            # keep a local tail alongside

batch:                       # optional; sane defaults below
  max_queue_size: 2048
  max_batch_size: 128
  flush_interval_s: 2.0
  max_retries: 2
  circuit_threshold: 5       # consecutive failures before the breaker opens
  circuit_cooldown_s: 30.0
```

Then just:

```python
import tracer
tracer.init()          # finds ./tracer.yaml
tracer.instrument_all()
```

### B. Environment variables — for containers

| Variable | Purpose |
|---|---|
| `TRACER_OTLP_ENDPOINT` | Single-var fast path. Adds an OTLP exporter. |
| `TRACER_OTLP_HEADERS` | `key=value,key2=value2` — e.g. auth. |
| `TRACER_ENVIRONMENT` | `dev` / `staging` / `prod`. Falls back to `$ENV`, then `dev`. |
| `TRACER_RELEASE` | Release tag stamped on every span. |
| `TRACER_CONFIG` | Path to a config file other than `./tracer.yaml`. |
| `TRACER_DISABLED` | `1`/`true` turns Tracer into a no-op. |
| `GIT_SHA` | Stamped on every span, for regressions. |

```bash
export TRACER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
export TRACER_ENVIRONMENT=prod
python app.py
```

### C. In code — for tests and scripts

```python
from tracer.exporters import ConsoleExporter, JSONExporter, OTLPExporter

tracer.init(
    exporters=[
        OTLPExporter(endpoint="http://localhost:4318/v1/traces"),
        JSONExporter(),      # also to stdout as JSONL
    ],
    environment="prod",
    release="2026.07.13",
)
```

### Redaction & sampling

Both are on by default with environment-aware settings. The two ideas below are
the ones worth understanding, because the obvious version of each is wrong.

#### Payload sampling ≠ span sampling

Drop 90% of spans and your cost dashboard shows 10% of your spend. So Tracer
separates two decisions that are usually conflated:

| Setting | Controls | Default |
|---|---|---|
| `span_rate` | what fraction of **traces are exported at all** | `1.0` — keep them |
| `payload_rate` | what fraction keep **prompts and completions** | `0.1` in prod |

Every span carries tokens and cost — a few integers, cheap to store. Only the
**text** is expensive and sensitive. So at a 10% payload rate you store 10% of the
prompts and **100% of the spend**: cost stays *exact*, not extrapolated.

#### Uniform sampling never shows you the rare failure

A 10% sample of a 0.5%-frequency refusal is a refusal you effectively never see.
So these are kept at **any** rate, payload included:

- errors
- **silent failures** — `max_tokens`, `refusal`, `context_window_exceeded` (a
  `200 OK` with no usable answer: the single most valuable span to have the
  payload for)
- suspected cache misses, hallucinated tools

```yaml
sampling:
  mode: probabilistic      # probabilistic | always_on | no_payloads
  payload_rate: 0.1
  span_rate: 1.0
  always_keep_silent_failures: true

redaction:
  enabled: true            # ON in every environment, dev included
  hash_suffix: true
  deny_keys: [account_number]
```

Redaction runs as the **last processor, immediately before export** — so it is
structurally impossible for an exporter to receive an unredacted payload. It
detects emails, phones, SSNs, credit cards (**Luhn-validated**, so your 16-digit
order IDs aren't destroyed as false positives), IPs, private keys, JWTs and API
keys (AWS/Anthropic/OpenAI/GitHub/Slack/bearer).

Values become `[REDACTED:EMAIL:a1b2]`. The type is kept because *"an email was
here"* is useful; the short hash is kept because it lets you see **the same value
appeared twice** — the thing you most often need when debugging a redacted trace —
without revealing what it was.

PII hits are recorded as a metric (`tracer.pii.types`, `tracer.pii.count`), so a
spike of emails on a route that should never see one is alertable — and you get
that signal without anyone ever seeing an email address.

**Redaction runs in dev too.** Skipping it locally is the obvious optimization and
the wrong one: a redaction bug would then only ever manifest in production, which
is the one place you cannot afford to find it.

For regulated environments, `mode: no_payloads` captures metrics and structure and
never any prompt text. The safest payload is the one you never captured.

### Exporters

| `type` | What it does |
|---|---|
| `console` | One readable line per span. The dev default. `verbose: true` dumps full JSON. |
| `json` | One JSON object per line — pipe into `jq`, tail to a file. |
| `otlp` | **Ships to any OpenTelemetry backend.** This is the one that matters. |

The backend is a **runtime** choice, not a build-time one. There is no vendor SDK in
the dependency tree — Langfuse, Phoenix, Tempo, Jaeger, Grafana and Datadog are all
the *same* `otlp` exporter with a different `endpoint`.

---

## Running it: three setups

### 1. Local dev — see it in your terminal

```python
tracer.init(exporters=[ConsoleExporter()])
tracer.instrument_all()
```

Nothing to run. Costs, cache hit rates and truncated responses print inline.

### 2. Local trace UI — Jaeger in one command

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest
```

```bash
export TRACER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
python app.py
```

Open **http://localhost:16686** and you get the waterfall: agent → LLM → tool →
retriever, with tokens and cost on every span.

### 3. Hosted — Langfuse / Phoenix / Datadog

```yaml
exporters:
  - type: otlp
    endpoint: https://cloud.langfuse.com/api/public/otel
    headers: { Authorization: "Basic ${LANGFUSE_KEY}" }
```

Swap the endpoint for any other OTLP backend. No code change, no new dependency.

> **Note on hosted backends.** Standard `gen_ai.*` attributes (model, tokens, finish
> reason) light up native features. Tracer's extensions — the cache-token breakdown,
> cache-aware cost, `silent_failure` — are under `tracer.*` and may render as generic
> metadata rather than driving a vendor's native cost column, since vendors compute
> cost their own way. If cost accuracy is your priority, that's the argument for a
> self-hosted backend.

---

## Instrumenting your code

### Auto — the LLM calls

`tracer.instrument_all()` patches the SDKs in place. Nothing at your call sites changes.

```python
tracer.instrument_all()                # everything installed
# or selectively:
tracer.instrument_anthropic()
tracer.instrument_openai()             # also covers vLLM/Ollama/Groq/Azure/…
tracer.instrument_gemini()
```

### Explicit — the parts that make it an *agent*

Auto-instrumentation only sees LLM calls. Your tools, your retriever and your loop are
your code, and these put them on the trace. All work on sync **and** async.

```python
@tracer.agent("research")          # opens a run_id — the unit cost & success mean
def run(question: str) -> str:
    docs = retrieve(question)
    return summarize(docs)

@tracer.tool(side_effecting=True)  # mark tools that write / send / spend
def send_email(to: str, body: str): ...

@tracer.trace("rerank", kind=tracer.SpanKind.RETRIEVER)
def retrieve(q: str): ...
```

### Attribution

```python
tracer.bind(user_id="u-42", tenant_id="acme", feature="chat")
```

Set once — every span below inherits it, so you never thread `user_id` through twelve
function signatures. It's `contextvars`-based, so concurrent agents don't contaminate
each other.

---

## Frameworks: LangChain, LangGraph, CrewAI

```bash
pip install -e ".[langchain]"    # covers LangChain AND LangGraph
pip install -e ".[crewai]"
```

```python
from tracer.integrations import TracerCallbackHandler

handler = TracerCallbackHandler()
chain.invoke(x, config={"callbacks": [handler]})     # LangChain
app.invoke(state, config={"callbacks": [handler]})   # LangGraph — same handler
```

```python
from tracer.integrations import install_crewai
install_crewai()      # once, at startup
crew.kickoff()        # now traced
```

**LangGraph needs no separate adapter** — it runs on LangChain's callback system,
so its nodes and tool calls arrive as ordinary chain/tool events.

### Who owns the LLM span (and why it matters)

Tracer's SDK patches already trace every Anthropic / OpenAI / Gemini call. If a
framework adapter *also* built an LLM span, you would get **two spans per call and
double the cost** — a bug that presents as a 2× pricing regression and is horrible
to trace back.

So the split is:

| Owns | What |
|---|---|
| **SDK patch** | the LLM span — with the **cache-token breakdown** no framework callback exposes |
| **Framework adapter** | the structure — chain, graph node, agent, task, tool, retriever |

`capture_llm="auto"` (the default) builds an LLM span from the callback **only** when
the provider's SDK isn't already patched — so calling Cohere through LangChain still
gets traced, without double-counting Anthropic. Those spans are tagged
`tracer.usage.from_framework` because their numbers are lossier.

Run `python examples/langgraph_demo.py` (no API key needed):

```
[tracer] llm    anthropic.messages.create  in=4000   out=900  cost=$0.0425  stop=end_turn
[tracer] chain  plan
[tracer] llm    anthropic.messages.create  in=200000 out=64   cache_hit=98%  cost=$0.1196  stop=max_tokens ⚠
[tracer] chain  answer
[tracer] chain  LangGraph
```

The LLM lines come from the SDK patch (real cache tokens, real cost); the `plan` /
`answer` / `LangGraph` lines come from the callback. Neither duplicates the other.

### Known limitation: threads

LangChain builds its tree from `run_id`/`parent_run_id`, so **framework spans nest
correctly even across thread pools**. But an LLM span raised by the SDK patch inside
a worker thread finds its parent via `contextvars`, which do **not** cross a plain
thread boundary — so in parallel batches or parallel CrewAI tasks it may attach at
the trace root rather than under its node.

Tokens, cost and errors stay correct. What degrades is the *shape* of the tree. I'd
rather state that than pretend it's solved.

---

## Provider support

| Backend | How | Notes |
|---|---|---|
| Anthropic | `instrument_anthropic()` | streaming + non-streaming, sync + async |
| OpenAI | `instrument_openai()` | |
| Gemini | `instrument_gemini()` | reports real reasoning tokens |
| vLLM / Ollama / TGI / LM Studio | **nothing** | OpenAI-compatible → already traced, labelled `local`, priced $0 |
| Groq / Together / Fireworks / OpenRouter / DeepSeek / Mistral | **nothing** | OpenAI-compatible, labelled by host |
| Azure OpenAI / Azure AI Foundry | **nothing** | labelled `azure` |
| Bedrock / Vertex / Claude on AWS | **nothing** | labelled `bedrock` / `vertex` — attributable, but still priced as Claude |

**Azure gotcha:** on Azure, `model=` is your *deployment name*, not a model name, so it
can't match the pricing table. The response usually carries the real model and Tracer
prefers it. When it doesn't (streaming), map it:

```python
tracer.default_table().register_model_alias("azure", "my-gpt4-prod", "gpt-4o")
```

Anything else: one adapter file — see [`docs/adding-a-provider.md`](docs/adding-a-provider.md).

---

## Pricing

Rates live in [`src/tracer/data/pricing.yaml`](src/tracer/data/pricing.yaml) as **data,
versioned by effective date** — a cost report run today over last quarter's traces uses
last quarter's rates.

To add a model, add an entry. To price an unpriced provider, fill in its block.

An unknown model **fails open**: cost comes back `None`, a warning is logged, and the
pair lands in `unknown_models` so you can alarm on it:

```python
tracer.default_table().unknown_models   # {("openai", "gpt-4o")}
```

---

## Guarantees

- **Fail-open.** A dead backend, a broken processor, or a bug in Tracer degrades into a
  log line and a dropped span — **never** an exception in your request path. A dead
  backend trips a circuit breaker instead of becoming a retry storm.
- **No added latency.** Finishing a span enqueues it; export runs on a background
  thread. A full queue **drops** rather than blocks.
- **Never changes your behaviour.** Exceptions propagate untouched. Streams are
  *observed*, never consumed — break out of a stream early and you get exactly the
  behaviour, and the bill, you'd have had without Tracer installed.

### Is Tracer itself healthy?

```python
for e in tracer.get_tracer().exporters:
    print(e.name, e.stats)   # exported, dropped_queue_full, failed_batches, circuit_open
```

---

## Tests

```bash
.venv/bin/pytest          # 256 tests
```

Instrumentation is tested against the **real SDK classes** with a swapped transport —
testing a stub would only prove the stub matches my assumptions.

---

## Status & known gaps

**Phase 3 complete:** schema, cost engine, auto-instrumentation, decorators, context
propagation, processors, exporters, PII redaction, sampling, framework adapters.
**Next:** ClickHouse backend (optional self-hosted path), online evals, drift detection.

- **OpenAI / Gemini models are unpriced.** Their cost is `None` until you add rates to
  `pricing.yaml`. I deliberately did not invent numbers I couldn't verify — a missing
  cost is recoverable, a wrong one silently corrupts every report it touches.
- **Self-hosted cost is $0.00** — honest (no per-token bill) but incomplete (GPU-hours
  aren't free). Real self-hosted cost is a utilization problem; that's Phase 6.
- **Streamed OpenAI calls report no tokens** unless you pass
  `stream_options={"include_usage": True}`. That's an OpenAI API property, not ours —
  the span is tagged `tracer.usage.unavailable` rather than reporting a confident zero.
- **Azure AI Foundry's `azure-ai-inference` SDK** (for Llama/Mistral/Phi on Foundry) is a
  different SDK and needs a tier-2 adapter. Foundry's OpenAI-compatible endpoint works
  today.
