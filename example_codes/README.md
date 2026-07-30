# Runnable examples

All examples access the model through **Azure AI Foundry**
(`anthropic.AnthropicFoundry`).

**They run with no API key.** With no credentials set, the HTTP transport is
stubbed (`_stub.py`) — only the network call is faked. The real `AnthropicFoundry`
client, the real `Messages.create` code path, Tracer's patching, the span tree, the
cost engine, redaction and sampling all run exactly as in production.

```bash
pip install -e ".[dev]"          # from the repo root
cd example_codes
python 01_llm_basic.py
```

### Running them live against your Foundry deployment

```bash
export AZURE_FOUNDRY_RESOURCE=my-resource     # <this>.services.ai.azure.com
export AZURE_FOUNDRY_API_KEY=...
export AZURE_FOUNDRY_MODEL=claude-opus-4-8    # optional
python 01_llm_basic.py
```

### Why Foundry needs no extra Tracer setup

`AnthropicFoundry` subclasses the same `Messages` resource that `instrument_all()`
patches, so it is traced the moment you call it. Two things Tracer does here that
are easy to get wrong:

- **Attribution.** Spans are labelled `provider="foundry"` — the span name is
  `foundry.messages.create`, not `anthropic.messages.create`. If everything were
  labelled "anthropic" you could not answer *"what are we spending on Foundry?"*:
  the spend is real, but invisible as a category.
- **Pricing.** It is still Claude, so it still prices as Claude. `provider_aliases`
  in `pricing.yaml` maps `foundry` → `anthropic` for rate lookup. Accurate
  attribution *and* correct pricing, with no duplicate rate table.

> **This is not hypothetical.** Switching these examples to Foundry surfaced a real
> bug: the cost engine normalized the provider for the *rate* lookup but not for the
> *cache multipliers*, so every cloud-hosted call silently billed cache reads at the
> full input rate — a **5× overcharge** on a heavily-cached call. It priced correctly
> on the direct API and wrongly on every cloud. Fixed, with a regression test.

| # | Script | Shows |
|---|---|---|
| 1 | [`01_llm_basic.py`](01_llm_basic.py) | Plain LLM calls. Cache-aware cost, and the silent-failure detector. |
| 2 | [`02_pii_redaction.py`](02_pii_redaction.py) | **PII redaction + sampling.** Prints exactly what the exporter receives. |
| 3 | [`03_langchain_chain.py`](03_langchain_chain.py) | LangChain chain — retrieve → LLM → tool. |
| 4 | [`04_langgraph_agent.py`](04_langgraph_agent.py) | LangGraph agent — plan / search / act / reflect. |
| 5 | [`05_crewai_crew.py`](05_crewai_crew.py) | CrewAI — crew / task / agent / tool. |
| 6 | [`06_custom_agent.py`](06_custom_agent.py) | A hand-rolled agent loop. **No framework** — just the decorators. |

---

## Reading the spans back — and what `flush()` is for

The `[tracer] ...` lines are printed by the exporter as spans finish. Everything
*after* them in each example is **read back off the real spans** — no figure in any
script is hardcoded. Change a `reply(...)` and every number in the summary changes
with it. (An observability demo with hardcoded output would be a poor advertisement
for the idea.)

```python
from _stub import Collector

collector = Collector(ConsoleExporter())     # wraps your real exporter
tracer.init(exporters=[collector])
...
tracer.get_tracer().flush()                  # <- drain first

collector.llm_spans[0].llm.cost.total        # now read the real numbers
collector.total_usage.cache_hit_ratio
```

**Why `flush()` exists.** Tracer never exports on the hot path: finishing a span
puts it on a queue and returns, and a background thread does the write. That is
what keeps Tracer off your request latency. But a short-lived script can exit
before the queue drains — so `flush()` blocks until it is empty.

In a long-running service you never call it: the background thread keeps up, and an
`atexit` hook drains on shutdown. It matters for scripts, tests, and lambdas.

---

## The three lines that turn it on

```python
tracer.init(exporters=[ConsoleExporter()])    # where spans go
tracer.instrument_all()                       # patch anthropic / openai / gemini
tracer.bind(user_id="u-42", tenant_id="acme") # attribution, set once
```

Then add the framework adapter if you use one:

```python
handler = TracerCallbackHandler()             # LangChain AND LangGraph
chain.invoke(x, config={"callbacks": [handler]})

install_crewai()                              # CrewAI
```

---

## What each example is really about

### 1 — the two things a normal APM cannot see

```
[tracer] llm  in=4000   out=800  cost=$0.0400  stop=end_turn
[tracer] llm  in=200000 out=300  cache_hit=98%  cost=$0.1255  stop=end_turn
[tracer] llm  in=4000   out=64   cost=$0.0216  stop=max_tokens ⚠
```

Call 2 sent a **50× larger prompt** for only ~3× the cost, because 98% was
cache-read. The provider reports `input_tokens = 4000` for it — that's the
**uncached remainder**, not the prompt size. Chart that field as "prompt size" and
you report a 4k prompt for a call that sent 200k.

Call 3 is `stop=max_tokens ⚠` — **HTTP 200 OK, answer cut off mid-sentence**. Your
APM sees a success; your user sees `"Once upon a"`.

### 2 — PII redaction

Raw customer message in:

```
Hi, I'm Alice Chen (alice.chen@acme.com, +1 415-555-0142). My card
4111 1111 1111 1111 was double charged on order 1234567890123456.
SSN 123-45-6789. My API key is sk-ant-api03-abcdef...
```

What the exporter receives:

```
system : You are support. Escalate to [REDACTED:EMAIL:31a5] if unsure.
user   : Hi, I'm Alice Chen ([REDACTED:EMAIL:5265], [REDACTED:PHONE:5186]).
         My card [REDACTED:CREDIT_CARD:c541] was double charged on order
         1234567890123456. SSN [REDACTED:SSN:5ddb] if you need to verify.
         My API key is [REDACTED:ANTHROPIC_KEY:8274]
pii    : ['ANTHROPIC_KEY', 'CREDIT_CARD', 'EMAIL', 'PHONE', 'SSN'] (count=6)
```

Three things to notice:

- **The 16-digit order ID survived.** Cards are Luhn-validated, so your order IDs
  and invoice numbers aren't destroyed as false positives.
- **The same email got the same hash** (`5265`) in both the LLM span and the tool
  span. You can see a value repeated — the thing you most need when debugging a
  redacted trace — without ever learning what it was.
- **PII became a metric.** A spike of emails on a route that should never see one
  is alertable, without anyone seeing an email.

Redaction is the **last processor, immediately before export**, so it is
structurally impossible for an exporter to receive an unredacted payload. It runs
in **dev too** — skipping it locally is the obvious optimization and the wrong one,
because a redaction bug would then only ever appear in production.

The same example's Part B shows sampling: 41 spans exported, **10% keep payloads**,
cost still **exact** — and the one truncated call keeps its payload anyway, because
a uniform 10% sample of a rare failure is a failure you never see.

### 3–5 — frameworks, and who owns the LLM span

```
[tracer] chain  retrieve
[tracer] llm    foundry.messages.create  in=6000   cost=$0.0400
[tracer] chain  reason
[tracer] tool   lookup_customer
[tracer] llm    foundry.messages.create  in=100000 cache_hit=94%  cost=$0.0800
[tracer] chain  act
[tracer] chain  RunnableSequence
```

The `llm` lines come from the **SDK patch**. The `chain` / `tool` lines come from
the **framework callback**. Neither duplicates the other — and that's deliberate:

> If the framework adapter *also* built LLM spans, every call would be recorded
> **twice and your cost would double** — a bug that presents as a 2× pricing
> regression and is horrible to trace back.

It's also the better split on the merits. LangChain's `token_usage` has **no
cache-token breakdown**, so cost derived from it is wrong for any cached call. The
SDK sees the real provider response.

**LangGraph needs no adapter** — it runs on LangChain's callbacks, so example 4
uses the same handler as example 3.

### 6 — the agent loop nobody has a framework for

Most production agents are a hand-rolled `while` loop. The decorators put it on the
trace:

```
RUN-LEVEL ROLLUP (this is what a dashboard should show):
  steps          : 3/5
  termination    : goal_reached
  task_succeeded : True
  llm calls      : 3
  prompt tokens  : 123,000 (cache hit 92%)
  COST PER TASK  : $0.1158   <- the KPI that matters
```

**Cost per *task*, not per call.** "Cost per API call" is a number nobody can act
on. That's why `@agent` opens a `run_id` that every span below inherits.

`termination_reason` and `task_succeeded` are agent-level truths no per-call metric
can infer — the tracer cannot know whether your loop hit its step cap or actually
finished, so the agent tells it. **A rising `max_steps` rate is an agent that is
flailing, and it looks like perfect success to every HTTP-level monitor.**

---

## Known limitation: CrewAI + Azure AI Foundry

CrewAI's own `azure/...` provider routes through the **`azure-ai-inference` SDK** —
a different SDK from `openai` and `anthropic`, and one Tracer does not yet
instrument (see [`docs/adding-a-provider.md`](../docs/adding-a-provider.md), *Tier
3*). Point a CrewAI agent at Foundry that way and you keep the crew / task / tool
spans but **lose the LLM spans**, and with them tokens and cost.

Working combinations today:

| CrewAI + … | LLM spans? |
|---|---|
| Claude via the Anthropic SDK (example 5) | ✅ fully traced |
| Foundry's **OpenAI-compatible** endpoint | ✅ fully traced (`openai` SDK) |
| `azure-ai-inference` | ❌ structure only |

---

## Known limitation: threads

LangChain builds its tree from `run_id`/`parent_run_id`, so framework spans nest
correctly even across thread pools. But an **LLM span** raised by the SDK patch
inside a worker thread finds its parent via `contextvars`, which do **not** cross a
plain thread boundary. In parallel batches or parallel CrewAI tasks it may attach at
the trace root rather than under its node.

Tokens, cost and errors stay correct. What degrades is the *shape* of the tree.
