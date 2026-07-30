# How to Execute Tracer & Collect Every Metric

A hands-on guide. By the end you will be able to run Tracer over **a normal LLM
workflow** and over **an agent**, and read back **every** metric it captures —
tokens, cache, cost, reasoning, latency, agent timing, and failures.

Everything here **runs offline with no API key** (the network call is stubbed;
all of Tracer runs for real). Each script has a one-line change to go live.

---

## 0. The mental model (read this first)

Tracer records each operation as a **span**. You don't build spans by hand — you
turn Tracer on and it captures them automatically:

| To trace… | You do… | You get spans of kind… |
|---|---|---|
| an **LLM call** (Anthropic/OpenAI/Gemini/…) | `tracer.instrument_all()` — patches the SDK | `LLM` |
| a **tool / step** in your own code | `@tracer.tool()` / `@tracer.trace()` | `TOOL` / `CHAIN` |
| an **agent run** | `@tracer.agent("name")` | `AGENT` |
| **LangChain / LangGraph** | a callback handler (see §5) | `CHAIN`/`TOOL`/`LLM` |

You then read the numbers back off the spans, e.g. `span.llm.usage.total_input_tokens`.

**Two rules that never change:**
1. Turn Tracer on **before** the calls run.
2. Metrics are delivered on a background thread — call `tracer.get_tracer().flush()`
   before reading spans in a short script. (A long-running server never needs this.)

---

## 1. Install

```bash
# from the repo root
pip install -e ".[anthropic]"     # + the Anthropic SDK   (use [openai] or [gemini] as needed)
# or everything at once:
pip install -e ".[all]"
```

> `.[anthropic]` = "install Tracer (the `.` = this folder) plus its optional
> dependency group named `anthropic`". The quotes stop the shell from eating the
> `[ ]`. See the extras in `pyproject.toml`.

---

## 2. The universal setup (same 3 lines for everything)

```python
import tracer
tracer.init(exporters=[...])   # 1. WHERE spans go (see §6)
tracer.instrument_all()        # 2. patch the LLM SDKs in place
tracer.bind(user_id="u-1", tenant_id="acme", feature="demo")   # 3. (optional) attribution
```

To **read spans back inside the same script**, add this tiny collector so you
keep a copy of every span while still printing it:

```python
from tracer.exporters import ConsoleExporter
from tracer.schema import Span

collected: list[Span] = []
class Collect:
    def __init__(self): self._c = ConsoleExporter()
    def export(self, spans): collected.extend(spans); self._c.export(spans)
    def shutdown(self): self._c.shutdown()
```

Then `tracer.init(exporters=[Collect()])`.

---

## 3. Recipe A — a normal LLM workflow

Save as `run_llm.py` and run `python run_llm.py`.

```python
"""Trace a plain LLM call and print every token/cache/cost/reasoning metric."""
import anthropic
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.exporters import ConsoleExporter
from tracer.schema import Span
from tracer.types import SpanKind

# --- collector so we can read spans back ---
collected: list[Span] = []
class Collect:
    def __init__(self): self._c = ConsoleExporter()
    def export(self, s): collected.extend(s); self._c.export(s)
    def shutdown(self): self._c.shutdown()

# --- 3-line setup ---
tracer.init(exporters=[Collect()], environment="dev")
tracer.instrument_all()
tracer.bind(user_id="u-1", tenant_id="acme", feature="refunds")

client = anthropic.Anthropic(api_key="not-used")

# --- OFFLINE STUB: fake the network reply. DELETE this line to go live. ---
client.messages._post = lambda *a, **k: Message(
    id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[TextBlock(type="text", text="Our refund policy is 30 days.")],
    stop_reason="end_turn", stop_sequence=None,
    usage=Usage(input_tokens=4_000, output_tokens=500,
                cache_read_input_tokens=196_000, cache_creation_input_tokens=0),
)

# --- your ordinary LLM call (unchanged whether stubbed or live) ---
client.messages.create(
    model="claude-opus-4-8", max_tokens=1024,
    thinking={"type": "adaptive"}, output_config={"effort": "high"},
    messages=[{"role": "user", "content": "what is our refund policy?"}],
)

tracer.get_tracer().flush()   # drain the background queue before reading

# --- READ EVERY METRIC BACK ---
llm = next(s for s in collected if s.kind is SpanKind.LLM)
u, cost, req = llm.llm.usage, llm.llm.cost, llm.llm.request

print("\nTOKENS & CACHE (READ from the provider response)")
print(f"  input_tokens (uncached) : {u.input_tokens:,}")
print(f"  total prompt size       : {u.total_input_tokens:,}")   # the REAL number
print(f"  output_tokens           : {u.output_tokens:,}")
print(f"  cache_read_tokens       : {u.cache_read_input_tokens:,}")
print(f"  cache_hit_ratio         : {u.cache_hit_ratio:.0%}")

print("\nCOST (COMPUTED from pricing.yaml)")
print(f"  input / output          : ${cost.input_cost:.4f} / ${cost.output_cost:.4f}")
print(f"  cache_read              : ${cost.cache_read_cost:.4f}")
print(f"  TOTAL                   : ${cost.total:.4f}")

print("\nREASONING (READ from the request)")
print(f"  effort                  : {req.effort}  (bare={req.effort_value}, scale={req.effort_provider})")
print(f"  thinking_mode           : {req.thinking_mode}")
print(f"  thinking_tokens         : {u.thinking_tokens}")   # None if the provider gives no count

print("\nOUTCOME")
print(f"  stop_reason             : {llm.llm.response.stop_reason.value}")
print(f"  silent failure?         : {llm.llm.response.stop_reason.is_silent_failure}")
```

**To measure LATENCY** (TTFT/TPS/jitter/percentiles) you must **stream**, because
latency = watching tokens arrive over time. Swap the call for a streaming one:

```python
with client.messages.stream(model="claude-opus-4-8", max_tokens=200,
                            messages=[{"role":"user","content":"explain caching"}]) as s:
    for _ in s.text_stream:   # Tracer times each token as it flies past
        pass
```

Then read (all in `span.llm`):
```python
lb = llm.llm
print(f"TTFT {lb.time_to_first_token_ms:.0f}ms  TTLT {lb.time_to_last_token_ms:.0f}ms")
print(f"ITL mean {lb.inter_token_latency_ms:.0f}ms  p50/p95/p99 "
      f"{lb.inter_token_latency_p50_ms:.0f}/{lb.inter_token_latency_p95_ms:.0f}/{lb.inter_token_latency_p99_ms:.0f}ms")
print(f"jitter {lb.inter_token_jitter_ms:.0f}ms  TPOT {lb.time_per_output_token_ms:.0f}ms  "
      f"TPS {lb.output_tokens_per_second:.0f}")
```

> **Using OpenAI / Gemini instead?** Change nothing about Tracer. Create the
> respective client (`openai.OpenAI(...)`, `google.genai.Client(...)`), call it
> normally — `instrument_all()` already patched all three. Everything reads back
> off the same `span.llm.*` fields. (OpenAI covers Azure, vLLM, Ollama, Groq,
> Together, DeepSeek — all the OpenAI-compatible endpoints.)

---

## 4. Recipe B — an agent (multi-step, with tools)

An agent adds three things a single call can't give you: **time-to-final-answer**,
the **tool-vs-model time split**, and **failure attribution**. Save as
`run_agent.py`.

```python
"""Trace an agent: agent timing, tool/model split, and failure attribution."""
import time
import anthropic
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.exporters import ConsoleExporter
from tracer.schema import Span
from tracer.types import SpanKind

collected: list[Span] = []
class Collect:
    def __init__(self): self._c = ConsoleExporter()
    def export(self, s): collected.extend(s); self._c.export(s)
    def shutdown(self): self._c.shutdown()

tracer.init(exporters=[Collect()], environment="dev")
tracer.instrument_all()
tracer.bind(user_id="u-1", tenant_id="acme", feature="support-agent")

client = anthropic.Anthropic(api_key="not-used")
client.messages._post = lambda *a, **k: Message(   # DELETE to go live
    id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[TextBlock(type="text", text="done")], stop_reason="end_turn", stop_sequence=None,
    usage=Usage(input_tokens=1_000, output_tokens=100,
                cache_read_input_tokens=0, cache_creation_input_tokens=0))

# --- decorate YOUR code: this is what makes it an "agent" to Tracer ---
@tracer.tool()                      # -> a TOOL span, timed, args captured
def search_docs(query: str):
    time.sleep(0.20)                # a real external tool is slow
    return ["doc-1", "doc-2"]

@tracer.agent("support-agent")      # -> an AGENT span (a "run")
def run(question: str):
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": question}])
    search_docs(question)
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": "summarize"}])
    return "resolved"

run("find the refund policy")
tracer.get_tracer().flush()

# --- READ THE AGENT METRICS ---
agent = next(s for s in collected if s.kind is SpanKind.AGENT)
a, t = agent.agent, agent.timing

print("\nAGENT RUN")
print(f"  time-to-final-answer : {a.wall_clock_ms:.0f} ms   <- what the user waited")
print(f"  time in MODEL        : {t.llm_ms:.0f} ms  ({t.llm_ms/a.wall_clock_ms:.0%})  across {t.llm_calls} calls")
print(f"  time in TOOLS        : {t.tool_ms:.0f} ms  ({t.tool_ms/a.wall_clock_ms:.0%})  across {t.tool_calls} calls")
print(f"  dominant cost        : {t.dominant()}     <- where the time actually went")
print(f"  task_succeeded       : {a.task_succeeded}")
print(f"  termination_reason   : {a.termination_reason.value}")
print(f"  parallelism_ratio    : {a.parallelism_ratio:.2f}  (1.0 = fully sequential)")
```

### Capturing a FAILURE

Make any step raise and Tracer attributes it automatically — no extra code:

```python
@tracer.tool(side_effecting=True)
def charge_card(amount, customer):
    raise ConnectionError("payment gateway timeout")

@tracer.agent("billing-agent")
def run(q):
    charge_card(amount=49.99, customer="alice")

try:
    run("refund")
except ConnectionError:
    pass
tracer.get_tracer().flush()

agent = next(s for s in collected if s.kind is SpanKind.AGENT)
print(f"failed_step      : {agent.agent.failed_step}")        # 'charge_card'
print(f"failed_step_kind : {agent.agent.failed_step_kind}")   # 'tool'
tool = next(s for s in collected if s.kind is SpanKind.TOOL)
print(f"error_type       : {tool.error.error_type.value}")    # 'connection_error'
print(f"is_retryable     : {tool.error.is_retryable}")        # True
print(f"stack_trace      :\n{tool.error.stack_trace}")        # full Python traceback
```

---

## 5. Recipe C — LangChain & LangGraph

LangGraph runs **on** LangChain's callback system, so **one handler covers both**.
You still call `instrument_all()` — the SDK patch owns the LLM spans (with real
cache/cost that LangChain's own token counts lack); the handler owns the structure.

```python
import tracer
from tracer.integrations import TracerCallbackHandler   # or: install_langchain()

tracer.init(exporters=[Collect()], environment="dev")
tracer.instrument_all()
handler = TracerCallbackHandler()

# LangChain chain / LCEL / AgentExecutor:
chain.invoke(x, config={"callbacks": [handler]})

# LangGraph graph (same handler):
app.invoke(state, config={"callbacks": [handler]})
```

Prefer to never pass `callbacks=`? Register it once, process-wide:

```python
from tracer.integrations import install_langchain
install_langchain()          # now every chain/graph is traced automatically
```

Ready-to-run examples (offline):
```bash
python example_codes/03_langchain_chain.py     # a LangChain chain
python example_codes/04_langgraph_agent.py     # a LangGraph agent
python example_codes/05_crewai_crew.py         # CrewAI (uses install_crewai())
```

---

## 6. Where the metrics go (exporters)

`tracer.init(exporters=[...])` decides the destination. Mix as many as you like:

```python
from tracer.exporters import ConsoleExporter, JSONExporter

tracer.init(exporters=[ConsoleExporter()])                 # human-readable, one line/span (dev)
tracer.init(exporters=[JSONExporter()])                    # one JSON object/line -> pipe to jq / a file
```

**Ship to a real backend** (Langfuse, Grafana Tempo, Jaeger, Datadog, Phoenix —
anything that speaks OTLP):

```bash
pip install -e ".[otel]"
```
```python
from tracer.exporters import OTLPExporter
tracer.init(exporters=[OTLPExporter(
    endpoint="https://your-collector:4318/v1/traces",
    headers={"Authorization": "Bearer ..."},   # keep secrets in env, not code
)])
```

Or configure it **without touching code**, via env vars:
```bash
export TRACER_OTLP_ENDPOINT="https://your-collector:4318/v1/traces"
export TRACER_OTLP_HEADERS="Authorization=Bearer ..."
export TRACER_ENVIRONMENT=prod
```
then just `tracer.init()`.

---

## 7. The complete metric reference

Every metric, where it lives on the span, and how it's obtained
(**READ** from the provider · **TIMED** by Tracer · **COMPUTED** from the rate table).

### Tokens & cache — `span.llm.usage` (READ)
| Field | Meaning |
|---|---|
| `input_tokens` | uncached prompt remainder (NOT the whole prompt) |
| `total_input_tokens` | **true prompt size** = input + cache_read + cache_creation |
| `output_tokens` | generated tokens |
| `cache_read_input_tokens` / `cache_creation_input_tokens` | cache hits / writes |
| `cache_hit_ratio` | fraction of the prompt served from cache |
| `total_tokens` | input + output |
| `thinking_tokens` | reasoning tokens, or `None` where the provider gives no count |

### Cost — `span.llm.cost` (COMPUTED)
`input_cost` · `output_cost` · `cache_read_cost` · `cache_write_cost` · `total` · `currency`

### Reasoning — `span.llm.request` (READ)
`effort` (`"provider:value"`, e.g. `anthropic:high`) · `effort_value` · `effort_provider` ·
`thinking_mode` · `thinking_budget_tokens` · `task_budget_tokens` · `reasoning_native` (raw params sent)

### Latency — `span.llm` (TIMED, streaming only)
`time_to_first_token_ms` (TTFT) · `time_to_last_token_ms` (TTLT) ·
`inter_token_latency_ms` (mean ITL/TBT) · `inter_token_latency_p50_ms` / `_p95_ms` / `_p99_ms` ·
`inter_token_jitter_ms` · `time_per_output_token_ms` (TPOT) · `output_tokens_per_second` (TPS)

### Outcome — `span.llm.response` (READ)
`completion` · `stop_reason` — use `.value` and `.is_silent_failure` (catches a 200-OK
answer that was actually truncated/refused)

### Agent run — `span.agent` (TIMED / derived)
`agent_name` · `agent_version` · `wall_clock_ms` (**time-to-final-answer**) ·
`summed_span_ms` · `parallelism_ratio` · `total_steps` · `task_succeeded` ·
`termination_reason` · `failed_step` · `failed_step_kind`

### Time breakdown — `span.timing` (subtree rollup, on agent & chain spans)
`llm_ms` · `tool_ms` · `retrieval_ms` · `embedding_ms` · `guardrail_ms` · `other_ms` ·
`llm_calls` · `tool_calls` · `child_count` · `summed_ms` · `dominant()` → the biggest bucket

### Tool — `span.tool` (READ)
`tool_name` · `arguments` · `result` · `side_effecting`

### Error — `span.error` (populated on failure)
`error_type` (`.value`, `.is_retryable`) · `message` · `status_code` · `provider_code` · `stack_trace`

### On every span
`kind` · `name` · `status` · `duration_ms` · `trace_id` · `span_id` · `parent_span_id` · `run_id`
Attribution from `bind()` and PII/cache flags live in `span.attributes`:
`tracer.pii.count` · `tracer.pii.types` · `tracer.cache.suspected_miss`

---

## 8. Going live (real models)

Every script above is offline because of **one stub line**:
```python
client.messages._post = lambda *a, **k: Message(...)   # <-- delete this
```
Delete it, give the client a real key, and the **exact same code** captures real
metrics:

```python
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
```

For Claude via **Azure AI Foundry** (what the `example_codes/` use), set:
```bash
export AZURE_FOUNDRY_RESOURCE=my-resource
export AZURE_FOUNDRY_API_KEY=...
```
and the examples hit your real deployment — no code change.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `collected` is empty | read before the background queue drained | call `tracer.get_tracer().flush()` first |
| all latency fields are `None` | you made a **non-streaming** call | use `client.messages.stream(...)` (§3) |
| "no exporters configured" warning | `init()` with no sink | pass `exporters=[ConsoleExporter()]` |
| no LLM spans at all | called the model **before** `instrument_all()` | call `instrument_all()` first |
| cost looks ~8× too high on a cached call | you read `total_input_tokens` as all-uncached | it's correct — cache tokens are priced at ~0.1× in `cost` |
| spans missing under gunicorn/uvicorn | (fixed) forked workers | Tracer re-arms the exporter per worker automatically |

---

**TL;DR** — `init` → `instrument_all` → run your normal code (decorate agent
steps with `@tracer.agent` / `@tracer.tool`) → `flush` → read `span.llm.*` /
`span.agent.*` / `span.timing.*` / `span.error.*`. Same for a single call, an
agent, or a LangChain/LangGraph app.
