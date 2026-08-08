# Tracer → LangGraph → Prometheus → Grafana: End-to-End Guide

Install Tracer from a wheel, trace a LangGraph agent, scrape it with Prometheus
(locally **or** in Docker), view it in Grafana, and verify every step with
queries. Copy-paste throughout.

```
┌────────────────────┐   pull /metrics   ┌──────────────┐   PromQL   ┌──────────┐
│ your LangGraph app │◀──────────────────│  Prometheus  │◀───────────│ Grafana  │
│  (Tracer :9464)    │   every 5–15s     │ stores TSDB  │            │ dashboard│
└────────────────────┘                   └──────────────┘            └──────────┘
     emits live counters                  keeps the history          charts it
```

- **Contents:** [1. Install](#1-install-tracer-from-the-wheel) ·
  [2. Trace your LangGraph agent](#2-add-tracing-to-your-langgraph-agent) ·
  [3. Run it](#3-run-the-agent) ·
  [4. Prometheus (local)](#4a-start-prometheus-locally-native) ·
  [4. Prometheus (Docker)](#4b-start-prometheus-in-docker) ·
  [5. Grafana](#5-install-grafana-and-load-the-dashboard) ·
  [6. Turnkey all-in-one](#6-shortcut-turnkey-docker-stack) ·
  [Metrics reference](#reference-every-metric-tracer-exposes) ·
  [Test queries](#reference-test-queries-is-prometheus-working)

---

## 0. Prerequisites

- **Python 3.10+**
- **Docker Desktop** (only if you use the Docker options)
- macOS examples use **Homebrew**; Linux/Windows equivalents are noted

---

## 1. Install Tracer from the wheel

You have `tracer-0.3.0-py3-none-any.whl`. Install it with the extras you need —
here, LangGraph + OpenAI + Prometheus:

```bash
pip install "/Users/kaustavmukherjee/PROJECTS/tracer/dist/tracer-0.3.0-py3-none-any.whl[langgraph,openai,prometheus]"
```

Verify:
```bash
python -c "import tracer; from tracer.exporters import PrometheusExporter; print('tracer ok:', tracer.__file__)"
```

> Extras: `anthropic`, `openai`, `gemini`, `langchain`, `langgraph`, `crewai`,
> `otel`, `prometheus`, or `all`. Core install pulls only pydantic/pyyaml/wrapt —
> Tracer instruments whichever SDK is already in your app.

---

## 2. Add tracing to your LangGraph agent

Tracing is **4 setup lines + 3 wiring points**. Nothing else about your graph
changes. (Full working example: [`example_codes/13_langgraph_openai_prometheus.py`](example_codes/13_langgraph_openai_prometheus.py).)

```python
import tracer
from tracer.exporters import PrometheusExporter
from tracer.integrations import TracerCallbackHandler

# ── SETUP (once, at startup) ─────────────────────────────────────────
tracer.init(exporters=[PrometheusExporter(port=9464)])  # (1) expose /metrics on :9464
tracer.instrument_all()                                 # (2) auto-trace the LLM SDK
handler = TracerCallbackHandler()                       # (3) capture graph structure
tracer.bind(feature="support-agent")                    # (4) optional labels
# ─────────────────────────────────────────────────────────────────────

# ── WIRING (3 touch points) ──────────────────────────────────────────
@tracer.tool()                       # a) tools  -> TOOL spans
def lookup_order(order_id: str): ...

# b) build your StateGraph as normal ... app = graph.compile()

@tracer.agent("support-agent")       # c) wrap the entry point -> AGENT span
def run_once(question: str) -> str:
    return app.invoke(
        {"question": question, ...},
        config={"callbacks": [handler]},   # <-- pass the handler to EVERY invoke()
    )["answer"]
```

| Wiring point | Produces span kind | Powers these metrics |
|---|---|---|
| `instrument_all()` | **LLM** | tokens, cost, cache, TTFT, silent failures |
| `config={"callbacks":[handler]}` on `invoke` | **CHAIN** (graph nodes) | span counts, structure |
| `@tracer.tool()` | **TOOL** | tool round-trip latency |
| `@tracer.agent(...)` | **AGENT** | success rate, time-to-final-answer |

Your model call inside a node (`client.chat.completions.create(...)` or
`ChatOpenAI().invoke(...)`) is captured automatically by `instrument_all()`.

---

## 3. Run the agent

```bash
export OPENAI_API_KEY=sk-...        # real tokens; omit example 13 to run offline/stubbed
python example_codes/13_langgraph_openai_prometheus.py
```

It prints:
```
metrics: http://localhost:9464/metrics
```

Confirm it's emitting:
```bash
curl -s localhost:9464/metrics | grep tracer_llm_requests_total
```
A line like `tracer_llm_requests_total{model="gpt-4o",provider="openai",status="ok"} 8.0`
means you're ready to scrape. **Leave the agent running.**

---

## 4a. Start Prometheus locally (native)

Because your app runs on the host, the scrape target is plain `localhost:9464`.

**Install (macOS):**
```bash
brew install prometheus
```
*(Linux: download from https://prometheus.io/download/ and unpack. Windows: use Docker, §4b.)*

**Create `prometheus-local.yml`** (or use the one in this repo at
`deploy/observability/prometheus/local.yml`):
```yaml
global:
  scrape_interval: 5s
scrape_configs:
  - job_name: tracer
    metrics_path: /metrics
    static_configs:
      - targets: ["localhost:9464"]
```

**Run:**
```bash
prometheus --config.file=prometheus-local.yml
```

Prometheus is now at **http://localhost:9090**, scraping your agent every 5s.
Jump to [verify](#verify-prometheus-is-scraping).

---

## 4b. Start Prometheus in Docker

A container **cannot** reach the host via `localhost` — use `host.docker.internal`.

**Create `prometheus-docker.yml`** (or use `deploy/observability/prometheus/prometheus.yml`):
```yaml
global:
  scrape_interval: 5s
scrape_configs:
  - job_name: tracer
    metrics_path: /metrics
    static_configs:
      - targets: ["host.docker.internal:9464"]
```

**Run:**
```bash
docker run --rm -p 9090:9090 \
  -v "$(pwd)/prometheus-docker.yml:/etc/prometheus/prometheus.yml" \
  --add-host=host.docker.internal:host-gateway \
  prom/prometheus
```
*(`--add-host` is only needed on Linux; Mac/Windows Docker Desktop provide it automatically.)*

Prometheus is at **http://localhost:9090**.

### Verify Prometheus is scraping
1. Open **http://localhost:9090/targets** → the `tracer` target should read **UP**.
2. Or from the CLI:
   ```bash
   curl -s 'http://localhost:9090/api/v1/query?query=up{job="tracer"}' | grep -o '"value":\[[^]]*\]'
   ```
   A trailing `"1"` = scraping healthy; `"0"` = target down.

If **DOWN**: the agent isn't running, or you used `localhost` in Docker (use
`host.docker.internal`) / `host.docker.internal` natively (use `localhost`).

---

## 5. Install Grafana and load the dashboard

**Install & start (macOS):**
```bash
brew install grafana
brew services start grafana        # http://localhost:3000  (admin / admin)
```
*(Docker: `docker run --rm -p 3000:3000 grafana/grafana`. Linux: apt/yum per grafana.com.)*

**Add the Prometheus datasource:**
1. http://localhost:3000 → login `admin` / `admin`.
2. **Connections → Data sources → Add data source → Prometheus**.
3. **URL** = `http://localhost:9090` → **Save & test** (expect "Data source is working").

**Import the dashboard:**
1. **Dashboards → New → Import**.
2. **Upload JSON file** → `deploy/observability/grafana/dashboards/tracer-llm-agents.json`.
3. Pick your **Prometheus** datasource in the dropdown → **Import**.
4. Open **"Tracer — LLM & Agent Observability"**; set the time range to **Last 15 minutes**.

Panels: cost/min, tokens/sec, LLM latency p95, agent success rate & time-to-final-answer,
tool round-trips, silent failures, cache misses, PII.

> **TTFT is empty unless you stream.** `tracer_llm_ttft_ms` only fills for streaming
> calls; non-streaming `create()` has no first-token timing.

---

## 6. Shortcut: turnkey Docker stack

Skip §4–5 entirely — one command brings up Prometheus **and** Grafana with the
datasource + dashboard pre-wired (it scrapes `host.docker.internal:9464`):

```bash
cd deploy/observability
docker compose up -d
# Grafana:    http://localhost:3000  (admin/admin) -> Tracer folder
# Prometheus: http://localhost:9090
```
Your agent (§3) still runs on the host. Tear down: `docker compose down`.

---

## Reference: every metric Tracer exposes

Model labels use the request **family** (`gpt-4o`), not dated snapshots, to keep
cardinality bounded.

### Counters
| Metric | Labels | Meaning |
|---|---|---|
| `tracer_spans_total` | `kind`, `status` | every span, by kind (llm/chain/tool/agent) and ok/error |
| `tracer_llm_requests_total` | `provider`, `model`, `status` | LLM calls |
| `tracer_llm_tokens_total` | `provider`, `model`, `kind` | tokens; `kind` = input/output/cache_read/cache_write |
| `tracer_llm_cost_usd_total` | `provider`, `model` | cost in USD (from pricing.yaml) |
| `tracer_silent_failures_total` | `provider`, `model`, `stop_reason` | 200-OK responses truncated/refused |
| `tracer_cache_suspected_misses_total` | `provider`, `model` | large prompts that should've cached and didn't |
| `tracer_agent_runs_total` | `agent`, `outcome` | agent runs; `outcome` = succeeded/failed/unknown |
| `tracer_tool_calls_total` | `tool`, `status` | tool invocations |
| `tracer_errors_total` | `span_kind`, `error_type` | errored spans by taxonomy |
| `tracer_pii_detected_total` | — | PII items found & redacted before export |

### Histograms  (each exposes `_bucket`, `_sum`, `_count`)
| Metric | Labels | Meaning |
|---|---|---|
| `tracer_llm_ttft_ms` | `provider`, `model` | time to first token (streaming only) |
| `tracer_llm_duration_ms` | `provider`, `model` | LLM call wall-clock |
| `tracer_llm_output_tps` | `provider`, `model` | output tokens/sec |
| `tracer_agent_duration_ms` | `agent` | agent time-to-final-answer |
| `tracer_tool_duration_ms` | `tool` | tool round-trip |

Percentiles from any histogram:
```promql
histogram_quantile(0.95, sum by (le) (rate(tracer_llm_duration_ms_bucket[5m])))
```

---

## Reference: test queries (is Prometheus working?)

Paste into **http://localhost:9090/graph** (Table tab). Top to bottom = increasing detail.

```promql
up{job="tracer"}                          # 1 = Prometheus is scraping your agent, 0 = down
scrape_duration_seconds{job="tracer"}     # how long each scrape takes (proves target reachable)
group by (__name__) ({__name__=~"tracer_.*"})   # list every tracer_* metric name being collected
count({__name__=~"tracer_.*"})            # how many tracer series exist
tracer_spans_total                        # raw span counts by kind/status
tracer_llm_requests_total                 # LLM call counts — should climb as the agent loops
tracer_llm_cost_usd_total                 # cumulative cost so far
```

**The single most useful check:** `up{job="tracer"}`. It's a metric Prometheus
generates itself for every scrape target — `1` means the whole pipeline (agent →
Prometheus) is healthy, independent of whether any Tracer data has arrived yet.

Live rates to watch on the **Graph** tab:
```promql
sum(rate(tracer_llm_requests_total[1m]))            # calls/sec
sum(rate(tracer_llm_cost_usd_total[1m])) * 60       # $/min
sum by (kind) (rate(tracer_llm_tokens_total[1m]))   # tokens/sec by kind
sum by (outcome) (rate(tracer_agent_runs_total[1m]))# agent runs/sec by outcome
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `curl :9464/metrics` empty/refused | agent not running, or `[prometheus]` extra not installed |
| Prometheus target **DOWN** | native → target `localhost:9464`; Docker → `host.docker.internal:9464` |
| `up{job="tracer"}` = 0 | same as above; also check the port matches `PrometheusExporter(port=...)` |
| Grafana "No data" | check the query works at :9090/graph first; then the dashboard's **Prometheus** variable (top) points at the right datasource |
| Grafana "Datasource not found" | re-import and select your Prometheus in the dropdown |
| `Address already in use` on :9464 | a previous run lingers → `lsof -ti tcp:9464 \| xargs kill -9` |
| TTFT / latency panels flat at 0 | offline demo returns instantly; use a real API key (and stream for TTFT) |
| Metrics undercount vs reality | you set `span_rate < 1.0`; the default keeps every span so counts are exact |
| gunicorn/uvicorn: metrics missing on some workers | built-in `port=` server is per-process → mount `prom.asgi_app()` in your app so each worker exposes `/metrics`, scrape each |
