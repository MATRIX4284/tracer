# LangGraph agent → Prometheus → Grafana, end to end

Everything from a blank machine to a live Grafana dashboard of your LangGraph
agent. Runnable offline (no API key). The complete working script is
[`example_codes/11_langgraph_prometheus.py`](../example_codes/11_langgraph_prometheus.py) —
this walks through what's in it and how to run the whole stack.

---

## 0. Prerequisites

- **Python 3.10+**
- **Docker Desktop** running (Prometheus + Grafana run as containers)

---

## 1. Install the packages

```bash
cd /Users/kaustavmukherjee/PROJECTS/tracer
pip install -e ".[prometheus,langgraph]"
```

That one extra pulls in everything: Tracer, `prometheus-client`, `langchain-core`
and `langgraph`. (For your own project it's `pip install "tracer[prometheus,langgraph]"`.)

---

## 2. Configure Tracer in your LangGraph code

You add **four lines** of setup, one decorator on your entry point, and pass the
callback handler to `invoke`. Nothing else about your graph changes.

```python
import tracer
from tracer.exporters import PrometheusExporter
from tracer.integrations import TracerCallbackHandler

# --- the 4 setup lines ---
tracer.init(exporters=[PrometheusExporter(port=9464)])  # 1. expose /metrics on :9464
tracer.instrument_all()                                 # 2. LLM spans (real tokens/cost/cache)
handler = TracerCallbackHandler()                       # 3. LangGraph node structure
tracer.bind(feature="research-graph")                   # 4. (optional) attribution
```

Then **three wiring points** in the graph itself:

```python
# (a) decorate tools -> TOOL spans (tool round-trip panels)
@tracer.tool()
def retrieve_filings(query: str) -> list:
    ...

# (b) build your StateGraph exactly as normal ...
app = graph.compile()

# (c) wrap the run in @tracer.agent -> the AGENT span (success rate,
#     time-to-final-answer), and pass the callback to invoke():
@tracer.agent("research-graph")
def run_once(question: str) -> str:
    out = app.invoke(
        {"question": question, ...},
        config={"callbacks": [handler]},     # <-- the callback carries graph structure
    )
    return out["answer"]
```

**Why each piece matters:**

| Piece | Produces | Feeds which panels |
|---|---|---|
| `instrument_all()` | **LLM** spans | cost, tokens/sec, TTFT, silent failures, cache |
| `config={"callbacks":[handler]}` | **CHAIN** spans (graph nodes) | span counts, structure |
| `@tracer.tool()` | **TOOL** spans | tool round-trip latency |
| `@tracer.agent(...)` | **AGENT** span | success rate, time-to-final-answer |

A *pure* LangGraph run (callback only) gives chain + llm spans — enough for the LLM
panels. Add `@tracer.agent` / `@tracer.tool` to light up the agent and tool panels.

---

## 3. Run your agent (Terminal 1)

Use the ready-made example (a plan/search/act/reflect graph with all of the above,
that keeps driving traffic so the dashboard has live data):

```bash
python example_codes/11_langgraph_prometheus.py
```

Leave it running. It prints:
```
LangGraph agent live; metrics on http://localhost:9464/metrics — Ctrl+C to stop.
```

---

## 4. Verify metrics are being emitted (Terminal 2)

```bash
curl -s localhost:9464/metrics | grep tracer_llm_requests_total
```

You should see a line like:
```
tracer_llm_requests_total{model="claude-opus-4-8",provider="anthropic",status="ok"} 18.0
```

If that prints, your agent is exposing metrics. (This is exactly what Prometheus
will scrape.)

---

## 5. Bring up Prometheus + Grafana (Terminal 2)

```bash
cd /Users/kaustavmukherjee/PROJECTS/tracer/deploy/observability
docker compose up -d
```

Two containers start, fully pre-wired:
- **Prometheus** on `:9090` — already scraping `host.docker.internal:9464` (your agent)
- **Grafana** on `:3000` — datasource + dashboard auto-provisioned

---

## 6. Confirm Prometheus is scraping

Open http://localhost:9090/targets — the **tracer** target should read **UP**.
(DOWN = your agent in Step 3 isn't running or isn't reachable.)

---

## 7. Open the dashboard in Grafana

```
http://localhost:3000        login: admin / admin
```
→ **Dashboards → Tracer → "Tracer — LLM & Agent Observability"**

No import, no datasource setup — it's provisioned. Wait ~30 seconds for the first
scrapes, then every panel populates:

- **Overview** — cost $/min, LLM calls/sec, agent success rate, silent failures/min
- **LLM** — cost by model, tokens/sec, **TTFT p50/p95/p99**, throughput, duration p95
- **Agents & Tools** — **agent time-to-final-answer p95**, tool round-trip p95, runs by outcome
- **Health & Safety** — errors/min, suspected cache misses, PII detected

---

## 8. Go live (real model)

Everything above is offline because the example stubs the transport
(`client.messages._post = ...`). To use a real model, delete that line and give
the client a real key / endpoint — e.g. Anthropic:

```python
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
```
…or Claude via Azure Foundry, or GPT-4o via `openai.AzureOpenAI` (see examples
04 / _08). **No change to the Tracer or Prometheus wiring** — the same four lines
and the same dashboard.

---

## 9. Tear down

```bash
cd /Users/kaustavmukherjee/PROJECTS/tracer/deploy/observability
docker compose down          # stop Prometheus + Grafana (keeps data volumes)
# Ctrl+C in Terminal 1 to stop the agent
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `curl :9464/metrics` empty or refused | agent (Step 3) not running, or `[prometheus]` extra not installed |
| `Address already in use` on start | a previous run still holds 9464 → `lsof -ti tcp:9464 \| xargs kill -9` |
| Grafana target **DOWN** | agent not reachable from Docker; on Linux ensure `host.docker.internal` maps (the compose file already adds `host-gateway`) |
| Dashboard "No data" | wait ~30s (15s scrape interval); check the target is UP at :9090/targets |
| Agent panels empty but LLM panels fine | you have the callback but no `@tracer.agent` / `@tracer.tool` — add them (Step 2) |
| App runs elsewhere, not on host | edit the target in `deploy/observability/prometheus/prometheus.yml`, then `docker compose restart prometheus` |
