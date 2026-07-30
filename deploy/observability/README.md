# Live metrics: Tracer → Prometheus → Grafana

Tracer emits **traces** (spans). This folder turns those into **live metrics** —
call rate, cost/min, token throughput, TTFT/latency percentiles, agent success
rate, tool round-trips, silent failures, cache misses, PII — and charts them on a
Grafana dashboard that updates every few seconds.

Two ways to use it, and **you pick**:

- **A. Turnkey** — spin up Prometheus + Grafana here with the dashboard baked in.
- **B. Your own Prometheus** — Tracer just exposes `/metrics`; point your existing
  Prometheus at it and import the dashboard JSON.

Either way, step 1 is the same: make your app expose Tracer's metrics.

---

## Step 1 — expose Tracer's metrics from your app

Install the extra and add the Prometheus exporter. It serves `/metrics` on a port
Prometheus can scrape.

```bash
pip install "tracer[prometheus]"
```

**In code:**
```python
import tracer
from tracer.exporters import PrometheusExporter

tracer.init(exporters=[PrometheusExporter(port=9464)])   # serves /metrics on :9464
tracer.instrument_all()
```

**Or with zero code** — one env var:
```bash
export TRACER_PROMETHEUS_PORT=9464
# your app just calls tracer.init()
```

**Already run a web server?** Don't open a second port — mount the metrics app:
```python
prom = PrometheusExporter()                 # no port
tracer.init(exporters=[prom])
app.mount("/metrics", prom.asgi_app())      # FastAPI / Starlette
# or Flask/gunicorn:  app.wsgi_app = DispatcherMiddleware(app.wsgi_app, {"/metrics": prom.wsgi_app()})
```

Verify it works:
```bash
curl -s localhost:9464/metrics | grep tracer_
```

> **Accuracy note.** Metrics count the spans that survive sampling. Tracer's
> default sampler keeps **every** span (`span_rate=1.0` — it samples payloads, not
> spans), so counts and cost are exact by default. If you set `span_rate < 1.0`
> you drop whole spans, and these counts then reflect the kept fraction (errors,
> silent failures and cache misses are still always kept).

> **Multiple workers (gunicorn/uvicorn).** The built-in `port=` server is
> single-process. Under N forked workers, prefer the **mount-in-your-app** form so
> each worker exposes its own `/metrics`, and have Prometheus scrape each (or use
> `prometheus_client`'s multiprocess mode). Tracer's own span export is already
> fork-safe; this note is only about the metrics HTTP endpoint.

---

## Option A — turnkey stack (Prometheus + Grafana, dashboard included)

```bash
cd deploy/observability
docker compose up -d
```

- **Grafana** → http://localhost:3000  (login `admin` / `admin`) — the
  **"Tracer — LLM & Agent Observability"** dashboard is auto-loaded under the
  *Tracer* folder, with the Prometheus datasource already wired.
- **Prometheus** → http://localhost:9090

By default Prometheus scrapes `host.docker.internal:9464` — i.e. your app running
on the host machine, port 9464. If your app runs elsewhere, edit the target in
[`prometheus/prometheus.yml`](prometheus/prometheus.yml) and
`docker compose restart prometheus`.

Tear down (keeps data volumes):
```bash
docker compose down
```

---

## Option B — point your own Prometheus at it

1. Add a scrape job to your Prometheus config:
   ```yaml
   scrape_configs:
     - job_name: tracer
       static_configs:
         - targets: ["YOUR_APP_HOST:9464"]
   ```
2. Import the dashboard into your Grafana:
   *Dashboards → New → Import →* upload
   [`grafana/dashboards/tracer-llm-agents.json`](grafana/dashboards/tracer-llm-agents.json),
   and select your Prometheus datasource when prompted.

That's it — Tracer doesn't care whose Prometheus scrapes it.

---

## What's on the dashboard

| Section | Panels |
|---|---|
| **Overview** | cost $/min · LLM calls/sec · agent success rate · silent failures/min |
| **LLM** | cost by model · tokens/sec by kind · **TTFT p50/p95/p99** · output TPS · call rate by status · duration p95 by model |
| **Agents & Tools** | **agent time-to-final-answer p95** · tool round-trip p95 · runs by outcome · tool calls by status |
| **Health & Safety** | errors/min by type · suspected cache misses/min · PII detected/min |

## The metrics (for your own queries / alerts)

```
tracer_spans_total{kind,status}                     tracer_llm_ttft_ms_bucket{provider,model,le}
tracer_errors_total{span_kind,error_type}           tracer_llm_duration_ms_bucket{provider,model,le}
tracer_pii_detected_total                            tracer_llm_output_tps_bucket{provider,model,le}
tracer_llm_requests_total{provider,model,status}    tracer_silent_failures_total{provider,model,stop_reason}
tracer_llm_tokens_total{provider,model,kind}        tracer_cache_suspected_misses_total{provider,model}
tracer_llm_cost_usd_total{provider,model}           tracer_agent_runs_total{agent,outcome}
tracer_agent_duration_ms_bucket{agent,le}           tracer_tool_calls_total{tool,status}
tracer_tool_duration_ms_bucket{tool,le}
```

Histograms expose `_bucket` / `_sum` / `_count`, so percentiles are a
`histogram_quantile(...)` away. Example alert — TTFT p95 over 3s for 10 minutes:

```promql
histogram_quantile(0.95, sum by (le) (rate(tracer_llm_ttft_ms_bucket[5m]))) > 3000
```
