The command sequence
Terminal 1 — install & run the agent (exposes :9464)


cd /Users/kaustavmukherjee/PROJECTS/tracer
pip install -e ".[prometheus,langgraph]"
python example_codes/11_langgraph_prometheus.py       # leave running
Terminal 2 — verify, then bring up the stack


curl -s localhost:9464/metrics | grep tracer_llm_requests_total     # should print a line
cd deploy/observability
docker compose up -d
Terminal 2 — confirm scrape, then open Grafana


open http://localhost:9090/targets     # tracer target = UP
open http://localhost:3000             # admin / admin
# Dashboards → Tracer → "Tracer — LLM & Agent Observability"
Teardown


docker compose down            # stops Prometheus + Grafana