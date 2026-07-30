"""9. Live metrics via a MOUNTED /metrics endpoint (no extra port).

Instead of opening a second port, mount Tracer's Prometheus exporter INTO your
existing web server. Prometheus then scrapes `/metrics` on the same host/port as
the rest of your app. This is the recommended shape for a web service (and the
right one under multiple workers — each worker exposes its own /metrics).

    pip install "tracer[prometheus]" starlette uvicorn httpx
    python example_codes/09_prometheus_mount.py

Everything runs in ONE process, offline (the LLM transport is stubbed):
  1. build a Starlette app; mount `prom.asgi_app()` at /metrics
  2. run it under uvicorn in a background thread
  3. drive traffic through /chat (which runs an instrumented agent)
  4. scrape /metrics over HTTP, exactly as Prometheus would
"""

from __future__ import annotations

import threading
import time

import anthropic
import httpx
import uvicorn
from anthropic.types import Message, TextBlock, Usage
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route

import tracer
from tracer.exporters import PrometheusExporter

PORT = 8477

# --- 1. Tracer + the Prometheus exporter (NO port -> we mount it instead) ---
prom = PrometheusExporter()
tracer.init(exporters=[prom], environment="dev")
tracer.instrument_all()
tracer.bind(feature="support-api")

# --- the app's LLM + agent (stubbed transport; delete the _post line to go live) ---
client = anthropic.Anthropic(api_key="not-used")
client.messages._post = lambda *a, **k: Message(
    id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[TextBlock(type="text", text="Refund issued.")],
    stop_reason="end_turn", stop_sequence=None,
    usage=Usage(input_tokens=1_000, output_tokens=80,
                cache_read_input_tokens=8_000, cache_creation_input_tokens=0))


@tracer.tool()
def lookup_order(order_id: str):
    time.sleep(0.03)   # a real tool is slow
    return {"order": order_id, "status": "shipped"}


@tracer.agent("support-agent")
def handle(question: str) -> str:
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": question}])
    lookup_order("A-123")
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": "confirm"}])
    return "resolved"


# --- 2. the web app: a normal route + the MOUNTED metrics endpoint ---
async def chat(request):
    handle("where is my refund?")
    return PlainTextResponse("ok")


app = Starlette(routes=[
    Route("/chat", chat),
    Mount("/metrics", app=prom.asgi_app()),   # <-- THIS is the mount point
])


def main() -> None:
    # --- 3. run the server in the background ---
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)

    print(f"server up on http://127.0.0.1:{PORT}  (/chat and /metrics)\n")

    # --- 4. drive traffic, then scrape /metrics like Prometheus would ---
    with httpx.Client(base_url=f"http://127.0.0.1:{PORT}") as http:
        for i in range(8):
            r = http.get("/chat")
            assert r.status_code == 200
        print("drove 8 requests through /chat\n")

        # Tracer exports on a background thread; drain it before scraping so the
        # demo is deterministic. (A real scrape every 15s never needs this.)
        tracer.get_tracer().flush()
        time.sleep(0.2)

        metrics = http.get("/metrics").text

    print("=== GET /metrics  (mounted endpoint — tracer_ lines) ===")
    for line in metrics.splitlines():
        if line.startswith("tracer_") and "_created" not in line and "_bucket" not in line:
            print(" ", line)

    server.should_exit = True
    thread.join(timeout=5)
    prom.shutdown()
    print("\nPoint Prometheus at  http://<host>:%d/metrics  — same port as your app." % PORT)


if __name__ == "__main__":
    main()
