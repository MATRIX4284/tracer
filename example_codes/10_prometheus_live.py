"""10. Live-metrics generator for the turnkey Prometheus + Grafana stack.

A long-running process that exposes Tracer's metrics on :9464 and keeps driving
agent traffic, so the Grafana dashboard has something live to show. Offline — the
LLM transport is stubbed, no API key, no spend.

    pip install "tracer[prometheus]"
    python example_codes/10_prometheus_live.py        # leave it running

Then, in another terminal:
    cd deploy/observability && docker compose up -d
    open http://localhost:3000   (admin / admin)  ->  the Tracer dashboard

Prometheus (in Docker) scrapes host.docker.internal:9464, which is THIS process.
Ctrl+C to stop.
"""

from __future__ import annotations

import random
import time

import anthropic
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.exporters import PrometheusExporter

PORT = 9464

# Expose /metrics on :9464 for Prometheus to scrape.
tracer.init(exporters=[PrometheusExporter(port=PORT)], environment="dev")
tracer.instrument_all()
tracer.bind(feature="support-agent")

client = anthropic.Anthropic(api_key="not-used")


def _reply(text="Refund issued.", *, out=80, cache_read=8_000, stop="end_turn"):
    return Message(
        id="m", type="message", role="assistant", model="claude-opus-4-8",
        content=[TextBlock(type="text", text=text)], stop_reason=stop, stop_sequence=None,
        usage=Usage(input_tokens=1_000, output_tokens=out,
                    cache_read_input_tokens=cache_read, cache_creation_input_tokens=0))


@tracer.tool()
def lookup_order(order_id: str):
    time.sleep(random.uniform(0.02, 0.12))   # a real tool varies
    return {"order": order_id, "status": "shipped"}


@tracer.agent("support-agent")
def handle(question: str) -> str:
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": question}])
    lookup_order(f"A-{random.randint(100, 999)}")
    client.messages.create(model="claude-opus-4-8", max_tokens=200,
                           messages=[{"role": "user", "content": "confirm"}])
    return "resolved"


if __name__ == "__main__":
    print(f"Tracer metrics live on http://localhost:{PORT}/metrics — Ctrl+C to stop.")
    print("Start the stack:  cd deploy/observability && docker compose up -d\n")
    n = 0
    try:
        while True:
            n += 1
            # Mostly healthy; sprinkle a silent failure (truncation) now and then
            # so the 'silent failures' panel has data.
            if n % 7 == 0:
                client.messages._post = lambda *a, **k: _reply("The refund", out=5, cache_read=0, stop="max_tokens")
            else:
                client.messages._post = lambda *a, **k: _reply()
            handle("where is my refund?")
            if n % 10 == 0:
                print(f"  {n} agent runs driven...")
            time.sleep(random.uniform(0.3, 0.8))
    except KeyboardInterrupt:
        print("\nstopping.")
        tracer.get_tracer().flush()
