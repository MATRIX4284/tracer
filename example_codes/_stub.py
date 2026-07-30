"""Shared helper: model access via **Azure AI Foundry**.

Every example uses `anthropic.AnthropicFoundry` — Claude served through Azure AI
Foundry.

## Two modes

**Offline (default).** With no credentials set, the HTTP transport is stubbed so
every example runs instantly with no API key and no spend. Only the network call
is faked: the real `AnthropicFoundry` client, the real `Messages.create` code path,
Tracer's patching, the span tree, the cost engine, redaction and sampling all run
exactly as they do in production.

**Live.** Set these two and the examples hit your real Foundry deployment:

    export AZURE_FOUNDRY_RESOURCE=my-resource      # <this>.services.ai.azure.com
    export AZURE_FOUNDRY_API_KEY=...

(Or `AZURE_FOUNDRY_ENDPOINT=https://…/anthropic/v1` if you have the full URL.)

## Why Foundry needs no extra Tracer setup

`AnthropicFoundry` subclasses the same `Messages` resource that `instrument_all()`
patches, so it is traced the moment you call it — no adapter, no config.

Two things Tracer does for you here that are easy to get wrong:

* **Attribution.** Spans are labelled `provider="foundry"`, not `"anthropic"`. If
  everything were labelled "anthropic" you could not answer *"what are we spending
  on Foundry?"* — the spend is real, but invisible as a category.

* **Pricing.** It is still Claude, so it still prices as Claude. `provider_aliases`
  in `pricing.yaml` maps `foundry` → `anthropic` for rate lookup. Accurate
  attribution *and* correct pricing, without a duplicate rate table.

So the span name is `foundry.messages.create` and the cost is right.
"""

from __future__ import annotations

import itertools
import os

import anthropic
from anthropic.types import Message, TextBlock, Usage

# The model as deployed on Foundry. Foundry uses the bare Anthropic model id.
MODEL = os.environ.get("AZURE_FOUNDRY_MODEL", "claude-opus-4-8")

_RESOURCE = os.environ.get("AZURE_FOUNDRY_RESOURCE")
_ENDPOINT = os.environ.get("AZURE_FOUNDRY_ENDPOINT")
_API_KEY = os.environ.get("AZURE_FOUNDRY_API_KEY")

LIVE = bool(_API_KEY and (_RESOURCE or _ENDPOINT))


def reply(
    text: str = "...",
    *,
    input_tokens: int = 4_000,
    output_tokens: int = 500,
    cache_read: int = 0,
    stop_reason: str = "end_turn",
) -> Message:
    """Build a realistic Foundry/Anthropic response (offline mode only)."""
    return Message(
        id="msg_stub",
        type="message",
        role="assistant",
        model=MODEL,
        content=[TextBlock(type="text", text=text)],
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=0,
        ),
    )


def foundry_client(*replies: Message) -> anthropic.AnthropicFoundry:
    """An Azure AI Foundry client.

    Live if credentials are present; otherwise the transport is stubbed with the
    given replies (the last one repeats, so an agent loop of unknown length still
    runs).
    """
    if LIVE:
        client = anthropic.AnthropicFoundry(
            api_key=_API_KEY,
            **({"base_url": _ENDPOINT} if _ENDPOINT else {"resource": _RESOURCE}),
        )
        return client

    # Offline: a real Foundry client with a faked transport.
    client = anthropic.AnthropicFoundry(
        api_key="not-used",
        resource="example",  # -> https://example.services.ai.azure.com/anthropic/
    )
    if not replies:
        replies = (reply(),)
    cycle = itertools.chain(replies, itertools.repeat(replies[-1]))
    client.messages._post = lambda *a, **k: next(cycle)
    return client


# Back-compat alias so the examples read naturally.
stub_client = foundry_client


def banner(title: str) -> None:
    mode = "LIVE against Azure AI Foundry" if LIVE else "offline (stubbed transport)"
    print("\n" + "=" * 78)
    print(title)
    print(f"model: {MODEL} via Azure AI Foundry  |  mode: {mode}")
    print("=" * 78)


# --------------------------------------------------------------------------
# Reading the spans back
# --------------------------------------------------------------------------


class Collector:
    """Keeps every exported span so an example can report REAL numbers.

    Wrap your real exporter:

        collector = Collector(ConsoleExporter())
        tracer.init(exporters=[collector])
        ...
        tracer.get_tracer().flush()   # <- MUST call this first
        collector.llm_spans[0].llm.cost.total

    **Why flush() matters.** Tracer never exports on the hot path — finishing a
    span puts it on a queue and returns, and a background thread does the actual
    write. That is what keeps Tracer off your request latency. But it means a
    short-lived script can exit before the queue has drained, and you would see
    nothing. `flush()` blocks until the queue is empty.

    In a long-running service you never call it: the background thread keeps up,
    and an atexit hook drains on shutdown. It matters for scripts and tests.
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self.spans: list = []

    def export(self, spans) -> None:
        self.spans.extend(spans)
        self._inner.export(spans)

    def shutdown(self) -> None:
        self._inner.shutdown()

    # -- accessors --------------------------------------------------------

    def by_kind(self, kind) -> list:
        return [s for s in self.spans if s.kind is kind]

    @property
    def llm_spans(self) -> list:
        from tracer.types import SpanKind

        return self.by_kind(SpanKind.LLM)

    @property
    def total_cost(self) -> float:
        return sum(s.llm.cost.total for s in self.llm_spans if s.llm and s.llm.cost)

    @property
    def total_usage(self):
        """Roll token usage up across every LLM call."""
        from tracer.schema import TokenUsage

        total = TokenUsage()
        for s in self.llm_spans:
            if s.llm:
                total = total + s.llm.usage
        return total
