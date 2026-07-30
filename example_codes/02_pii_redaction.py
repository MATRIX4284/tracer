"""2. PII redaction + sampling — what makes payload capture safe in production.

    python example_codes/02_pii_redaction.py

Part A shows redaction: a support agent handles a customer whose message is full
of PII. We print exactly what the EXPORTER receives — the only view that matters,
because that is what leaves your process.

Part B shows sampling: 40 calls at a 10% payload rate, and why cost is still exact.
"""

from __future__ import annotations

from _stub import MODEL, banner, foundry_client, reply

import tracer
from tracer.core import Tracer
from tracer.exporters.base import FanOutExporter
from tracer.sampling import ProbabilisticSampler
from tracer.schema import Span
from tracer.types import StopReason


class CapturingExporter:
    """Stands in for Langfuse / ClickHouse / your OTLP backend."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def export(self, spans: list[Span]) -> None:
        self.spans.extend(spans)

    def shutdown(self) -> None:
        pass


def make_tracer(sink: CapturingExporter, payload_rate: float) -> Tracer:
    t = Tracer(
        exporters=[sink],
        environment="prod",  # prod: redaction on, payloads sampled
        sampler=ProbabilisticSampler(payload_rate=payload_rate, span_rate=1.0),
    )
    t._exporter = FanOutExporter([sink])  # export synchronously for the demo
    tracer.set_tracer(t)
    return t


# ==========================================================================
# PART A — Redaction
# ==========================================================================
banner("2A. PII redaction — what the EXPORTER actually receives")

sink = CapturingExporter()
# payload_rate=1.0 so we can SEE the redaction. In real prod you would sample
# this down — redaction still applies to whatever survives.
t = make_tracer(sink, payload_rate=1.0)
tracer.instrument_all()

client = foundry_client(reply("I've refunded the card ending 1111."))

CUSTOMER_MESSAGE = (
    "Hi, I'm Alice Chen (alice.chen@acme.com, +1 415-555-0142). "
    "My card 4111 1111 1111 1111 was double charged on order 1234567890123456. "
    "SSN 123-45-6789 if you need to verify. "
    "My API key is sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
)


@tracer.tool(side_effecting=True)
def issue_refund(customer_email: str, card_last4: str, amount: float) -> dict:
    return {"status": "refunded", "receipt_sent_to": customer_email}


@tracer.agent("support-agent")
def handle(message: str) -> str:
    client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="You are support. Escalate to oncall@acme.com if unsure.",
        messages=[{"role": "user", "content": message}],
    )
    issue_refund(customer_email="alice.chen@acme.com", card_last4="1111", amount=49.99)
    return "handled"


print("\nWHAT WENT IN — the raw customer message:\n")
print(f"  {CUSTOMER_MESSAGE}\n")

handle(CUSTOMER_MESSAGE)
t.flush()

print("WHAT CAME OUT — as your backend sees it:\n")
for span in sink.spans:
    print(f"  [{span.kind.value}] {span.name}")
    if span.llm:
        print(f"      system : {span.llm.request.system_prompt}")
        if span.llm.request.messages:
            print(f"      user   : {span.llm.request.messages[0]['content']}")
    if span.tool:
        print(f"      args   : {span.tool.arguments}")
        print(f"      result : {span.tool.result}")
    if pii := span.attributes.get("tracer.pii.types"):
        print(f"      pii    : {pii}  (count={span.attributes['tracer.pii.count']})")
    print()

blob = "".join(s.model_dump_json() for s in sink.spans)
leaked = [
    s
    for s in (
        "alice.chen@acme.com",
        "oncall@acme.com",
        "4111 1111 1111 1111",
        "123-45-6789",
        "sk-ant-api03",
        "415-555-0142",
    )
    if s in blob
]
order_id_survived = "1234567890123456" in blob

print("-" * 78)
print(f"  raw PII that escaped   : {leaked or 'NONE'}")
print(f"  16-digit ORDER ID kept : {order_id_survived}   <- Luhn check: not a card")


# ==========================================================================
# PART B — Sampling
# ==========================================================================
banner("2B. Sampling — 10% of payloads, but 100% of the cost")

sink2 = CapturingExporter()
t2 = make_tracer(sink2, payload_rate=0.1)

client2 = foundry_client(reply("ok", input_tokens=1_000, output_tokens=100))
truncating = foundry_client(
    reply("Once upon a", input_tokens=1_000, output_tokens=100, stop_reason="max_tokens")
)

for i in range(40):
    client2.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": f"routine question {i}"}],
    )

# One truncated response — a rare failure. A uniform 10% sample would lose it.
truncating.messages.create(
    model=MODEL,
    max_tokens=10,
    messages=[{"role": "user", "content": "write an essay"}],
)
t2.flush()

kept = [s for s in sink2.spans if s.llm.request.messages]
cost = sum(s.llm.cost.total for s in sink2.spans)
reasons: dict[str, int] = {}
for s in sink2.spans:
    r = s.attributes.get("tracer.sampling.reason", "?")
    reasons[r] = reasons.get(r, 0) + 1

print(f"\n  spans exported     : {len(sink2.spans)}/41   <- ALL of them")
print(f"  payloads kept      : {len(kept)}/41    <- ~10% + the failures")
print(f"  total cost         : ${cost:.4f}  <- EXACT, not extrapolated")
print(f"  sampling reasons   : {reasons}")

truncated = next(
    s for s in sink2.spans if s.llm.response.stop_reason is StopReason.MAX_TOKENS
)
print(f"\n  the truncated call was kept: {truncated.attributes['tracer.sampling.reason']}")
print(f"  and it still has its payload: {truncated.llm.request.messages[0]['content']!r}")

print(
    """
------------------------------------------------------------------------------
How it works

REDACTION runs as the LAST processor, immediately before export. That ordering is
the security property: it is structurally impossible for an exporter to receive an
unredacted payload, because the redactor is the final thing to touch the span.
It runs in DEV TOO — skipping it locally is the obvious optimization and the wrong
one, because a redaction bug would then only ever surface in production.

[REDACTED:EMAIL:a1b2] keeps the TYPE ("an email was here" is useful; "something was
here" is not) and a short HASH, so you can see the SAME value appeared twice —
the thing you most need when debugging a redacted trace — without learning what it
was. Cards are Luhn-validated, so your 16-digit order IDs are NOT destroyed as
false positives.

SAMPLING separates two decisions that are usually conflated:
  span_rate    = which traces are exported at all   -> 1.0, keep them
  payload_rate = which keep prompts/completions     -> 0.1 in prod
Every span carries tokens and cost (a few cheap integers). Only the TEXT is
expensive and sensitive. So you store 10% of the prompts and 100% of the spend:
cost stays EXACT rather than extrapolated.

And a uniform 10% sample of a 0.5% refusal is a refusal you effectively never see
— so errors and silent failures (max_tokens / refusal / context-exceeded) are kept
at ANY rate, payload included. That is why the truncated call above survived.
"""
)
