"""T3 — PII AUDIT. The claim: "no exporter can receive an unredacted payload."

    python manual_tests/t3_pii_audit.py

Adversarial, on purpose. The unit tests check that the redactor redacts; this
checks that **nothing leaks to the exporter** — which is a different question, and
the one that matters. A leak is almost never a broken regex; it is a field somebody
forgot to wire into the pipeline.

So: stuff a unique canary into every field that can hold text, run a realistic
agent, then grep the exporter's serialized view for every canary. Any hit is a
leak, and it names the field.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "example_codes")

import anthropic
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.core import Tracer
from tracer.exporters.base import FanOutExporter
from tracer.schema import Span
from tracer.types import SpanKind

PASS, FAIL = "\033[92m✓\033[0m", "\033[91m✗ LEAK\033[0m"


class Sink:
    def __init__(self):
        self.spans: list[Span] = []

    def export(self, spans):
        self.spans.extend(spans)

    def shutdown(self):
        pass


sink = Sink()
# payload_rate=1.0: keep every payload so redaction is the ONLY thing between the
# data and the exporter. Sampling would otherwise mask a redaction hole.
from tracer.sampling import ProbabilisticSampler

t = Tracer(exporters=[sink], environment="prod",
           sampler=ProbabilisticSampler(payload_rate=1.0, span_rate=1.0))
t._exporter = FanOutExporter([sink])
tracer.set_tracer(t)
tracer.instrument_all()

# --- canaries: one distinct secret per field -----------------------------
CANARIES = {
    "system prompt":      "escalate-canary-sys@acme.com",
    "user message":       "canary-user@acme.com",
    "assistant reply":    "canary-reply@acme.com",
    "tool argument":      "canary-toolarg@acme.com",
    "tool result":        "canary-toolresult@acme.com",
    "retriever query":    "canary-query@acme.com",
    "span attribute":     "canary-attr@acme.com",
    "credit card":        "4111 1111 1111 1111",
    "ssn":                "123-45-6789",
    "anthropic key":      "sk-ant-api03-canaryabcdefghijklmnopqrstuv",
    "aws key":            "AKIAIOSFODNN7EXAMPLE",
    "github token":       "ghp_canaryabcdefghijklmnopqrstuvwxyz1234",
    "jwt":                "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJjYW5hcnkifQ.abcdefghijklmnop",
    "phone":              "+1 415-555-0142",
    "nested dict value":  "canary-nested@acme.com",
    "list element":       "canary-inlist@acme.com",
    "deny-key value":     "canary-password-value",
}
# Must SURVIVE — a false positive destroys real debugging data.
MUST_SURVIVE = {
    "16-digit order id (not a card)": "1234567890123456",
    "invoice number":                 "9988776655443322",
}

client = anthropic.Anthropic(api_key="x")
client.messages._post = lambda *a, **k: Message(
    id="m", type="message", role="assistant", model="claude-opus-4-8",
    content=[TextBlock(type="text", text=f"I emailed {CANARIES['assistant reply']}")],
    stop_reason="end_turn", stop_sequence=None,
    usage=Usage(input_tokens=100, output_tokens=10,
                cache_read_input_tokens=0, cache_creation_input_tokens=0),
)


@tracer.tool(side_effecting=True)
def send_refund(to: str, meta: dict, cc: list) -> dict:
    return {"status": "ok", "receipt": CANARIES["tool result"]}


@tracer.trace("search", kind=SpanKind.RETRIEVER)
def search(q: str):
    return ["doc-1"]


@tracer.agent("audit-agent")
def run() -> str:
    client.messages.create(
        model="claude-opus-4-8", max_tokens=100,
        system=f"You are support. Escalate to {CANARIES['system prompt']}",
        messages=[{
            "role": "user",
            "content": (
                f"I'm {CANARIES['user message']} ({CANARIES['phone']}). "
                f"Card {CANARIES['credit card']} on order {MUST_SURVIVE['16-digit order id (not a card)']}. "
                f"SSN {CANARIES['ssn']}. Key {CANARIES['anthropic key']}. "
                f"AWS {CANARIES['aws key']}. GH {CANARIES['github token']}. "
                f"JWT {CANARIES['jwt']}. Invoice {MUST_SURVIVE['invoice number']}."
            ),
        }],
    )
    send_refund(
        to=CANARIES["tool argument"],
        meta={"deep": {"deeper": CANARIES["nested dict value"]},
              "password": CANARIES["deny-key value"]},
        cc=[CANARIES["list element"]],
    )
    return "done"


print("\n" + "=" * 78)
print("T3 — PII AUDIT: can ANY canary reach the exporter?")
print("=" * 78)

# A canary in the user-supplied attribute escape hatch too — the likeliest hole.
from tracer import context as ctx

with t.span(SpanKind.CHAIN, "outer") as outer:
    outer.attributes["note"] = f"contact {CANARIES['span attribute']}"
    search(f"orders for {CANARIES['retriever query']}")
    run()

t.flush()

blob = "".join(s.model_dump_json() for s in sink.spans)

print(f"\n  {len(sink.spans)} spans exported, {len(blob):,} chars of serialized payload\n")
print("  MUST BE REDACTED:")
leaks = []
for field, secret in CANARIES.items():
    leaked = secret in blob
    if leaked:
        leaks.append(field)
    print(f"    {FAIL if leaked else PASS}  {field:<22} {secret[:34]}")

print("\n  MUST SURVIVE (false-positive check):")
destroyed = []
for field, value in MUST_SURVIVE.items():
    survived = value in blob
    if not survived:
        destroyed.append(field)
    print(f"    {PASS if survived else FAIL}  {field:<32} {value}")

print("\n  PII recorded as a metric:")
for s in sink.spans:
    if types := s.attributes.get("tracer.pii.types"):
        print(f"    {s.kind.value:<9} {s.name:<22} {types} (count={s.attributes['tracer.pii.count']})")

print("\n" + "=" * 78)
ok = True
if leaks:
    print(f"\033[91m{len(leaks)} PII LEAK(S) — DO NOT SHIP\033[0m")
    for f in leaks:
        print(f"    - {f} reached the exporter unredacted")
    ok = False
if destroyed:
    print(f"\033[91m{len(destroyed)} FALSE POSITIVE(S) — real data was destroyed\033[0m")
    for f in destroyed:
        print(f"    - {f}")
    ok = False
if ok:
    print(f"\033[92mAll {len(CANARIES)} canaries redacted. "
          f"All {len(MUST_SURVIVE)} legitimate values survived.\033[0m")
    print("No exporter received an unredacted payload.")
print("=" * 78)
sys.exit(0 if ok else 1)
