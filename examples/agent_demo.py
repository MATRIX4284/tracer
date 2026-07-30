"""End-to-end demo: an agent with a tool and two LLM calls, fully traced.

Runs against a stubbed transport so it needs no API key. Everything else — the
patching, the span tree, the token accounting, the cost engine — is the real
code path a production app would take.

    python examples/agent_demo.py
"""

from __future__ import annotations

import anthropic
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.exporters import ConsoleExporter


def fake_reply(cache_read: int, output: int, stop: str = "end_turn") -> Message:
    return Message(
        id="msg_demo",
        type="message",
        role="assistant",
        model="claude-opus-4-8",
        content=[TextBlock(type="text", text="...")],
        stop_reason=stop,
        stop_sequence=None,
        usage=Usage(
            input_tokens=4_000,
            output_tokens=output,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=0,
        ),
    )


# 1. Configure once, at startup.
tracer.init(exporters=[ConsoleExporter()], environment="dev")
tracer.instrument_all()

client = anthropic.Anthropic(api_key="not-used")

# Stub the transport: first call is a cold cache, second is warm and truncated.
_replies = iter(
    [
        fake_reply(cache_read=0, output=800),  # cold: nothing cached
        fake_reply(cache_read=196_000, output=64, stop="max_tokens"),  # warm, truncated
    ]
)
client.messages._post = lambda *a, **k: next(_replies)


@tracer.tool()
def search_docs(query: str, limit: int = 5) -> list[str]:
    return ["doc-1", "doc-2"]


def ask(prompt: str) -> None:
    client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )


@tracer.agent("research-agent")
def run(question: str) -> str:
    ask(question)
    search_docs(question, limit=3)
    ask("summarize what you found")
    return "done"


if __name__ == "__main__":
    # Attribution set once; every span below inherits it.
    tracer.bind(user_id="u-42", tenant_id="acme", feature="research")

    run("what changed in the Q3 filings?")

    tracer.get_tracer().flush()
    print("\n(read the trace bottom-up: children finish before their parent)")
