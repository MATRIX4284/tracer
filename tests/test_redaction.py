"""Redaction.

The load-bearing test in this file is
``TestExporterNeverSeesRawPII::test_no_exporter_can_receive_an_unredacted_payload``
— it asserts on what the **exporter** received, not on what the redactor returned.
Testing the redactor in isolation only proves the redactor works; it says nothing
about whether the pipeline actually calls it on every field. A leak is always a
field somebody forgot to wire up.
"""

from __future__ import annotations

import pytest

import tracer
from tracer.redaction import RedactionResult, Redactor
from tracer.schema import (
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    RetrievalSpanData,
    TokenUsage,
    ToolSpanData,
)
from tracer.types import SpanKind


@pytest.fixture
def redactor() -> Redactor:
    return Redactor()


def _redact(redactor: Redactor, text: str) -> tuple[str, RedactionResult]:
    result = RedactionResult()
    return redactor.redact_text(text, result), result


class TestDetectors:
    @pytest.mark.parametrize(
        "text,kind",
        [
            ("contact alice@example.com please", "EMAIL"),
            ("my ssn is 123-45-6789", "SSN"),
            ("key sk-ant-api03-abcdefghijklmnopqrstuvwxyz123", "ANTHROPIC_KEY"),
            ("AKIAIOSFODNN7EXAMPLE is the id", "AWS_ACCESS_KEY"),
            ("token ghp_abcdefghijklmnopqrstuvwxyz0123456789", "GITHUB_TOKEN"),
            ("Authorization: Bearer abcdefghijklmnop1234", "BEARER_TOKEN"),
            ("server at 192.168.1.14 is down", "IPV4"),
        ],
    )
    def test_detects_and_labels(self, redactor, text, kind):
        out, result = _redact(redactor, text)
        assert kind in result.types
        assert f"[REDACTED:{kind}" in out

    def test_jwt(self, redactor):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        out, result = _redact(redactor, f"token={jwt}")
        assert "JWT" in result.types
        assert jwt not in out

    def test_private_key_block_is_removed_entirely(self, redactor):
        key = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA1234567890abcdef\nmoresecret\n"
            "-----END RSA PRIVATE KEY-----"
        )
        out, result = _redact(redactor, f"here:\n{key}\nbye")
        assert "PRIVATE_KEY" in result.types
        assert "moresecret" not in out
        assert out.startswith("here:") and out.endswith("bye")


class TestCreditCardFalsePositives:
    def test_a_real_card_is_redacted(self, redactor):
        out, result = _redact(redactor, "card 4111 1111 1111 1111 on file")
        assert "CREDIT_CARD" in result.types
        assert "4111" not in out

    def test_a_16_digit_order_id_is_NOT_redacted(self, redactor):
        """The reason the Luhn check exists.

        Without it, every 16-digit order ID, invoice number and trace ID in your
        payloads is destroyed as a 'credit card'. False positives are not
        harmless — they shred exactly the debugging data you kept payloads for.
        """
        out, result = _redact(redactor, "order 1234567890123456 shipped")
        assert "CREDIT_CARD" not in result.types
        assert "1234567890123456" in out


class TestStructurePreservation:
    def test_dict_keeps_its_keys(self, redactor):
        result = RedactionResult()
        out = redactor.redact_value(
            {"to": "bob@corp.com", "subject": "hi", "retries": 3}, result
        )
        assert set(out) == {"to", "subject", "retries"}  # shape survives
        assert out["retries"] == 3  # non-text untouched
        assert "bob@corp.com" not in out["to"]
        assert out["subject"] == "hi"

    def test_nested_lists_and_dicts_are_walked(self, redactor):
        result = RedactionResult()
        out = redactor.redact_value(
            {"users": [{"email": "a@b.com"}, {"email": "c@d.com"}]}, result
        )
        assert len(out["users"]) == 2
        assert result.counts["EMAIL"] == 2
        assert "a@b.com" not in str(out)

    def test_deny_keys_are_redacted_regardless_of_content(self, redactor):
        """Belt and braces for fields you know are sensitive but whose format you
        cannot pattern-match."""
        result = RedactionResult()
        out = redactor.redact_value({"password": "hunter2", "api_key": "xyz"}, result)
        assert "hunter2" not in str(out)
        assert "xyz" not in str(out)

    def test_recursion_is_bounded(self, redactor):
        deep: dict = {}
        node = deep
        for _ in range(50):
            node["next"] = {}
            node = node["next"]
        out = redactor.redact_value(deep, RedactionResult())
        assert "MAX_DEPTH" in str(out)  # bounded, not a stack overflow


class TestCorrelationHash:
    def test_the_same_value_redacts_to_the_same_placeholder(self, redactor):
        """You can see that the same email appeared twice — the most common thing
        you need when debugging a redacted trace — without learning what it was."""
        out, _ = _redact(redactor, "from a@b.com to a@b.com cc x@y.com")
        first = out.split()[1]
        second = out.split()[3]
        third = out.split()[5]
        assert first == second
        assert first != third

    def test_hash_can_be_disabled(self):
        out, _ = _redact(Redactor(hash_suffix=False), "a@b.com")
        assert out == "[REDACTED:EMAIL]"


class TestSafety:
    def test_huge_payloads_are_truncated_not_scanned(self, redactor):
        """Regexing a multi-megabyte blob is a self-inflicted latency spike on
        the request path."""
        out, _ = _redact(redactor, "x" * 500_000)
        assert "TRUNCATED" in out
        assert len(out) < 210_000

    def test_empty_and_none_are_survivable(self, redactor):
        assert _redact(redactor, "")[0] == ""
        assert redactor.redact_value(None, RedactionResult()) is None


class TestExporterNeverSeesRawPII:
    """The tests that actually matter."""

    def test_no_exporter_can_receive_an_unredacted_payload(self, tr, memory):
        """End-to-end through the real pipeline, asserting on the EXPORTER's view.

        Every field that can hold free text is stuffed with a distinct secret. If
        any one of them is not wired into the redactor, its secret shows up in the
        exported span and this test fails. That is the leak class that a
        redactor-only unit test can never catch.
        """
        with tr.span(SpanKind.LLM, "call") as span:
            span.llm = LLMSpanData(
                request=LLMRequest(
                    provider="anthropic",
                    model="claude-opus-4-8",
                    system_prompt="You help SYSTEMSECRET alice@corp.com",
                    messages=[{"role": "user", "content": "my card is 4111111111111111"}],
                ),
                response=LLMResponse(
                    completion="I emailed bob@corp.com",
                    tool_calls=[{"name": "send", "input": {"to": "carol@corp.com"}}],
                ),
                usage=TokenUsage(input_tokens=10, output_tokens=5),
            )
            span.attributes["note"] = "escalate to dave@corp.com"

        exported = memory.only
        blob = exported.model_dump_json()

        # Not one of these may survive to the exporter.
        for secret in (
            "alice@corp.com",
            "bob@corp.com",
            "carol@corp.com",
            "dave@corp.com",
            "4111111111111111",
        ):
            assert secret not in blob, f"LEAKED: {secret}"

        assert exported.payloads_redacted is True
        assert "EMAIL" in exported.attributes["tracer.pii.types"]

    def test_tool_and_retrieval_payloads_are_redacted_too(self, tr, memory):
        with tr.span(SpanKind.TOOL, "send_email") as span:
            span.tool = ToolSpanData(
                tool_name="send_email",
                arguments={"to": "eve@corp.com", "body": "ssn 123-45-6789"},
                result={"delivered_to": "eve@corp.com"},
            )

        blob = memory.only.model_dump_json()
        assert "eve@corp.com" not in blob
        assert "123-45-6789" not in blob

    def test_retrieval_queries_are_redacted(self, tr, memory):
        with tr.span(SpanKind.RETRIEVER, "search") as span:
            span.retrieval = RetrievalSpanData(query="orders for frank@corp.com")

        assert "frank@corp.com" not in memory.only.model_dump_json()

    def test_pii_exposure_is_recorded_as_a_metric(self, tr, memory):
        """A spike of EMAIL hits on a route that should never see one is a signal
        worth alerting on — and you get it without anyone seeing an email."""
        with tr.span(SpanKind.TOOL, "t") as span:
            span.tool = ToolSpanData(
                tool_name="t", arguments={"a": "x@y.com", "b": "z@w.com"}
            )

        attrs = memory.only.attributes
        assert attrs["tracer.pii.count"] == 2
        assert attrs["tracer.pii.types"] == ["EMAIL"]

    def test_redaction_runs_in_dev_too(self, memory):
        """Skipping redaction locally is the obvious optimization and the wrong
        one — the bug would then only ever appear in prod."""
        from tracer.core import Tracer
        from tracer.exporters.base import FanOutExporter

        t = Tracer(exporters=[memory], environment="dev")
        t._exporter = FanOutExporter([memory])

        with t.span(SpanKind.TOOL, "t") as span:
            span.tool = ToolSpanData(tool_name="t", arguments={"e": "dev@corp.com"})

        assert "dev@corp.com" not in memory.only.model_dump_json()
        assert memory.only.payloads_redacted is True
