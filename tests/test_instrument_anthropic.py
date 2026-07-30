"""Auto-instrumentation tests against the REAL Anthropic SDK classes.

We patch the SDK's transport (`_post`) rather than stubbing `Messages`, so these
tests exercise the actual `Messages.create` code path the user's app will hit.
Testing against a hand-written stub would only prove the stub matches my
assumptions — which is precisely the thing worth doubting.
"""

from __future__ import annotations

import anthropic
import pytest
from anthropic.types import Message, TextBlock, Usage

import tracer
from tracer.instrument.anthropic import instrument, uninstrument
from tracer.types import CacheTTL, ErrorType, SpanKind, SpanStatus, StopReason


@pytest.fixture
def client(tr):
    instrument()
    yield anthropic.Anthropic(api_key="test-key-not-used")
    uninstrument()


def _message(
    *,
    input_tokens: int = 4_000,
    output_tokens: int = 500,
    cache_read: int = 196_000,
    cache_creation: int = 0,
    stop_reason: str = "end_turn",
    model: str = "claude-opus-4-8",
) -> Message:
    return Message(
        id="msg_test",
        type="message",
        role="assistant",
        model=model,
        content=[TextBlock(type="text", text="hello")],
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_creation,
        ),
    )


def _fake_transport(message: Message):
    def _post(*args, **kwargs):
        return message

    return _post


class TestNonStreaming:
    def test_captures_tokens_cost_and_stop_reason(self, client, memory, monkeypatch):
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
        )

        span = memory.only
        assert span.kind is SpanKind.LLM
        assert span.status is SpanStatus.OK

        usage = span.llm.usage
        # The provider's input_tokens is the uncached remainder...
        assert usage.input_tokens == 4_000
        # ...and this is the real prompt size.
        assert usage.total_input_tokens == 200_000
        assert usage.cache_hit_ratio == pytest.approx(0.98)

        assert span.llm.response.stop_reason is StopReason.END_TURN
        assert span.llm.cost is not None
        assert span.llm.cost.total > 0
        # Cache reads are priced at ~0.1x, so a 98%-cached call is cheap.
        assert span.llm.cost.cache_read_cost < span.llm.cost.input_cost * 10

    def test_truncated_response_is_flagged_as_a_silent_failure(
        self, client, memory, monkeypatch
    ):
        """The whole point of tracking stop_reason: this call returned 200 OK
        with a truncated answer."""
        monkeypatch.setattr(
            client.messages,
            "_post",
            _fake_transport(_message(stop_reason="max_tokens")),
        )

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=10,
            messages=[{"role": "user", "content": "write an essay"}],
        )

        reason = memory.only.llm.response.stop_reason
        assert reason is StopReason.MAX_TOKENS
        assert reason.is_silent_failure is True

    def test_request_parameters_are_captured(self, client, memory, monkeypatch):
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            tools=[{"name": "search", "description": "d", "input_schema": {}}],
            messages=[{"role": "user", "content": "hi"}],
        )

        request = memory.only.llm.request
        assert request.model == "claude-opus-4-8"
        assert request.effort == "anthropic:high"
        assert request.thinking_mode == "adaptive"
        assert request.tools_offered == ["search"]

    def test_one_hour_cache_ttl_is_detected(self, client, memory, monkeypatch):
        """TTL sets the cache-write multiplier (1.25x vs 2x), so it has to be
        read off the request rather than assumed."""
        monkeypatch.setattr(
            client.messages,
            "_post",
            _fake_transport(_message(cache_creation=10_000, cache_read=0)),
        )

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": "big prompt",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
            messages=[{"role": "user", "content": "hi"}],
        )

        assert memory.only.llm.usage.cache_ttl is CacheTTL.ONE_HOUR

    def test_thinking_blocks_are_counted_since_the_api_has_no_such_field(
        self, client, memory, monkeypatch
    ):
        from anthropic.types import ThinkingBlock

        message = _message()
        message.content = [
            ThinkingBlock(type="thinking", thinking="let me reason", signature="sig"),
            TextBlock(type="text", text="answer"),
        ]
        monkeypatch.setattr(client.messages, "_post", _fake_transport(message))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
        )

        # Derived by us — there is no thinking-token counter on the API.
        assert memory.only.llm.thinking_blocks == 1
        assert memory.only.llm.thinking_chars == len("let me reason")

    def test_the_prompt_itself_is_captured(self, client, memory, monkeypatch):
        """Regression: the instrumentor originally recorded model, tokens and
        tools but NEVER the prompt. Redaction then had nothing to redact, and
        "no PII leaked" was vacuously true — a hole that survived two phases
        because every redaction test built its spans by hand.

        Capture at the SDK boundary is the only place we see the *actual* bytes
        sent to the model. The payload is scrubbed by the redaction processor and
        dropped by the sampler downstream; it must exist here first.
        """
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            system="You are a helpful assistant.",
            messages=[{"role": "user", "content": "what is our refund policy?"}],
        )

        request = memory.only.llm.request
        assert request.system_prompt == "You are a helpful assistant."
        assert request.messages[0]["content"] == "what is our refund policy?"
        # And the completion came back too.
        assert memory.only.llm.response.completion == "hello"

    def test_a_block_style_system_prompt_is_flattened(self, client, memory, monkeypatch):
        """`system` is either a string or a list of content blocks."""
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            system=[
                {"type": "text", "text": "You are support."},
                {"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}},
            ],
            messages=[{"role": "user", "content": "hi"}],
        )

        assert memory.only.llm.request.system_prompt == "You are support.\nBe concise."

    def test_captured_prompts_are_actually_redacted_end_to_end(
        self, client, memory, monkeypatch
    ):
        """The two features have to work TOGETHER. Capture without redaction is a
        leak; redaction without capture is theatre."""
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            system="Escalate to oncall@corp.com",
            messages=[{"role": "user", "content": "my card is 4111111111111111"}],
        )

        blob = memory.only.model_dump_json()
        assert "oncall@corp.com" not in blob
        assert "4111111111111111" not in blob
        assert "REDACTED:EMAIL" in blob
        assert "REDACTED:CREDIT_CARD" in blob

    def test_api_errors_are_classified_and_reraised(self, client, memory, monkeypatch):
        class RateLimited(Exception):
            status_code = 429

        def _boom(*args, **kwargs):
            raise RateLimited("slow down")

        monkeypatch.setattr(client.messages, "_post", _boom)

        with pytest.raises(RateLimited):
            client.messages.create(
                model="claude-opus-4-8",
                max_tokens=10,
                messages=[{"role": "user", "content": "hi"}],
            )

        span = memory.only
        assert span.status is SpanStatus.ERROR
        assert span.error.error_type is ErrorType.RATE_LIMIT
        assert span.error.is_retryable is True


class TestStreaming:
    def _events(self):
        from anthropic.types import (
            ContentBlockStopEvent,
            MessageDeltaUsage,
            RawContentBlockDeltaEvent,
            RawContentBlockStartEvent,
            RawMessageDeltaEvent,
            RawMessageStartEvent,
            RawMessageStopEvent,
            TextDelta,
        )
        from anthropic.types.raw_message_delta_event import Delta

        start_message = _message(output_tokens=0, stop_reason=None)

        return [
            RawMessageStartEvent(type="message_start", message=start_message),
            RawContentBlockStartEvent(
                type="content_block_start",
                index=0,
                content_block=TextBlock(type="text", text=""),
            ),
            RawContentBlockDeltaEvent(
                type="content_block_delta",
                index=0,
                delta=TextDelta(type="text_delta", text="hi"),
            ),
            ContentBlockStopEvent(type="content_block_stop", index=0),
            # Final usage arrives HERE, not on message_stop.
            RawMessageDeltaEvent(
                type="message_delta",
                delta=Delta(stop_reason="end_turn", stop_sequence=None),
                usage=MessageDeltaUsage(output_tokens=500),
            ),
            RawMessageStopEvent(type="message_stop"),
        ]

    def test_streaming_captures_usage_from_message_delta(
        self, client, memory, monkeypatch
    ):
        """The bug this test exists to prevent: an instrumentor that hooks only
        the last event reports zero tokens for every streamed call."""
        events = self._events()
        monkeypatch.setattr(client.messages, "_post", lambda *a, **k: iter(events))

        stream = client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        collected = list(stream)

        # The caller still gets every event, unmodified.
        assert len(collected) == len(events)

        span = memory.only
        assert span.llm.usage.output_tokens == 500  # not 0
        assert span.llm.usage.total_input_tokens == 200_000
        assert span.llm.response.stop_reason is StopReason.END_TURN
        assert span.llm.time_to_first_token_ms is not None
        assert span.llm.cost is not None and span.llm.cost.total > 0

    def test_streaming_records_time_to_first_token(self, client, memory, monkeypatch):
        events = self._events()
        monkeypatch.setattr(client.messages, "_post", lambda *a, **k: iter(events))

        list(
            client.messages.create(
                model="claude-opus-4-8",
                max_tokens=1024,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
        )

        ttft = memory.only.llm.time_to_first_token_ms
        assert ttft is not None and ttft >= 0


class TestReasoningControls:
    """The reasoning vocabulary on claude-opus-4-8, where the old words are traps.

    `budget_tokens` is REMOVED on 4.7/4.8 (400 if sent). The applicable knobs are
    `thinking: {type: "adaptive"}` + `output_config.effort`, with
    `output_config.task_budget` as the modern loop-level ceiling.
    """

    def test_adaptive_thinking_and_effort_are_captured(
        self, client, memory, monkeypatch
    ):
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=16000,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": "xhigh"},
            messages=[{"role": "user", "content": "hi"}],
        )

        req = memory.only.llm.request
        assert req.thinking_mode == "adaptive"
        assert req.thinking_display == "summarized"
        assert req.effort == "anthropic:xhigh"

    def test_thinking_off_is_visible_as_such(self, client, memory, monkeypatch):
        """On Opus 4.8, OMITTING `thinking` runs WITHOUT thinking — it does not
        default to on. The span must make that visible, because "why did quality
        drop?" is usually this."""
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
        )

        assert memory.only.llm.request.thinking_mode is None  # = thinking was OFF

    def test_task_budget_is_captured_from_output_config(
        self, client, memory, monkeypatch
    ):
        """The MODERN budget: a ceiling for a whole agentic loop that the model
        is aware of and paces itself against. Nested in output_config, unlike the
        legacy budget_tokens which sat on `thinking` — easy to miss."""
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        # Task budgets live on the BETA endpoint (`betas=` is rejected by the
        # standard one), so this exercises client.beta.messages.create — which
        # was completely untraced until we patched the beta namespace too.
        #
        # max_tokens is modest because the SDK raises ValueError on a large
        # max_tokens without streaming. Real task-budget usage streams; this test
        # only asserts capture.
        monkeypatch.setattr(client.beta.messages, "_post", _fake_transport(_message()))
        client.beta.messages.create(
            model="claude-opus-4-8",
            max_tokens=8_000,
            thinking={"type": "adaptive"},
            output_config={"effort": "high", "task_budget": {"type": "tokens", "total": 128_000}},
            betas=["task-budgets-2026-03-13"],
            messages=[{"role": "user", "content": "hi"}],
        )

        req = memory.only.llm.request
        assert req.task_budget_tokens == 128_000
        assert "task-budgets-2026-03-13" in req.beta_flags
        # max_tokens is the enforced per-response cap the model CANNOT see;
        # task_budget is the loop ceiling it CAN. Different things, and the task
        # budget is deliberately LARGER than any single response.
        assert req.max_tokens == 8_000
        assert req.task_budget_tokens > req.max_tokens

    def test_legacy_budget_tokens_is_still_captured(self, client, memory, monkeypatch):
        """Valid on pre-4.7 models. And when it shows up on a span against a
        CURRENT model, it instantly explains an otherwise mysterious 400."""
        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))

        client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=16000,
            thinking={"type": "enabled", "budget_tokens": 10_000},
            messages=[{"role": "user", "content": "hi"}],
        )

        req = memory.only.llm.request
        assert req.thinking_budget_tokens == 10_000
        assert req.thinking_mode == "enabled"

    def test_thinking_blocks_are_counted_because_the_api_reports_no_token_count(
        self, client, memory, monkeypatch
    ):
        """Anthropic bills thinking inside output_tokens with NO separate
        counter. thinking_tokens stays None (honest); the blocks are our own
        derived signal."""
        from anthropic.types import ThinkingBlock

        message = _message()
        message.content = [
            ThinkingBlock(type="thinking", thinking="step one, step two", signature="s"),
            TextBlock(type="text", text="answer"),
        ]
        monkeypatch.setattr(client.messages, "_post", _fake_transport(message))

        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=16000,
            thinking={"type": "adaptive", "display": "summarized"},
            messages=[{"role": "user", "content": "hi"}],
        )

        llm = memory.only.llm
        assert llm.thinking_blocks == 1
        assert llm.thinking_chars == len("step one, step two")
        assert llm.usage.thinking_tokens is None  # NOT measured, and we say so

    def test_reasoning_controls_reach_the_exporter(self, client, memory, monkeypatch):
        from tracer import semconv, to_otel_attributes

        monkeypatch.setattr(client.messages, "_post", _fake_transport(_message()))
        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=8_000,
            thinking={"type": "adaptive"},
            output_config={"effort": "max", "task_budget": {"type": "tokens", "total": 50_000}},
            messages=[{"role": "user", "content": "hi"}],
        )

        attrs = to_otel_attributes(memory.only)
        assert attrs[semconv.T_EFFORT] == "anthropic:max"
        assert attrs[semconv.T_THINKING_MODE] == "adaptive"
        assert attrs[semconv.T_TASK_BUDGET] == 50_000
        # Absent, not zero, when not used.
        assert semconv.T_THINKING_BUDGET not in attrs


class TestBetaNamespace:
    """`client.beta.messages` is a SEPARATE class that does not subclass the
    standard one and defines its own `create()`.

    Patching only the standard namespace left EVERY beta feature untraced —
    silently, with no error. Not a niche path: task budgets, fast mode,
    compaction, context editing and the MCP connector all live there. Found while
    testing task budgets; every earlier test had used the standard endpoint.
    """

    def test_the_beta_endpoint_is_traced(self, client, memory, monkeypatch):
        monkeypatch.setattr(client.beta.messages, "_post", _fake_transport(_message()))

        client.beta.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
        )

        span = memory.only
        assert span.kind is SpanKind.LLM
        assert span.llm.usage.total_input_tokens == 200_000, "beta call not traced"
        assert span.llm.cost is not None and span.llm.cost.total > 0

    def test_fast_mode_is_captured_on_the_beta_endpoint(
        self, client, memory, monkeypatch
    ):
        """Fast mode is beta-only and Opus 4.8/4.7-only. It is also a PREMIUM
        price tier, so a span that cannot see `speed` cannot cost it correctly."""
        monkeypatch.setattr(client.beta.messages, "_post", _fake_transport(_message()))

        client.beta.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            speed="fast",
            betas=["fast-mode-2026-02-01"],
            messages=[{"role": "user", "content": "hi"}],
        )

        req = memory.only.llm.request
        assert req.speed == "fast"
        assert "fast-mode-2026-02-01" in req.beta_flags

    def test_the_beta_endpoint_is_not_double_counted(self, client, memory, monkeypatch):
        """Beta and standard are different classes; patching both must still
        produce exactly ONE span per call."""
        monkeypatch.setattr(client.beta.messages, "_post", _fake_transport(_message()))

        client.beta.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
        )

        assert len(memory.spans) == 1
