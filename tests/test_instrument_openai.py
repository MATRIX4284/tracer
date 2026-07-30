"""OpenAI auto-instrumentation, against the real SDK classes.

The centrepiece here is the token normalization. OpenAI's `prompt_tokens`
INCLUDES cached tokens; Anthropic's `input_tokens` EXCLUDES them. Tracer's
schema uses the Anthropic semantics, so the OpenAI instrumentor must subtract.
Get this wrong and a cross-provider dashboard silently compares two different
quantities.
"""

from __future__ import annotations

import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

import tracer
from tracer.instrument.openai import uninstrument
from tracer.instrument.openai import instrument as instrument_openai
from tracer.types import SpanKind, StopReason


@pytest.fixture
def client(tr):
    instrument_openai()
    yield openai.OpenAI(api_key="test-key-not-used")
    uninstrument()


def _completion(
    *,
    prompt_tokens: int = 200_000,
    cached_tokens: int = 196_000,
    completion_tokens: int = 500,
    finish_reason: str = "stop",
) -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        object="chat.completion",
        created=0,
        model="gpt-4o",
        choices=[
            Choice(
                index=0,
                finish_reason=finish_reason,
                message=ChatCompletionMessage(role="assistant", content="hello"),
            )
        ],
        usage=CompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
        ),
    )


class TestTokenNormalization:
    def test_openai_prompt_tokens_are_normalized_onto_our_schema(
        self, client, memory, monkeypatch
    ):
        """OpenAI reports prompt_tokens=200_000 INCLUDING 196_000 cached.

        Our schema means something different by input_tokens (the uncached
        remainder), so the instrumentor subtracts. Both providers then agree on
        what `total_input_tokens` and `cache_hit_ratio` mean.
        """
        monkeypatch.setattr(
            client.chat.completions, "_post", lambda *a, **k: _completion()
        )

        client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )

        usage = memory.only.llm.usage
        assert usage.input_tokens == 4_000  # 200_000 - 196_000, NOT 200_000
        assert usage.cache_read_input_tokens == 196_000
        assert usage.total_input_tokens == 200_000  # matches OpenAI's prompt_tokens
        assert usage.cache_hit_ratio == pytest.approx(0.98)

    def test_a_provider_reporting_more_cached_than_prompt_cannot_go_negative(
        self, client, memory, monkeypatch
    ):
        """Guard against a negative token count, which would produce a negative
        cost and quietly corrupt every rollup it touched."""
        monkeypatch.setattr(
            client.chat.completions,
            "_post",
            lambda *a, **k: _completion(prompt_tokens=100, cached_tokens=500),
        )

        client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )

        assert memory.only.llm.usage.input_tokens == 0  # clamped, not -400


class TestStopReasonMapping:
    def test_length_maps_to_max_tokens_and_is_a_silent_failure(
        self, client, memory, monkeypatch
    ):
        """OpenAI calls it `length`, Anthropic calls it `max_tokens`. Both mean
        'we truncated your answer and returned 200 OK'."""
        monkeypatch.setattr(
            client.chat.completions,
            "_post",
            lambda *a, **k: _completion(finish_reason="length"),
        )

        client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )

        reason = memory.only.llm.response.stop_reason
        assert reason is StopReason.MAX_TOKENS
        assert reason.is_silent_failure is True

    def test_content_filter_maps_to_refusal(self, client, memory, monkeypatch):
        monkeypatch.setattr(
            client.chat.completions,
            "_post",
            lambda *a, **k: _completion(finish_reason="content_filter"),
        )

        client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
        )

        assert memory.only.llm.response.stop_reason is StopReason.REFUSAL


def test_span_is_recorded_with_the_right_kind_and_provider(
    client, memory, monkeypatch
):
    monkeypatch.setattr(client.chat.completions, "_post", lambda *a, **k: _completion())

    client.chat.completions.create(
        model="gpt-4o", messages=[{"role": "user", "content": "hi"}]
    )

    span = memory.only
    assert span.kind is SpanKind.LLM
    assert span.llm.request.provider == "openai"
    assert span.llm.request.model == "gpt-4o"
