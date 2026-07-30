import pytest

from tracer import (
    ErrorInfo,
    ErrorType,
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    Span,
    SpanKind,
    StopReason,
    TokenUsage,
    to_otel_attributes,
)
from tracer import semconv


class TestTokenUsage:
    def test_input_tokens_is_not_prompt_size(self):
        """The invariant this schema exists to protect.

        `input_tokens` is the uncached remainder. An agent that sent a 200k
        prompt against a warm cache reports input_tokens=4000 — and a dashboard
        built on that field alone will claim the prompt was 4k.
        """
        usage = TokenUsage(
            input_tokens=4_000,
            cache_read_input_tokens=196_000,
            output_tokens=500,
        )
        assert usage.input_tokens == 4_000
        assert usage.total_input_tokens == 200_000
        assert usage.total_tokens == 200_500

    def test_cache_hit_ratio(self):
        usage = TokenUsage(input_tokens=25, cache_read_input_tokens=75)
        assert usage.cache_hit_ratio == 0.75

    def test_zero_cache_hit_ratio_on_empty_usage_does_not_divide_by_zero(self):
        assert TokenUsage().cache_hit_ratio == 0.0

    def test_usage_rolls_up_across_calls(self):
        a = TokenUsage(input_tokens=10, output_tokens=5, cache_read_input_tokens=100)
        b = TokenUsage(input_tokens=20, output_tokens=7, cache_read_input_tokens=200)
        total = a + b
        assert total.input_tokens == 30
        assert total.output_tokens == 12
        assert total.cache_read_input_tokens == 300
        assert total.total_input_tokens == 330


class TestStopReason:
    @pytest.mark.parametrize(
        "reason",
        [
            StopReason.MAX_TOKENS,
            StopReason.REFUSAL,
            StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED,
        ],
    )
    def test_silent_failures(self, reason):
        """These all return HTTP 200 with an incomplete or absent answer."""
        assert reason.is_silent_failure

    @pytest.mark.parametrize(
        "reason", [StopReason.END_TURN, StopReason.TOOL_USE, StopReason.STOP_SEQUENCE]
    )
    def test_normal_stops(self, reason):
        assert not reason.is_silent_failure


class TestErrorType:
    def test_retryable_classes(self):
        assert ErrorType.RATE_LIMIT.is_retryable
        assert ErrorType.OVERLOADED.is_retryable
        assert ErrorType.API_ERROR.is_retryable

    def test_non_retryable_classes(self):
        assert not ErrorType.INVALID_REQUEST.is_retryable
        assert not ErrorType.AUTHENTICATION.is_retryable

    def test_from_status(self):
        assert ErrorType.from_status(429) is ErrorType.RATE_LIMIT
        assert ErrorType.from_status(529) is ErrorType.OVERLOADED
        assert ErrorType.from_status(400) is ErrorType.INVALID_REQUEST
        assert ErrorType.from_status(503) is ErrorType.API_ERROR


def _llm_span(**response_kwargs) -> Span:
    return Span(
        kind=SpanKind.LLM,
        name="chat",
        run_id="run-1",
        user_id="u-1",
        llm=LLMSpanData(
            request=LLMRequest(
                provider="anthropic", model="claude-opus-4-8", effort="high"
            ),
            response=LLMResponse(model="claude-opus-4-8", **response_kwargs),
            usage=TokenUsage(
                input_tokens=4_000,
                cache_read_input_tokens=196_000,
                output_tokens=500,
            ),
            time_to_first_token_ms=420.0,
        ),
    )


class TestOtelMapping:
    def test_standard_and_extension_namespaces_are_separate(self):
        attrs = to_otel_attributes(_llm_span(stop_reason=StopReason.END_TURN))
        assert attrs[semconv.GEN_AI_SYSTEM] == "anthropic"
        assert attrs[semconv.GEN_AI_REQUEST_MODEL] == "claude-opus-4-8"
        assert attrs[semconv.GEN_AI_OPERATION_NAME] == "chat"
        # Nothing Tracer-specific may leak into the gen_ai.* namespace.
        assert not any(
            k.startswith("gen_ai.") and "cache" in k for k in attrs
        )

    def test_true_prompt_size_is_published_alongside_the_standard_field(self):
        """gen_ai.usage.input_tokens carries the provider's uncached-remainder
        semantics, so we publish the real prompt size next to it."""
        attrs = to_otel_attributes(_llm_span(stop_reason=StopReason.END_TURN))
        assert attrs[semconv.GEN_AI_USAGE_INPUT_TOKENS] == 4_000
        assert attrs[semconv.T_TOTAL_INPUT_TOKENS] == 200_000
        assert attrs[semconv.T_CACHE_READ_TOKENS] == 196_000
        assert attrs[semconv.T_CACHE_HIT_RATIO] == pytest.approx(0.98)

    def test_silent_failure_is_flagged_for_alerting(self):
        attrs = to_otel_attributes(_llm_span(stop_reason=StopReason.MAX_TOKENS))
        assert attrs[semconv.T_STOP_REASON] == "max_tokens"
        assert attrs[semconv.T_SILENT_FAILURE] is True

    def test_refusal_category_is_extracted(self):
        span = _llm_span(
            stop_reason=StopReason.REFUSAL, stop_details={"category": "cyber"}
        )
        attrs = to_otel_attributes(span)
        assert attrs[semconv.T_REFUSAL_CATEGORY] == "cyber"

    def test_error_retryability_is_precomputed_for_dashboards(self):
        span = _llm_span(stop_reason=StopReason.END_TURN)
        span.error = ErrorInfo(error_type=ErrorType.RATE_LIMIT, status_code=429)
        attrs = to_otel_attributes(span)
        assert attrs[semconv.T_ERROR_TYPE] == "rate_limit_error"
        assert attrs[semconv.T_ERROR_RETRYABLE] is True

    def test_nulls_are_dropped_not_emitted(self):
        attrs = to_otel_attributes(
            Span(kind=SpanKind.CHAIN, name="noop")
        )
        assert semconv.T_RUN_ID not in attrs
        assert semconv.GEN_AI_REQUEST_MODEL not in attrs


def test_span_duration():
    span = Span(kind=SpanKind.TOOL, name="search")
    assert span.duration_ms is None
    span.finish()
    assert span.duration_ms >= 0
