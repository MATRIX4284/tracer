"""Gemini instrumentation — the reference case for adding a new provider.

Two things here are the whole point of the exercise:

* Gemini reports ``thoughts_token_count``. Anthropic reports nothing equivalent.
  Accommodating that forced a *schema* change, not just a new adapter — the one
  case where a new provider legitimately grows the core model.

* Gemini's ``prompt_token_count`` includes cached tokens (OpenAI's convention,
  the opposite of Anthropic's), so the adapter subtracts. After normalization,
  all three providers mean the same thing by `total_input_tokens`.
"""

from __future__ import annotations

import pytest

from tracer.instrument.gemini import _usage_from, _FINISH_REASONS
from tracer.schema import TokenUsage
from tracer.types import StopReason

types = pytest.importorskip("google.genai.types")


def _usage(
    *,
    prompt: int = 200_000,
    cached: int = 196_000,
    candidates: int = 500,
    thoughts: int | None = 1_200,
):
    return types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        cached_content_token_count=cached,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
        total_token_count=prompt + candidates + (thoughts or 0),
    )


class TestTokenNormalization:
    def test_prompt_tokens_are_normalized_to_the_uncached_remainder(self):
        """Gemini reports the TOTAL prompt including cache; our schema means the
        uncached remainder. Subtract, exactly as for OpenAI."""
        usage = _usage_from(_usage())

        assert usage.input_tokens == 4_000  # 200_000 - 196_000
        assert usage.cache_read_input_tokens == 196_000
        assert usage.total_input_tokens == 200_000  # == Gemini's prompt_token_count
        assert usage.cache_hit_ratio == pytest.approx(0.98)

    def test_reasoning_tokens_are_captured_because_gemini_reports_them(self):
        usage = _usage_from(_usage(thoughts=1_200))
        assert usage.thinking_tokens == 1_200

    def test_reasoning_tokens_are_folded_into_output_not_added_on_top(self):
        """Gemini bills thoughts as output but reports them separately. Fold
        them in so `output_tokens` means the same thing for every provider —
        and do NOT double-count them into the total."""
        usage = _usage_from(_usage(candidates=500, thoughts=1_200))

        assert usage.output_tokens == 1_700  # 500 + 1_200
        assert usage.thinking_tokens == 1_200  # a SUBSET of output_tokens
        # The reasoning tokens must not be counted twice in the grand total.
        assert usage.total_tokens == 200_000 + 1_700

    def test_none_means_not_reported_and_is_not_the_same_as_zero(self):
        """An Anthropic call has thinking_tokens=None because Anthropic does not
        report them. A Gemini call with no reasoning has 0. Collapsing those two
        would claim the Anthropic call did no reasoning, which we cannot know."""
        anthropic_style = TokenUsage(input_tokens=10)
        gemini_no_thinking = _usage_from(_usage(thoughts=0))

        assert anthropic_style.thinking_tokens is None  # not measured
        assert gemini_no_thinking.thinking_tokens == 0  # measured, and it was zero

    def test_rollup_across_mixed_providers_keeps_the_distinction(self):
        anthropic_call = TokenUsage(input_tokens=100, output_tokens=50)
        gemini_call = _usage_from(_usage(thoughts=1_200))

        total = anthropic_call + gemini_call
        # We know about 1,200 reasoning tokens; we do not silently imply the
        # Anthropic call contributed zero.
        assert total.thinking_tokens == 1_200

        both_unknown = TokenUsage(input_tokens=1) + TokenUsage(input_tokens=2)
        assert both_unknown.thinking_tokens is None

    def test_cached_exceeding_prompt_cannot_produce_a_negative_count(self):
        usage = _usage_from(_usage(prompt=100, cached=500))
        assert usage.input_tokens == 0  # clamped

    def test_missing_usage_metadata_is_survivable(self):
        assert _usage_from(None).total_tokens == 0


class TestStopReasons:
    def test_max_tokens_is_a_silent_failure(self):
        assert _FINISH_REASONS["MAX_TOKENS"] is StopReason.MAX_TOKENS
        assert _FINISH_REASONS["MAX_TOKENS"].is_silent_failure

    @pytest.mark.parametrize(
        "reason", ["SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"]
    )
    def test_gemini_s_many_refusal_flavours_all_collapse_to_refusal(self, reason):
        """Gemini has a far richer refusal vocabulary than the others. One alert
        should cover 'the model declined'; the exact reason is preserved in
        stop_details for triage."""
        assert _FINISH_REASONS[reason] is StopReason.REFUSAL

    def test_stop_maps_to_end_turn(self):
        assert _FINISH_REASONS["STOP"] is StopReason.END_TURN
