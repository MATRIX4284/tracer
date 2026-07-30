"""Reasoning controls across every provider and open-weight family.

The design in one line: **read the native term, publish a canonical name, keep
the native term for traceability.**

Nobody agrees on any of this. Anthropic has effort but no budget; Gemini has both;
OpenAI has effort and reports a reasoning-token count; DeepSeek implies reasoning
from the model id alone; Qwen hides its toggle inside `extra_body`; Llama has no
reasoning mode at all. A dashboard cannot union that. So we canonicalize — and
where a provider genuinely has no such concept, the field stays **None (NA)**
rather than being invented.
"""

from __future__ import annotations

import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.completion_usage import CompletionTokensDetails, CompletionUsage

import tracer
from tracer.instrument.openai import _model_family, _reasoning_from, instrument, uninstrument

VLLM = "http://localhost:8000/v1"


def _completion(model: str, reasoning_content=None, reasoning_tokens=None):
    msg = ChatCompletionMessage(
        role="assistant",
        content="answer",
        **({"reasoning_content": reasoning_content} if reasoning_content else {}),
    )
    details = (
        CompletionTokensDetails(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens
        else None
    )
    return ChatCompletion(
        id="c", object="chat.completion", created=0, model=model,
        choices=[Choice(index=0, finish_reason="stop", message=msg)],
        usage=CompletionUsage(
            prompt_tokens=100, completion_tokens=50, total_tokens=150,
            completion_tokens_details=details,
        ),
    )


def _call(tr, model, base_url=None, reasoning_content=None, reasoning_tokens=None, **kw):
    instrument()
    try:
        client = openai.OpenAI(api_key="x", base_url=base_url)
        client.chat.completions._post = lambda *a, **k: _completion(
            model, reasoning_content, reasoning_tokens
        )
        client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "hi"}], **kw
        )
    finally:
        uninstrument()


class TestNativeTermsAreRead:
    """Each family spells "think harder" its own way."""

    def test_openai_reasoning_effort(self, tr, memory):
        _call(tr, "gpt-5", reasoning_effort="high", reasoning_tokens=1200)
        req = memory.only.llm.request
        assert req.effort == "openai:high"                # canonical, namespaced
        assert req.reasoning_native == {"reasoning_effort": "high"}  # native

    def test_qwen_thinking_toggle_hides_inside_extra_body(self, tr, memory):
        """The OpenAI SDK rejects unknown top-level kwargs, so every vLLM
        extension travels in `extra_body`. Look only at the top level and you
        would conclude — wrongly — that Qwen has no reasoning control."""
        _call(
            tr, "Qwen/Qwen3-32B", VLLM,
            reasoning_content="thinking...",
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        )
        req = memory.only.llm.request
        assert req.thinking_mode == "enabled"
        assert (
            req.reasoning_native["extra_body.chat_template_kwargs.enable_thinking"]
            is True
        )

    def test_qwen_thinking_explicitly_off_is_recorded_as_disabled(self, tr, memory):
        _call(
            tr, "Qwen/Qwen3-32B", VLLM,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        assert memory.only.llm.request.thinking_mode == "disabled"

    def test_deepseek_reasoning_is_implied_by_the_model_id_alone(self, tr, memory):
        """DeepSeek-R1 has NO request parameter — reasoning is on because of which
        model you picked. The model id is the only signal there is."""
        _call(tr, "deepseek-reasoner", "https://api.deepseek.com/v1",
              reasoning_content="chain of thought")
        req = memory.only.llm.request
        assert req.thinking_mode == "enabled"
        assert req.reasoning_native["implied_by_model"] == "deepseek-reasoner"

    def test_qwq_is_also_implied_by_the_model_id(self, tr, memory):
        _call(tr, "Qwen/QwQ-32B", VLLM, reasoning_content="reasoning")
        assert memory.only.llm.request.thinking_mode == "enabled"

    def test_a_vllm_reasoning_token_ceiling_is_read(self, tr, memory):
        _call(tr, "deepseek-ai/DeepSeek-R1", VLLM,
              extra_body={"max_reasoning_tokens": 4096})
        req = memory.only.llm.request
        assert req.thinking_budget_tokens == 4096
        assert req.reasoning_native["extra_body.max_reasoning_tokens"] == 4096


class TestNotApplicableStaysNA:
    """Where a provider has no such concept, the field is None. Not zero, not a
    guess — the absence IS the information."""

    def test_llama_has_no_reasoning_mode(self, tr, memory):
        _call(tr, "meta-llama/Llama-3.3-70B-Instruct", VLLM)
        req = memory.only.llm.request
        assert req.thinking_mode is None        # NA — Llama has no reasoning mode
        assert req.effort is None               # NA
        assert req.thinking_budget_tokens is None  # NA
        assert memory.only.llm.usage.thinking_tokens is None  # NA

    def test_openai_has_no_token_budget(self, tr, memory):
        """OpenAI's knob is effort; there is no reasoning-token ceiling."""
        _call(tr, "gpt-5", reasoning_effort="high")
        assert memory.only.llm.request.thinking_budget_tokens is None  # NA

    def test_no_provider_but_anthropic_has_a_task_budget(self, tr, memory):
        _call(tr, "gpt-5", reasoning_effort="low")
        assert memory.only.llm.request.task_budget_tokens is None  # NA


class TestReasoningOutputIsNormalized:
    """Three providers report reasoning in three different SHAPES. We normalize
    each onto the field that can actually represent it."""

    def test_openai_reports_a_token_count(self, tr, memory):
        _call(tr, "gpt-5", reasoning_effort="high", reasoning_tokens=1_200)
        llm = memory.only.llm
        assert llm.usage.thinking_tokens == 1_200        # an exact count
        assert llm.thinking_chars == 0                   # no text is returned

    def test_deepseek_reports_text_not_a_count(self, tr, memory):
        """`reasoning_content` is a non-standard field the OpenAI SDK keeps only
        because its models allow extras. We measure it the same way we measure
        Anthropic's thinking blocks."""
        _call(tr, "deepseek-reasoner", "https://api.deepseek.com/v1",
              reasoning_content="let me work through this")
        llm = memory.only.llm
        assert llm.thinking_chars == len("let me work through this")
        assert llm.thinking_blocks == 1
        assert llm.usage.thinking_tokens is None   # NA — DeepSeek gives no count

    def test_reasoning_tokens_are_a_subset_of_output_not_an_addition(self, tr, memory):
        """OpenAI's reasoning_tokens live INSIDE completion_tokens. Adding them on
        top would double-count both the tokens and their cost."""
        _call(tr, "gpt-5", reasoning_effort="high", reasoning_tokens=30)
        usage = memory.only.llm.usage
        assert usage.output_tokens == 50            # the total
        assert usage.thinking_tokens == 30          # of which 30 were reasoning
        assert usage.total_tokens == 100 + 50       # NOT 100 + 50 + 30


class TestModelFamily:
    @pytest.mark.parametrize(
        "model,expected",
        [
            ("meta-llama/Llama-3.3-70B-Instruct", "llama"),
            ("deepseek-ai/DeepSeek-R1", "deepseek"),
            ("Qwen/Qwen3-32B", "qwen"),
            ("Qwen/QwQ-32B", "qwen"),
            ("mistralai/Mixtral-8x7B", "mixtral"),
            ("google/gemma-2-27b", "gemma"),
            ("microsoft/phi-4", "phi"),
            ("some-random-finetune", None),
        ],
    )
    def test_family_is_detected_from_messy_real_world_ids(self, model, expected):
        assert _model_family(model) == expected

    def test_family_is_metadata_only_never_used_for_pricing(self, tr, memory):
        """A wrong family guess must never become a wrong dollar figure. It is
        recorded for attribution; pricing keys on provider + model."""
        _call(tr, "deepseek-ai/DeepSeek-R1", VLLM)
        span = memory.only
        assert span.llm.request.reasoning_native["model_family"] == "deepseek"
        # Priced as `local` (self-hosted), not by family.
        assert span.llm.request.provider == "local"
        assert span.llm.cost.total == 0.0


class TestCanonicalPlusNative:
    def test_the_span_carries_both_views(self, tr, memory):
        """Canonical so a dashboard can group across providers; native so the
        span still says what was literally sent. Normalizing the native term away
        would make the span useless for reproducing the call."""
        _call(tr, "gpt-5", reasoning_effort="xhigh")
        req = memory.only.llm.request
        assert req.effort == "openai:xhigh"                   # canonical, namespaced
        assert "reasoning_effort" in req.reasoning_native     # native
        assert req.reasoning_native["reasoning_effort"] == "xhigh"

    def test_native_terms_reach_the_exporter(self, tr, memory):
        from tracer import semconv, to_otel_attributes

        _call(tr, "Qwen/Qwen3-32B", VLLM,
              extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        attrs = to_otel_attributes(memory.only)
        assert attrs[semconv.T_THINKING_MODE] == "enabled"
        # The native dict is JSON-encoded by the OTLP sanitizer rather than lost.
        assert semconv.T_REASONING_NATIVE in attrs


def test_no_reasoning_params_means_empty_native_not_a_guess():
    effort, mode, budget, native = _reasoning_from({"model": "gpt-4o"})
    assert (effort, mode, budget, native) == (None, None, None, {})
