"""Open-source / self-hosted models.

vLLM, Ollama, TGI, LM Studio, Together, Groq, Fireworks and OpenRouter all speak
the OpenAI wire protocol, so they need NO new adapter — they already flow through
the OpenAI instrumentor. What they do need is to be *labelled* correctly, or a
self-hosted Llama gets attributed to OpenAI on your cost dashboard and priced at
GPT rates.
"""

from __future__ import annotations

import openai
import pytest

from tracer.instrument.openai import _detect_provider, instrument, uninstrument
from tracer.pricing import default_table
from tracer.schema import TokenUsage


class _FakeResource:
    def __init__(self, base_url: str) -> None:
        self._client = type("C", (), {"base_url": base_url})()


class TestProviderDetection:
    @pytest.mark.parametrize(
        "base_url,expected",
        [
            ("https://api.openai.com/v1", "openai"),
            ("http://localhost:8000/v1", "local"),  # vLLM default
            ("http://127.0.0.1:11434/v1", "local"),  # Ollama default
            ("http://192.168.1.50:8000/v1", "local"),  # box on the LAN
            ("https://api.groq.com/openai/v1", "groq"),
            ("https://api.together.xyz/v1", "together"),
            ("https://openrouter.ai/api/v1", "openrouter"),
        ],
    )
    def test_backend_is_identified_from_base_url(self, base_url, expected):
        assert _detect_provider(_FakeResource(base_url)) == expected

    def test_an_unrecognized_host_is_labelled_rather_than_mislabelled_openai(self):
        """Better an honest 'openai-compatible:<host>' than a wrong 'openai'."""
        provider = _detect_provider(_FakeResource("https://llm.mycorp.internal/v1"))
        assert provider == "openai-compatible:llm.mycorp.internal"

    def test_detection_never_raises_on_a_weird_client(self):
        assert _detect_provider(None) == "openai"
        assert _detect_provider(object()) == "openai"


class TestSelfHostedPricing:
    def test_any_local_model_prices_at_zero_without_being_enumerated(self):
        """A `default` entry matches any model name, so you don't have to list
        every checkpoint you ever load into vLLM."""
        table = default_table()
        usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)

        cost = table.cost("local", "some-finetune-of-llama-3-70b", usage)

        assert cost is not None
        assert cost.total == 0.0

    def test_zero_is_honest_but_incomplete(self):
        """$0.00 is correct — you are not billed per token for your own GPU.

        It is NOT the same as 'free'. The real cost of self-hosted inference is
        GPU-hours, which this Cost model cannot express. That gap is documented
        in pricing.yaml rather than papered over with a made-up per-token rate.
        """
        table = default_table()
        cost = table.cost("local", "llama-3-70b", TokenUsage(output_tokens=10_000))
        assert cost.total == 0.0
        assert ("local", "llama-3-70b") not in table.unknown_models  # matched `default`


class TestEndToEnd:
    def test_a_vllm_call_is_traced_and_attributed_to_local(self, tr, memory):
        from openai.types.chat import ChatCompletion, ChatCompletionMessage
        from openai.types.chat.chat_completion import Choice
        from openai.types.completion_usage import CompletionUsage

        instrument()
        try:
            # Exactly how you point the OpenAI SDK at a local vLLM server.
            client = openai.OpenAI(
                base_url="http://localhost:8000/v1", api_key="not-needed"
            )
            client.chat.completions._post = lambda *a, **k: ChatCompletion(
                id="c1",
                object="chat.completion",
                created=0,
                model="meta-llama/Llama-3-70B",
                choices=[
                    Choice(
                        index=0,
                        finish_reason="stop",
                        message=ChatCompletionMessage(role="assistant", content="hi"),
                    )
                ],
                usage=CompletionUsage(
                    prompt_tokens=1_000, completion_tokens=200, total_tokens=1_200
                ),
            )

            client.chat.completions.create(
                model="meta-llama/Llama-3-70B",
                messages=[{"role": "user", "content": "hi"}],
            )
        finally:
            uninstrument()

        span = memory.only
        assert span.llm.request.provider == "local"  # NOT "openai"
        assert span.name == "local.chat.completions.create"
        assert span.llm.usage.output_tokens == 200
        assert span.llm.cost.total == 0.0  # your GPU, no per-token bill
