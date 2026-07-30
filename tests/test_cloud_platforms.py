"""Claude and GPT served through a cloud: Azure OpenAI, Azure AI Foundry,
Bedrock, Vertex.

The headline is that **none of these need a new adapter**. Every cloud client in
both SDKs subclasses the same resource class we already patch, so they are traced
the moment you call `instrument_all()`.

What they need is correct *attribution* and correct *pricing*, and both were
broken in ways that would have been invisible:

* every Azure resource minted its own provider string
  (`openai-compatible:<resource>.openai.azure.com`) — a cardinality bomb
* Bedrock's `anthropic.`-prefixed model IDs did not match the pricing table
* Azure's `model=` is a *deployment name*, not a model name
"""

from __future__ import annotations

import anthropic
import openai
import pytest

from tracer.instrument.anthropic import _detect_platform
from tracer.instrument.openai import _detect_provider
from tracer.pricing import PricingTable, default_table
from tracer.schema import TokenUsage


class _FakeResource:
    def __init__(self, client) -> None:
        self._client = client


class TestPlatformDetection:
    def test_every_anthropic_cloud_client_is_told_apart(self):
        """You cannot answer 'what are we spending on Bedrock?' if Bedrock spend
        is labelled 'anthropic'."""
        cases = [
            (anthropic.Anthropic(api_key="x"), "anthropic"),
            (
                anthropic.AnthropicFoundry(
                    api_key="x", base_url="https://r.services.ai.azure.com/anthropic/v1"
                ),
                "foundry",
            ),
            (
                anthropic.AnthropicBedrockMantle(
                    aws_region="us-east-1", aws_access_key="x", aws_secret_key="y"
                ),
                "bedrock",
            ),
        ]
        for client, expected in cases:
            assert _detect_platform(_FakeResource(client)) == expected

    def test_async_clients_are_detected_too(self):
        client = anthropic.AsyncAnthropicBedrockMantle(
            aws_region="us-east-1", aws_access_key="x", aws_secret_key="y"
        )
        assert _detect_platform(_FakeResource(client)) == "bedrock"

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://myres.openai.azure.com/openai/",
            "https://myres.services.ai.azure.com/",
            "https://myres.cognitiveservices.azure.com/",
        ],
    )
    def test_all_azure_resources_collapse_to_one_provider(self, endpoint):
        """The cardinality bug. The host embeds the RESOURCE name, so falling
        through to `openai-compatible:<host>` would mint a new provider string
        per Azure resource and shred any group-by-provider dashboard."""

        class C:
            base_url = endpoint

        assert _detect_provider(_FakeResource(C())) == "azure"


class TestModelNameNormalization:
    def test_bedrock_prefixed_model_ids_are_priced(self):
        """Bedrock serves Claude as `anthropic.claude-opus-4-8`. Same model,
        same rate — it must not come back as an unknown model."""
        table = default_table()
        usage = TokenUsage(input_tokens=1_000_000)

        direct = table.cost("anthropic", "claude-opus-4-8", usage)
        via_bedrock = table.cost("bedrock", "anthropic.claude-opus-4-8", usage)

        assert direct.total == pytest.approx(5.00)
        assert via_bedrock.total == pytest.approx(5.00)

    def test_vertex_snapshot_suffixes_are_stripped(self):
        """Vertex identifies models as `model@snapshot`."""
        table = default_table()
        cost = table.cost(
            "vertex", "claude-opus-4-8@20260101", TokenUsage(input_tokens=1_000_000)
        )
        assert cost is not None and cost.total == pytest.approx(5.00)

    def test_foundry_hosted_claude_is_priced_like_claude(self):
        table = default_table()
        cost = table.cost(
            "foundry", "claude-opus-4-8", TokenUsage(input_tokens=1_000_000)
        )
        assert cost.total == pytest.approx(5.00)

    def test_cache_multipliers_apply_on_every_cloud_not_just_the_direct_api(self):
        """Regression, and a nasty one.

        `rate_for` normalized foundry->anthropic internally, but `cost` looked the
        MULTIPLIERS up under the original provider. "foundry" has no multipliers
        block, so every multiplier silently defaulted to 1.0 and cache reads were
        billed at the FULL input rate — a 10x overcharge on the cached portion.

        The same call priced correctly on the direct API and ~5x too high on every
        cloud. That is the worst shape a bug can have: invisible unless you happen
        to compare the two.
        """
        table = default_table()
        # A heavily-cached agent call: 92k of a 100k prompt served from cache.
        usage = TokenUsage(
            input_tokens=8_000, cache_read_input_tokens=92_000, output_tokens=400
        )

        direct = table.cost("anthropic", "claude-opus-4-8", usage)
        expected = pytest.approx(
            8_000 * 5 / 1e6            # uncached input
            + 92_000 * 5 / 1e6 * 0.1   # cache read at ~0.1x
            + 400 * 25 / 1e6           # output
        )
        assert direct.total == expected

        # Same model, same tokens, served through a cloud -> same price.
        for cloud, model in (
            ("foundry", "claude-opus-4-8"),
            ("bedrock", "anthropic.claude-opus-4-8"),
            ("vertex", "claude-opus-4-8"),
        ):
            cost = table.cost(cloud, model, usage)
            assert cost is not None, cloud
            assert cost.total == expected, f"{cloud} mispriced"
            # And specifically: the cache read is NOT billed at full rate.
            assert cost.cache_read_cost == pytest.approx(92_000 * 5 / 1e6 * 0.1), cloud

    def test_azure_deployment_names_can_be_aliased_to_real_models(self):
        """On Azure OpenAI, `model=` is your DEPLOYMENT name — arbitrary, e.g.
        'my-gpt4-prod'. It can never match the pricing table on its own."""
        table = PricingTable.load()
        # Give the table a rate to find, since we ship no OpenAI rates.
        table._rates["openai"] = table._rates["anthropic"]

        usage = TokenUsage(input_tokens=1_000_000)
        assert table.cost("azure", "my-gpt4-prod", usage) is None  # unmatched

        table.register_model_alias("azure", "my-gpt4-prod", "claude-opus-4-8")
        cost = table.cost("azure", "my-gpt4-prod", usage)

        assert cost is not None and cost.total == pytest.approx(5.00)


class TestEndToEnd:
    def test_foundry_hosted_claude_is_traced_with_no_extra_adapter(self, tr, memory):
        """AnthropicFoundry subclasses the same Messages resource we patch, so
        it is instrumented already. Nothing to write."""
        from anthropic.types import Message, TextBlock, Usage

        from tracer.instrument.anthropic import instrument, uninstrument

        instrument()
        try:
            client = anthropic.AnthropicFoundry(
                api_key="x", base_url="https://r.services.ai.azure.com/anthropic/v1"
            )
            client.messages._post = lambda *a, **k: Message(
                id="m",
                type="message",
                role="assistant",
                model="claude-opus-4-8",
                content=[TextBlock(type="text", text="hi")],
                stop_reason="end_turn",
                stop_sequence=None,
                usage=Usage(
                    input_tokens=1_000_000,
                    output_tokens=0,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                ),
            )
            client.messages.create(
                model="claude-opus-4-8",
                max_tokens=10,
                messages=[{"role": "user", "content": "hi"}],
            )
        finally:
            uninstrument()

        span = memory.only
        assert span.name == "foundry.messages.create"
        assert span.llm.request.provider == "foundry"  # attributable
        assert span.llm.cost.total == pytest.approx(5.00)  # and still priced
