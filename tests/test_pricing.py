from datetime import date

import pytest

from tracer import CacheTTL, PricingTable, TokenUsage, default_table


@pytest.fixture
def table() -> PricingTable:
    return default_table()


def test_rate_lookup_is_date_versioned(table):
    """Sonnet 5 runs introductory pricing through 2026-08-31, then reverts.

    This is the table's canary: if date selection is wrong, this prices wrong.
    """
    intro = table.rate_for("anthropic", "claude-sonnet-5", date(2026, 7, 13))
    assert (intro.input, intro.output) == (2.00, 10.00)

    listed = table.rate_for("anthropic", "claude-sonnet-5", date(2026, 9, 1))
    assert (listed.input, listed.output) == (3.00, 15.00)

    # The boundary belongs to the intro period.
    last_intro = table.rate_for("anthropic", "claude-sonnet-5", date(2026, 8, 31))
    assert last_intro.input == 2.00


def test_rate_before_any_known_entry_is_none(table):
    """We refuse to guess. A missing number beats a wrong one."""
    assert table.rate_for("anthropic", "claude-opus-4-8", date(2020, 1, 1)) is None


def test_unknown_model_fails_open(table):
    """An unknown model must never raise — observability cannot crash the app."""
    assert table.cost("anthropic", "gpt-9-imaginary", TokenUsage()) is None
    assert ("anthropic", "gpt-9-imaginary") in table.unknown_models


def test_basic_cost(table):
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = table.cost("anthropic", "claude-opus-4-8", usage, as_of=date(2026, 7, 13))
    assert cost.input_cost == pytest.approx(5.00)
    assert cost.output_cost == pytest.approx(25.00)
    assert cost.total == pytest.approx(30.00)


def test_cache_read_is_ten_times_cheaper(table):
    """The whole point of tracking cache tokens separately."""
    uncached = TokenUsage(input_tokens=1_000_000)
    cached = TokenUsage(cache_read_input_tokens=1_000_000)

    c_uncached = table.cost("anthropic", "claude-opus-4-8", uncached, as_of=date(2026, 7, 13))
    c_cached = table.cost("anthropic", "claude-opus-4-8", cached, as_of=date(2026, 7, 13))

    assert c_uncached.total == pytest.approx(5.00)
    assert c_cached.total == pytest.approx(0.50)


def test_cache_write_multiplier_depends_on_ttl(table):
    five_min = TokenUsage(
        cache_creation_input_tokens=1_000_000, cache_ttl=CacheTTL.FIVE_MINUTES
    )
    one_hour = TokenUsage(
        cache_creation_input_tokens=1_000_000, cache_ttl=CacheTTL.ONE_HOUR
    )

    c5 = table.cost("anthropic", "claude-opus-4-8", five_min, as_of=date(2026, 7, 13))
    c1h = table.cost("anthropic", "claude-opus-4-8", one_hour, as_of=date(2026, 7, 13))

    assert c5.cache_write_cost == pytest.approx(5.00 * 1.25)
    assert c1h.cache_write_cost == pytest.approx(5.00 * 2.0)


def test_ignoring_cache_multipliers_would_misprice_by_an_order_of_magnitude(table):
    """Regression guard for the bug this whole design exists to prevent.

    A heavily-cached agent call: 190k read from cache, 10k fresh. A naive engine
    that treats all input tokens at base rate reports ~10x the true input cost.
    """
    usage = TokenUsage(
        input_tokens=10_000,
        cache_read_input_tokens=190_000,
        output_tokens=1_000,
    )
    cost = table.cost("anthropic", "claude-opus-4-8", usage, as_of=date(2026, 7, 13))

    naive_input = usage.total_input_tokens * 5.00 / 1_000_000  # $1.00
    real_input = cost.input_cost + cost.cache_read_cost  # $0.05 + $0.095

    assert naive_input == pytest.approx(1.00)
    assert real_input == pytest.approx(0.145)
    assert naive_input / real_input > 6


def test_batch_halves_cost(table):
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = table.cost(
        "anthropic", "claude-opus-4-8", usage, as_of=date(2026, 7, 13), batch=True
    )
    assert cost.total == pytest.approx(15.00)


# --------------------------------------------------------------------------
# OpenAI / Gemini pricing, and the name-normalization that makes real API
# model ids match the family rows in the table.
# --------------------------------------------------------------------------
AS_OF = date(2026, 7, 13)


def test_openai_gpt_4o_is_priced(table):
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = table.cost("openai", "gpt-4o", usage, as_of=AS_OF)
    assert cost.input_cost == pytest.approx(2.50)
    assert cost.output_cost == pytest.approx(10.00)


def test_openai_dated_snapshot_is_normalized_to_the_family(table):
    """OpenAI's response model is a dated snapshot; the table keys on the family.
    Without stripping the date this call would be reported as an unknown model."""
    rate = table.rate_for("openai", "gpt-4o-2024-11-20", AS_OF)
    assert rate is not None
    assert (rate.input, rate.output) == (2.50, 10.00)
    assert ("openai", "gpt-4o-2024-11-20") not in table.unknown_models


def test_openai_cached_input_is_half_price(table):
    cached = TokenUsage(cache_read_input_tokens=1_000_000)
    cost = table.cost("openai", "gpt-4o", cached, as_of=AS_OF)
    assert cost.cache_read_cost == pytest.approx(2.50 * 0.5)


def test_azure_prices_through_the_openai_alias_with_correct_multipliers(table):
    """A heavily-cached Azure call must apply openai's 0.5 cache-read multiplier,
    not silently default it to 1.0 — the cloud-mispricing bug this guards."""
    usage = TokenUsage(input_tokens=10_000, cache_read_input_tokens=190_000)
    azure = table.cost("azure", "gpt-4o", usage, as_of=AS_OF)
    openai = table.cost("openai", "gpt-4o", usage, as_of=AS_OF)
    assert azure.total == pytest.approx(openai.total)
    # cache read priced at 0.5x, not 1.0x
    assert azure.cache_read_cost == pytest.approx(190_000 * 2.50 / 1_000_000 * 0.5)


def test_gemini_is_priced_and_cached_input_is_quarter_price(table):
    # Sub-128k prompt so this exercises the BASE tier and the cache discount,
    # not the prompt-size cliff (which has its own tests below).
    usage = TokenUsage(input_tokens=100_000, output_tokens=100_000)
    cost = table.cost("google", "gemini-1.5-pro", usage, as_of=AS_OF)
    assert cost.input_cost == pytest.approx(100_000 * 1.25 / 1_000_000)
    assert cost.output_cost == pytest.approx(100_000 * 5.00 / 1_000_000)

    cached = TokenUsage(cache_read_input_tokens=100_000)
    c = table.cost("google", "gemini-1.5-pro", cached, as_of=AS_OF)
    assert c.cache_read_cost == pytest.approx(100_000 * 1.25 / 1_000_000 * 0.25)


def test_gemini_revision_suffix_is_aliased_to_the_family(table):
    """Gemini's `-002` revision is not a date, so it is handled by an explicit
    model alias rather than the snapshot stripper."""
    rate = table.rate_for("google", "gemini-1.5-pro-002", AS_OF)
    assert rate is not None
    assert rate.input == 1.25


def test_still_fails_open_for_an_unpriced_provider(table):
    """Populating OpenAI/Gemini must not accidentally price the unpriced tail."""
    assert table.cost("mistral", "mistral-large-latest", TokenUsage()) is None


# --------------------------------------------------------------------------
# Prompt-size tiers. Gemini charges a higher rate once the prompt crosses a
# threshold — a cliff that re-rates the WHOLE call, not a marginal bracket.
# --------------------------------------------------------------------------
def test_gemini_prices_the_base_tier_below_the_threshold(table):
    """100k prompt on gemini-1.5-pro is under the 128k cliff -> base tier."""
    usage = TokenUsage(input_tokens=100_000, output_tokens=1_000)
    cost = table.cost("google", "gemini-1.5-pro", usage, as_of=AS_OF)
    assert cost.input_cost == pytest.approx(100_000 * 1.25 / 1_000_000)
    assert cost.output_cost == pytest.approx(1_000 * 5.00 / 1_000_000)


def test_gemini_jumps_to_the_high_tier_above_the_threshold(table):
    """200k prompt crosses 128k -> the ENTIRE call is billed at the high band,
    input AND output, not just the tokens above the line."""
    usage = TokenUsage(input_tokens=200_000, output_tokens=1_000)
    cost = table.cost("google", "gemini-1.5-pro", usage, as_of=AS_OF)
    assert cost.input_cost == pytest.approx(200_000 * 2.50 / 1_000_000)   # 2.50, not 1.25
    assert cost.output_cost == pytest.approx(1_000 * 10.00 / 1_000_000)   # 10.00, not 5.00


def test_the_tier_boundary_is_inclusive_of_the_base_band(table):
    """Exactly 128k tokens stays in the base tier."""
    at = table.rate_for("google", "gemini-1.5-pro", AS_OF).tier_for(128_000)
    over = table.rate_for("google", "gemini-1.5-pro", AS_OF).tier_for(128_001)
    assert at.input == 1.25
    assert over.input == 2.50


def test_cached_tokens_count_toward_the_prompt_size_threshold(table):
    """The cliff is on CONTEXT length, which caching does not shrink: a 200k
    prompt that is 95% cache-read still lands in the high tier."""
    usage = TokenUsage(input_tokens=10_000, cache_read_input_tokens=190_000)
    cost = table.cost("google", "gemini-1.5-pro", usage, as_of=AS_OF)
    # high-tier input rate (2.50), cache read at 0.25x
    assert cost.input_cost == pytest.approx(10_000 * 2.50 / 1_000_000)
    assert cost.cache_read_cost == pytest.approx(190_000 * 2.50 / 1_000_000 * 0.25)


def test_a_flat_model_is_unaffected_by_prompt_size(table):
    """gpt-4o has no tier: a 1M-token prompt prices at the same rate as a tiny one."""
    small = table.cost("openai", "gpt-4o", TokenUsage(input_tokens=1_000), as_of=AS_OF)
    huge = table.cost("openai", "gpt-4o", TokenUsage(input_tokens=1_000_000), as_of=AS_OF)
    assert small.input_cost == pytest.approx(1_000 * 2.50 / 1_000_000)
    assert huge.input_cost == pytest.approx(1_000_000 * 2.50 / 1_000_000)


def test_2_5_pro_tier_boundary_is_200k(table):
    rate = table.rate_for("google", "gemini-2.5-pro", AS_OF)
    assert rate.tier_for(200_000).input == 1.25
    assert rate.tier_for(200_001).input == 2.50
