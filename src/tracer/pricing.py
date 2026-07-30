"""Cost engine: turn a :class:`TokenUsage` into a :class:`Cost`.

Two properties matter more than anything else here.

**Date-aware.** Rates are looked up by the call's timestamp, not by "now". A
cost report run today over last quarter's traces must use last quarter's rates,
and introductory pricing must expire on schedule.

**Fail-open.** An unknown model returns ``None``, never raises. Observability
that crashes the app it observes is worse than no observability. Unknown models
are recorded so they can be surfaced as a metric rather than a stack trace.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml

from .schema import Cost, TokenUsage
from .types import CacheTTL

log = logging.getLogger(__name__)

_DEFAULT_TABLE = Path(__file__).parent / "data" / "pricing.yaml"

# Per 1M tokens.
_PER_TOKEN = 1_000_000


class Tier:
    """One prompt-size band of a rate.

    Its rates apply when the prompt (``total_input_tokens``) is at or below
    ``max_prompt_tokens``. ``None`` is the unbounded top band. This models the
    way Gemini prices: a *cliff* on prompt size that sets the rate for the whole
    call — not a marginal bracket where only the tokens above the line cost more.
    """

    __slots__ = ("max_prompt_tokens", "input", "output")

    def __init__(
        self, max_prompt_tokens: int | None, input_: float, output: float
    ) -> None:
        self.max_prompt_tokens = max_prompt_tokens
        self.input = input_
        self.output = output


class ModelRate:
    """The rate for one model, effective from a given date.

    Most models are a single flat rate. Some (Gemini) charge a higher rate once
    the prompt crosses a token threshold, so a rate holds one or more
    :class:`Tier` bands. The ``input``/``output`` convenience properties return
    the base (lowest) band, which for a flat model is the only band.
    """

    __slots__ = ("effective", "tiers")

    def __init__(self, effective: date, tiers: list[Tier]) -> None:
        self.effective = effective
        # Ascending by threshold; the unbounded band (None) sorts last, so a
        # linear scan in `tier_for` finds the smallest band that still fits.
        self.tiers = sorted(
            tiers, key=lambda t: (t.max_prompt_tokens is None, t.max_prompt_tokens or 0)
        )

    def tier_for(self, prompt_tokens: int) -> Tier:
        """The band a prompt of this size is billed under."""
        for tier in self.tiers:
            if tier.max_prompt_tokens is None or prompt_tokens <= tier.max_prompt_tokens:
                return tier
        return self.tiers[-1]

    @property
    def input(self) -> float:
        return self.tiers[0].input

    @property
    def output(self) -> float:
        return self.tiers[0].output


class PricingTable:
    """Versioned pricing, loaded from YAML.

    Load once and reuse — the table is immutable at runtime.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self._multipliers: dict[str, dict[str, float]] = {}
        self._rates: dict[str, dict[str, list[ModelRate]]] = {}
        self._model_aliases: dict[str, dict[str, str]] = {}
        self._unknown_models: set[tuple[str, str]] = set()

        # Same model, different platform, different ID. Bedrock serves Claude as
        # `anthropic.claude-opus-4-8`; Vertex uses `claude-opus-4-5@20251101`.
        # A cloud-hosted model must not be treated as an unknown model.
        self._provider_aliases: dict[str, str] = raw.get("provider_aliases") or {}

        for provider, pdata in (raw.get("providers") or {}).items():
            self._multipliers[provider] = pdata.get("multipliers") or {}
            self._model_aliases[provider] = pdata.get("model_aliases") or {}
            models: dict[str, list[ModelRate]] = {}
            for model, entries in (pdata.get("models") or {}).items():
                rates = [
                    ModelRate(effective=_as_date(e["effective"]), tiers=_tiers_from(e))
                    for e in entries
                ]
                # Sorted ascending so lookup can scan for the latest entry that
                # is already in effect.
                rates.sort(key=lambda r: r.effective)
                models[model] = rates
            self._rates[provider] = models

    # -- name normalization ------------------------------------------------

    def register_model_alias(self, provider: str, alias: str, model: str) -> None:
        """Map a deployment/alias name onto a real model.

        **This is what Azure users need.** On Azure OpenAI the ``model`` argument
        is your *deployment name* — arbitrary, e.g. ``"my-gpt4-prod"`` — not a
        model name, so it can never match the pricing table on its own::

            table.register_model_alias("azure", "my-gpt4-prod", "gpt-4o")

        (Azure's *response* usually carries the real model name, and the cost
        processor prefers the response model, so this is often unnecessary. It
        is the escape hatch for when it isn't — and for streamed calls, where
        there may be no response model at all.)
        """
        self._model_aliases.setdefault(provider, {})[alias] = model

    def _normalize(self, provider: str, model: str) -> tuple[str, str]:
        """Resolve a (provider, model) pair to something the table can price."""
        # Model aliases are looked up under the ORIGINAL provider first, before
        # the provider alias is applied. Order matters: a user registers an Azure
        # deployment under "azure", but `azure` resolves to `openai` for rates —
        # so resolving the provider first would look for the alias under "openai"
        # and never find it.
        alias = self._model_aliases.get(provider, {}).get(model)

        provider = self._provider_aliases.get(provider, provider)
        if alias is None:
            alias = self._model_aliases.get(provider, {}).get(model)
        if alias:
            return provider, alias

        # Bedrock prefixes the provider onto the model ID.
        if model.startswith("anthropic."):
            model = model[len("anthropic.") :]
        # Vertex uses `model@snapshot`.
        if "@" in model:
            model = model.split("@", 1)[0]
        # OpenAI returns a DATED SNAPSHOT in the response model, e.g.
        # "gpt-4o-2024-11-20", while the table keys on the family ("gpt-4o").
        # The cost processor prefers the response model, so without this a real
        # OpenAI call would be priced against the snapshot id and reported
        # unknown even though the family is in the table. Strip a trailing ISO
        # date only: Anthropic snapshots are `@`-suffixed and Gemini's `-002`
        # revision is not a date, so neither is touched.
        model = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)

        return provider, model

    @classmethod
    def load(cls, path: str | Path | None = None) -> "PricingTable":
        path = Path(path) if path else _DEFAULT_TABLE
        with open(path) as fh:
            return cls(yaml.safe_load(fh))

    @property
    def unknown_models(self) -> set[tuple[str, str]]:
        """(provider, model) pairs we were asked to price but could not.

        Surface this as a metric. A model appearing here means its cost is
        missing from every dashboard, silently.
        """
        return set(self._unknown_models)

    def rate_for(
        self, provider: str, model: str, as_of: date | datetime | None = None
    ) -> ModelRate | None:
        """The rate in effect for ``model`` at ``as_of``. None if unknown."""
        if isinstance(as_of, datetime):
            as_of = as_of.date()
        as_of = as_of or date.today()

        # Resolve platform-mangled IDs and deployment aliases before lookup, so
        # a Bedrock- or Azure-hosted model is priced rather than reported unknown.
        provider, model = self._normalize(provider, model)

        models = self._rates.get(provider, {})
        rates = models.get(model)

        # A provider may define a `default` entry that matches any model name.
        # Self-hosted inference needs this: you should not have to enumerate
        # every local checkpoint you ever load just to get a $0.00 cost.
        if not rates:
            rates = models.get("default")

        if not rates:
            self._unknown_models.add((provider, model))
            log.warning(
                "No pricing for %s/%s — cost will be omitted for this call. "
                "Add it to pricing.yaml to get cost on these spans.",
                provider,
                model,
            )
            return None

        in_effect = [r for r in rates if r.effective <= as_of]
        if not in_effect:
            # Priced call predates every rate we know about. Refusing to guess
            # is the right call — a wrong number is worse than a missing one.
            log.warning(
                "No pricing for %s/%s effective on or before %s.",
                provider,
                model,
                as_of,
            )
            return None
        return in_effect[-1]

    def multiplier(self, provider: str, name: str, default: float = 1.0) -> float:
        return float(self._multipliers.get(provider, {}).get(name, default))

    def cost(
        self,
        provider: str,
        model: str,
        usage: TokenUsage,
        *,
        as_of: date | datetime | None = None,
        batch: bool = False,
    ) -> Cost | None:
        """Price one call. Returns None for an unknown model rather than raising."""
        # Normalize ONCE, here, and use the result for BOTH the rate and the
        # multipliers.
        #
        # The bug this prevents: `rate_for` used to normalize internally while
        # `cost` looked multipliers up under the *original* provider. A
        # Foundry/Bedrock/Vertex/Azure call therefore found no multipliers block,
        # silently defaulted every multiplier to 1.0, and billed cache reads at
        # the FULL input rate — a 10x overcharge on the cached portion, and ~5x
        # on a typical heavily-cached agent call. It priced correctly on the
        # direct API and wrongly on every cloud, which is the worst possible
        # shape for a bug: invisible unless you compare the two.
        provider, model = self._normalize(provider, model)

        rate = self.rate_for(provider, model, as_of)
        if rate is None:
            return None

        # The prompt size decides the pricing band, and it is the WHOLE prompt —
        # fresh input plus cached-read plus cache-write tokens — because the
        # threshold is on context length, which caching does not shrink. For a
        # flat model there is one band and this is a no-op.
        tier = rate.tier_for(usage.total_input_tokens)

        cache_write_key = (
            "cache_write_1h"
            if usage.cache_ttl == CacheTTL.ONE_HOUR
            else "cache_write_5m"
        )
        m_read = self.multiplier(provider, "cache_read")
        m_write = self.multiplier(provider, cache_write_key)
        m_batch = self.multiplier(provider, "batch") if batch else 1.0

        in_rate = tier.input / _PER_TOKEN
        out_rate = tier.output / _PER_TOKEN

        return Cost(
            input_cost=usage.input_tokens * in_rate * m_batch,
            output_cost=usage.output_tokens * out_rate * m_batch,
            cache_write_cost=(
                usage.cache_creation_input_tokens * in_rate * m_write * m_batch
            ),
            cache_read_cost=(
                usage.cache_read_input_tokens * in_rate * m_read * m_batch
            ),
        )


def _tiers_from(entry: dict[str, Any]) -> list[Tier]:
    """Parse a rate entry into tiers.

    A flat entry (``input``/``output`` at the top level) becomes a single
    unbounded tier. A tiered entry lists ``tiers``, each with the prompt-size
    ceiling it applies up to (the last one omits ``max_prompt_tokens`` — it is
    the unbounded band above the highest threshold).
    """
    if "tiers" in entry:
        return [
            Tier(
                max_prompt_tokens=t.get("max_prompt_tokens"),
                input_=float(t["input"]),
                output=float(t["output"]),
            )
            for t in entry["tiers"]
        ]
    return [Tier(None, float(entry["input"]), float(entry["output"]))]


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


_default: PricingTable | None = None


def default_table() -> PricingTable:
    """The process-wide table, loaded lazily from the bundled YAML."""
    global _default
    if _default is None:
        _default = PricingTable.load()
    return _default
