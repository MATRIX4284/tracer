"""Auto-instrumentation entry points.

``instrument_all()`` patches every provider SDK it can find and quietly skips the
ones that are not installed, so a user with only `anthropic` never has to think
about OpenAI.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def instrument_anthropic() -> None:
    from .anthropic import instrument

    instrument()


def instrument_openai() -> None:
    """Covers OpenAI *and* every OpenAI-compatible backend — vLLM, Ollama,
    Together, Groq, Fireworks, OpenRouter, LM Studio. The real provider is
    detected from the client's base_url; no separate adapter is needed."""
    from .openai import instrument

    instrument()


def instrument_gemini() -> None:
    from .gemini import instrument

    instrument()


def instrument_all() -> None:
    """Patch every supported SDK that is installed. Safe to call more than once."""
    for name, fn in (
        ("anthropic", instrument_anthropic),
        ("openai", instrument_openai),
        ("gemini", instrument_gemini),
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            # A failure to instrument must never stop the application booting.
            log.warning("Tracer: could not instrument %s: %s", name, exc)


def is_instrumented(provider: str) -> bool:
    """Is this provider's SDK already patched?

    The framework adapters ask this before creating an LLM span of their own.
    If the SDK is patched, it will already produce a span for that call — with
    the *real* usage object, including cache tokens the framework never surfaces
    — and a second span from the callback would double-count both the call and
    its cost.
    """
    try:
        if provider in ("anthropic", "bedrock", "vertex", "foundry", "aws"):
            from . import anthropic as _a

            return _a._patched
        if provider in ("openai", "azure", "local", "groq", "together"):
            from . import openai as _o

            return _o._patched
        if provider in ("google", "gemini"):
            from . import gemini as _g

            return _g._patched
    except Exception:  # noqa: BLE001
        return False
    return False


def uninstrument_all() -> None:
    from .anthropic import uninstrument as un_anthropic
    from .gemini import uninstrument as un_gemini
    from .openai import uninstrument as un_openai

    for fn in (un_anthropic, un_openai, un_gemini):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer: could not uninstrument: %s", exc)


__all__ = [
    "instrument_all",
    "instrument_anthropic",
    "instrument_gemini",
    "instrument_openai",
    "is_instrumented",
    "uninstrument_all",
]
