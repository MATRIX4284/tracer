"""Framework adapters.

The rule that governs all of them: **adapters own structure, the SDK patch owns
the LLM call.**

`instrument_all()` already traces every Anthropic / OpenAI / Gemini call with the
real provider usage object — including the cache-token breakdown that no framework
callback exposes. An adapter that *also* built an LLM span would produce two spans
per call and double the reported cost. So adapters contribute the chain, graph
node, agent, task, tool and retriever spans, and the LLM spans nest inside them.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


def install_langchain(capture_llm: str | bool = "auto") -> Any:
    """Register the handler globally, so you never pass `callbacks=` anywhere.

    Also covers **LangGraph** — it runs on LangChain's callback system, so its
    nodes and tool calls arrive as ordinary chain/tool events.
    """
    from langchain_core.callbacks import BaseCallbackManager  # noqa: F401
    from langchain_core.globals import set_debug  # noqa: F401
    from langchain_core.tracers.context import register_configure_hook

    from .langchain import TracerCallbackHandler

    handler = TracerCallbackHandler(capture_llm=capture_llm)

    # LangChain's own extension point for "always attach this handler".
    import contextvars

    var: contextvars.ContextVar[Any] = contextvars.ContextVar(
        "tracer_langchain_handler", default=handler
    )
    register_configure_hook(var, inheritable=True)
    log.debug("Tracer: installed LangChain/LangGraph callback handler.")
    return handler


def install_crewai() -> Any:
    from .crewai import install

    return install()


def __getattr__(name: str) -> Any:
    # Lazy, so importing tracer never requires langchain or crewai.
    if name == "TracerCallbackHandler":
        from .langchain import TracerCallbackHandler

        return TracerCallbackHandler
    if name == "TracerCrewListener":
        from .crewai import TracerCrewListener

        return TracerCrewListener
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TracerCallbackHandler",
    "TracerCrewListener",
    "install_crewai",
    "install_langchain",
]
