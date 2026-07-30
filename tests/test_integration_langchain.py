"""LangChain + LangGraph, driven through the real framework — not mocks.

The single most important assertion in this file is
``TestNoDoubleCounting::test_llm_calls_are_not_recorded_twice``. If the adapter and
the SDK patch both record an LLM call, you get two spans and **double the cost** —
a bug that presents as a 2x pricing regression and is horrible to trace back.
"""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool as lc_tool

import tracer
from tracer.integrations.langchain import TracerCallbackHandler, _provider_from
from tracer.types import SpanKind, SpanStatus


@pytest.fixture
def handler(tr):
    return TracerCallbackHandler()


def _cfg(handler):
    return {"callbacks": [handler]}


class TestChains:
    def test_a_real_chain_produces_a_span_tree(self, handler, memory):
        prompt = ChatPromptTemplate.from_template("Say hi to {name}")
        model = FakeListChatModel(responses=["hello!"])
        chain = prompt | model | StrOutputParser()

        out = chain.invoke({"name": "alice"}, config=_cfg(handler))

        assert out == "hello!"  # the chain's behaviour is untouched
        assert memory.spans, "no spans captured"

        # Everything shares one trace, and the tree is connected.
        trace_ids = {s.trace_id for s in memory.spans}
        assert len(trace_ids) == 1

        by_id = {s.span_id: s for s in memory.spans}
        roots = [s for s in memory.spans if s.parent_span_id is None]
        assert len(roots) == 1, "a chain should have exactly one root"
        for s in memory.spans:
            if s.parent_span_id:
                assert s.parent_span_id in by_id, "orphaned span — broken tree"

    def test_nested_runnables_nest_as_spans(self, handler, memory):
        inner = RunnableLambda(lambda x: x + 1).with_config(run_name="inner")
        outer = RunnableLambda(lambda x: inner.invoke(x) * 2).with_config(
            run_name="outer"
        )

        assert outer.invoke(3, config=_cfg(handler)) == 8

        names = [s.name for s in memory.spans]
        assert "inner" in names and "outer" in names

        outer_span = next(s for s in memory.spans if s.name == "outer")
        inner_span = next(s for s in memory.spans if s.name == "inner")
        assert inner_span.parent_span_id == outer_span.span_id

    def test_a_failing_chain_is_recorded_and_the_error_still_raises(
        self, handler, memory
    ):
        def boom(_):
            raise ValueError("nope")

        with pytest.raises(ValueError):
            RunnableLambda(boom).with_config(run_name="boom").invoke(
                1, config=_cfg(handler)
            )

        errored = [s for s in memory.spans if s.status is SpanStatus.ERROR]
        assert errored and "nope" in errored[0].error.message


class TestTools:
    def test_tool_calls_become_tool_spans(self, handler, memory):
        @lc_tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        assert add.invoke({"a": 2, "b": 3}, config=_cfg(handler)) == 5

        tools = [s for s in memory.spans if s.kind is SpanKind.TOOL]
        assert len(tools) == 1
        assert tools[0].tool.tool_name == "add"
        assert tools[0].tool.arguments == {"a": 2, "b": 3}


class TestNoDoubleCounting:
    """The bug this whole design exists to prevent."""

    def test_llm_calls_are_not_recorded_twice(self, tr, memory, monkeypatch):
        """With the Anthropic SDK instrumented, an `auto` handler must NOT also
        build an LLM span — otherwise every call is counted twice and cost doubles.
        """
        import anthropic
        from anthropic.types import Message, TextBlock, Usage

        from tracer.instrument.anthropic import instrument, uninstrument

        instrument()
        try:
            handler = TracerCallbackHandler(capture_llm="auto")
            client = anthropic.Anthropic(api_key="x")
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

            # A chain whose body calls the instrumented SDK directly — which is
            # exactly what ChatAnthropic does under the hood.
            def call_llm(_):
                client.messages.create(
                    model="claude-opus-4-8",
                    max_tokens=10,
                    messages=[{"role": "user", "content": "hi"}],
                )
                return "done"

            RunnableLambda(call_llm).with_config(run_name="chain").invoke(
                1, config=_cfg(handler)
            )
        finally:
            uninstrument()

        llm_spans = [s for s in memory.spans if s.kind is SpanKind.LLM]
        assert len(llm_spans) == 1, f"double-counted: {len(llm_spans)} LLM spans"

        # Exactly one charge, at the real rate.
        total_cost = sum(s.llm.cost.total for s in llm_spans)
        assert total_cost == pytest.approx(5.00)

        # And it nests under the chain rather than dangling at the root.
        chain_span = next(s for s in memory.spans if s.name == "chain")
        assert llm_spans[0].parent_span_id == chain_span.span_id

    def test_an_uninstrumented_provider_still_gets_an_llm_span(self, tr, memory):
        """`auto` must not mean 'never'. If nobody else is tracing the provider,
        the framework callback is better than a hole in the trace."""
        handler = TracerCallbackHandler(capture_llm="auto")
        model = FakeListChatModel(responses=["hi"])

        model.invoke("hello", config=_cfg(handler))

        llm_spans = [s for s in memory.spans if s.kind is SpanKind.LLM]
        assert len(llm_spans) == 1
        # And we flag that the numbers came from the framework, not the SDK.
        assert llm_spans[0].attributes["tracer.usage.from_framework"] is True

    def test_capture_llm_false_never_creates_llm_spans(self, tr, memory):
        handler = TracerCallbackHandler(capture_llm=False)
        FakeListChatModel(responses=["hi"]).invoke("hello", config=_cfg(handler))
        assert not [s for s in memory.spans if s.kind is SpanKind.LLM]


class TestProviderDetection:
    @pytest.mark.parametrize(
        "path,expected",
        [
            (["langchain", "chat_models", "anthropic", "ChatAnthropic"], "anthropic"),
            (["langchain", "chat_models", "openai", "ChatOpenAI"], "openai"),
            (["langchain_google_genai", "ChatGoogleGenerativeAI"], "google"),
            (["langchain_ollama", "ChatOllama"], "local"),
            (["langchain", "chat_models", "cohere", "ChatCohere"], "cohere"),
        ],
    )
    def test_provider_is_read_from_the_class_path(self, path, expected):
        assert _provider_from({"id": path}, {}) == expected


class TestLangGraph:
    """LangGraph needs no separate adapter — it runs on LangChain's callbacks."""

    def test_a_real_graph_is_traced_by_the_same_handler(self, handler, memory):
        pytest.importorskip("langgraph")
        from typing import TypedDict

        from langgraph.graph import END, START, StateGraph

        class S(TypedDict):
            value: int
            log: list

        def plan(state: S) -> S:
            return {"value": state["value"] + 1, "log": state["log"] + ["plan"]}

        def act(state: S) -> S:
            return {"value": state["value"] * 2, "log": state["log"] + ["act"]}

        g = StateGraph(S)
        g.add_node("plan", plan)
        g.add_node("act", act)
        g.add_edge(START, "plan")
        g.add_edge("plan", "act")
        g.add_edge("act", END)
        app = g.compile()

        out = app.invoke({"value": 3, "log": []}, config=_cfg(handler))

        assert out["value"] == 8  # graph behaviour untouched
        assert out["log"] == ["plan", "act"]

        names = [s.name for s in memory.spans]
        assert "plan" in names and "act" in names, f"graph nodes missing: {names}"

        # Single connected trace.
        assert len({s.trace_id for s in memory.spans}) == 1
        by_id = {s.span_id: s for s in memory.spans}
        for s in memory.spans:
            if s.parent_span_id:
                assert s.parent_span_id in by_id
