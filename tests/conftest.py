from __future__ import annotations

import pytest

import tracer
from tracer.core import Tracer, set_tracer
from tracer.schema import Span


class MemoryExporter:
    """Collects spans in-process so tests can assert on what was exported."""

    def __init__(self) -> None:
        self.spans: list[Span] = []

    def export(self, spans: list[Span]) -> None:
        self.spans.extend(spans)

    def shutdown(self) -> None:
        pass

    # -- helpers ----------------------------------------------------------

    def by_kind(self, kind) -> list[Span]:
        return [s for s in self.spans if s.kind is kind]

    @property
    def only(self) -> Span:
        assert len(self.spans) == 1, f"expected exactly 1 span, got {len(self.spans)}"
        return self.spans[0]


@pytest.fixture
def memory() -> MemoryExporter:
    return MemoryExporter()


@pytest.fixture
def tr(memory: MemoryExporter):
    """A tracer that exports synchronously into memory.

    Deliberately bypasses BatchingExporter: the batching/threading behaviour is
    tested on its own in test_exporters.py, and mixing it into every other test
    would only add flakiness.
    """
    t = Tracer(exporters=[memory], environment="test")
    # Swap the fan-out for the raw exporter so export is immediate.
    from tracer.exporters.base import FanOutExporter

    t._exporter = FanOutExporter([memory])
    set_tracer(t)
    yield t
    set_tracer(Tracer(exporters=[], enabled=False))


@pytest.fixture(autouse=True)
def _clean_context():
    """Reset context between tests so a leaked span can't parent the next test."""
    import tracer.context as ctx

    token = ctx.set_current(None)
    yield
    ctx.reset(token)
