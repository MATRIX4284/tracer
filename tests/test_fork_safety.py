"""Fork safety: the export worker must survive into forked children.

The deployment this guards is the common one — gunicorn/uvicorn/celery run the
app in *forked worker processes*. A child inherits the parent's memory but not
its threads, so a BatchingExporter built before the fork has a dead worker in
every child: spans enqueue and never drain. `os.register_at_fork` re-arms each
live exporter in the child.

These tests actually `os.fork()`. The child does its work and calls `os._exit`
so it never re-enters pytest teardown or the inherited atexit handlers.
"""

from __future__ import annotations

import os

import pytest

from tracer.exporters.base import BatchConfig, BatchingExporter
from tracer.schema import Span
from tracer.types import SpanKind

pytestmark = [
    pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is only available on Unix"),
    # We fork a multi-threaded process on purpose — that is the exact scenario
    # under test — so Python 3.12+'s well-meaning warning about it is just noise.
    pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning"),
]


class _CountingSink:
    """A trivial concrete exporter. BatchingExporter increments stats.exported
    each time this returns without raising."""

    def __init__(self) -> None:
        self.n = 0

    def export(self, spans: list[Span]) -> None:
        self.n += len(spans)

    def shutdown(self) -> None:
        pass


def _run_in_child(body) -> int:
    """Fork, run ``body()`` in the child, return the child's exit code to the
    parent. ``body`` returns 0 for success or a nonzero diagnostic code."""
    pid = os.fork()
    if pid == 0:  # child
        code = 99
        try:
            code = body()
        except BaseException:  # noqa: BLE001 - any escape is a failure signal
            code = 98
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status), "child did not exit cleanly"
    return os.WEXITSTATUS(status)


def test_worker_is_respawned_and_exports_in_a_forked_child():
    exp = BatchingExporter(_CountingSink(), BatchConfig(flush_interval_s=0.05))
    assert exp._worker.is_alive()  # parent is healthy to begin with

    def child() -> int:
        # 1. The worker must have been respawned for THIS process.
        if not exp._worker.is_alive():
            return 10
        # 2. And it must actually drain a span the child enqueues.
        exp.export([Span(kind=SpanKind.LLM, name="from-child")])
        exp.flush(timeout_s=2.0)
        if exp.stats.exported < 1:
            return 11
        return 0

    assert _run_in_child(child) == 0


def test_child_worker_is_a_distinct_thread_from_the_parents():
    """Not the inherited (dead) thread object — a genuinely new, running one."""
    exp = BatchingExporter(_CountingSink(), BatchConfig(flush_interval_s=0.05))
    parent_worker_id = exp._worker.ident

    def child() -> int:
        # Fresh thread => new ident, and it is alive.
        if exp._worker.ident == parent_worker_id:
            return 20
        if not exp._worker.is_alive():
            return 21
        return 0

    assert _run_in_child(child) == 0


def test_parent_keeps_working_after_a_child_forks():
    """The fork hooks must not disturb the parent's own exporter."""
    exp = BatchingExporter(_CountingSink(), BatchConfig(flush_interval_s=0.05))

    assert _run_in_child(lambda: 0) == 0  # a child comes and goes

    # Parent's worker is untouched and still delivers.
    exp.export([Span(kind=SpanKind.LLM, name="from-parent")])
    exp.flush(timeout_s=2.0)
    assert exp.stats.exported >= 1
    assert exp._worker.is_alive()
