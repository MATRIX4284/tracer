"""The exporter interface — the most important abstraction in Tracer.

Because the backend is a runtime choice rather than a build-time one (design doc
§5.2), everything hangs off this protocol. The rules:

* **Concrete exporters stay dumb.** They implement ``export`` and ``shutdown``
  and nothing else. Batching, retry, and circuit-breaking are implemented ONCE
  here in :class:`BatchingExporter` and composed onto any exporter.

* **Nothing raises.** An exporter that throws into the application is a bug in
  Tracer, not in the application. Every boundary here swallows and records.

* **Nothing blocks the request path.** Export happens on a background thread.
  ``export()`` on the hot path is a queue put, and a full queue drops rather
  than waits.

* **One exporter failing must not affect the others.** :class:`FanOutExporter`
  isolates each sink.
"""

from __future__ import annotations

import atexit
import logging
import os
import queue
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from ..schema import Span

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Fork safety
# --------------------------------------------------------------------------
# A forked child (gunicorn/uvicorn/celery prefork workers) inherits the parent's
# memory but NOT its threads — only the thread that called fork survives. So a
# BatchingExporter created before the fork has a *dead* worker in every child:
# spans pile into the queue and are never drained, and the inherited queue may
# even hold a lock the dead worker never released. We re-arm every live exporter
# in the child right after the fork.
_LIVE_EXPORTERS: "weakref.WeakSet[BatchingExporter]" = weakref.WeakSet()
_fork_lock = threading.Lock()
_fork_handler_registered = False


def _register_for_fork(exporter: "BatchingExporter") -> None:
    """Track an exporter so it can be respawned in a forked child, and install
    the fork hooks once."""
    global _fork_handler_registered
    with _fork_lock:
        _LIVE_EXPORTERS.add(exporter)
        if not _fork_handler_registered and hasattr(os, "register_at_fork"):
            # `before` holds the registry lock across the fork so the child never
            # observes the WeakSet mid-mutation; each side releases its own copy.
            os.register_at_fork(
                before=_fork_lock.acquire,
                after_in_parent=_fork_lock.release,
                after_in_child=_after_fork_in_child,
            )
            _fork_handler_registered = True


def _after_fork_in_child() -> None:
    """Runs in the child, single-threaded, right after a fork. Restart every live
    exporter's worker so worker-process deployments keep exporting."""
    try:
        for exporter in list(_LIVE_EXPORTERS):
            try:
                exporter._reinit_after_fork()
            except Exception:  # noqa: BLE001 - recovery must never crash the child
                log.exception("Tracer: failed to re-init exporter %r after fork", exporter)
    finally:
        _fork_lock.release()


@runtime_checkable
class Exporter(Protocol):
    """A destination for finished spans."""

    def export(self, spans: list[Span]) -> None:
        """Deliver a batch. May raise — the wrapper handles failure."""
        ...

    def shutdown(self) -> None:
        """Flush and release resources."""
        ...


@dataclass
class ExporterStats:
    """Observability for the observability layer.

    If Tracer is silently dropping spans you need to be able to find out. These
    counters are what a `/healthz` or a self-monitoring metric reads.
    """

    exported: int = 0
    dropped_queue_full: int = 0
    dropped_circuit_open: int = 0
    failed_batches: int = 0
    consecutive_failures: int = 0
    circuit_open_until: float = 0.0

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self.circuit_open_until


@dataclass
class BatchConfig:
    max_queue_size: int = 2048
    max_batch_size: int = 128
    flush_interval_s: float = 2.0
    max_retries: int = 2
    retry_backoff_s: float = 0.5

    # Circuit breaker: after this many consecutive failed batches, stop trying
    # for `circuit_cooldown_s`. Prevents a dead backend from turning into an
    # unbounded retry storm inside the host application.
    circuit_threshold: int = 5
    circuit_cooldown_s: float = 30.0

    shutdown_timeout_s: float = 5.0


class BatchingExporter:
    """Wraps a concrete exporter with a background worker.

    This is where every hard guarantee lives, so concrete exporters can be
    twenty lines of "write this batch somewhere".
    """

    def __init__(
        self,
        exporter: Exporter,
        config: BatchConfig | None = None,
        *,
        name: str | None = None,
    ) -> None:
        self._exporter = exporter
        self._config = config or BatchConfig()
        self.name = name or type(exporter).__name__
        self.stats = ExporterStats()

        self._start_worker()
        atexit.register(self.shutdown)
        _register_for_fork(self)

    def _start_worker(self) -> None:
        """Create the queue, events and background thread, and start it. Called
        once at construction and again in a forked child."""
        self._queue: queue.Queue[Span] = queue.Queue(
            maxsize=self._config.max_queue_size
        )
        self._stop = threading.Event()
        self._flush_now = threading.Event()
        self._worker = threading.Thread(
            target=self._run, name=f"tracer-exporter-{self.name}", daemon=True
        )
        self._worker.start()

    def _reinit_after_fork(self) -> None:
        """Rebuild worker state in a forked child.

        Everything threading-related is replaced rather than reused: the old
        worker is gone, and the inherited queue and events may carry locks the
        dead worker never released. The inherited queued spans are **dropped, not
        exported** — they belong to the PARENT, whose own worker will deliver
        them; re-sending them here would double-count every span buffered at the
        moment of the fork. Stats reset too: the child is a new process.
        """
        self.stats = ExporterStats()
        self._start_worker()

    # -- hot path ---------------------------------------------------------

    def export(self, spans: list[Span]) -> None:
        """Enqueue spans. Never blocks, never raises.

        A full queue means the backend cannot keep up. We drop the span and
        count it, because the alternative — blocking — would make Tracer a
        latency source in the application it is supposed to be observing.
        """
        for span in spans:
            try:
                self._queue.put_nowait(span)
            except queue.Full:
                self.stats.dropped_queue_full += 1
                if self.stats.dropped_queue_full % 100 == 1:
                    log.warning(
                        "Tracer exporter %r queue full; dropped %d spans so far.",
                        self.name,
                        self.stats.dropped_queue_full,
                    )

    # -- background worker ------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self._flush_now.wait(timeout=self._config.flush_interval_s)
            self._flush_now.clear()
            self._drain()
        self._drain()  # final drain after stop is signalled

    def _drain(self) -> None:
        while True:
            batch = self._take_batch()
            if not batch:
                return
            self._send(batch)

    def _take_batch(self) -> list[Span]:
        batch: list[Span] = []
        while len(batch) < self._config.max_batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _send(self, batch: list[Span]) -> None:
        if self.stats.circuit_open:
            self.stats.dropped_circuit_open += len(batch)
            return

        for attempt in range(self._config.max_retries + 1):
            try:
                self._exporter.export(batch)
                self.stats.exported += len(batch)
                self.stats.consecutive_failures = 0
                return
            except Exception as exc:  # noqa: BLE001 - fail-open by design
                if attempt < self._config.max_retries:
                    time.sleep(self._config.retry_backoff_s * (2**attempt))
                    continue
                self._on_failure(exc, len(batch))

    def _on_failure(self, exc: Exception, dropped: int) -> None:
        self.stats.failed_batches += 1
        self.stats.consecutive_failures += 1
        log.warning(
            "Tracer exporter %r failed to export %d spans: %s", self.name, dropped, exc
        )
        if self.stats.consecutive_failures >= self._config.circuit_threshold:
            self.stats.circuit_open_until = (
                time.monotonic() + self._config.circuit_cooldown_s
            )
            log.error(
                "Tracer exporter %r circuit opened after %d consecutive failures; "
                "dropping spans for %.0fs.",
                self.name,
                self.stats.consecutive_failures,
                self._config.circuit_cooldown_s,
            )

    # -- lifecycle --------------------------------------------------------

    def flush(self, timeout_s: float | None = None) -> None:
        """Ask the worker to drain now. Best-effort; used by tests and shutdown."""
        self._flush_now.set()
        deadline = time.monotonic() + (timeout_s or self._config.shutdown_timeout_s)
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.005)

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self.flush()
        self._stop.set()
        self._flush_now.set()
        self._worker.join(timeout=self._config.shutdown_timeout_s)
        try:
            self._exporter.shutdown()
        except Exception as exc:  # noqa: BLE001
            log.warning("Tracer exporter %r failed to shut down: %s", self.name, exc)


class FanOutExporter:
    """Send every span to several exporters, isolating their failures.

    This is what makes 'export to Langfuse AND ClickHouse' or 'stdout in dev
    alongside OTLP' a config choice rather than a code change.
    """

    def __init__(self, exporters: list[Exporter]) -> None:
        self._exporters = exporters

    def export(self, spans: list[Span]) -> None:
        for exporter in self._exporters:
            try:
                exporter.export(spans)
            except Exception as exc:  # noqa: BLE001
                # A broken sink must never take down a working one.
                log.warning("Tracer exporter %r raised on export: %s", exporter, exc)

    def shutdown(self) -> None:
        for exporter in self._exporters:
            try:
                exporter.shutdown()
            except Exception as exc:  # noqa: BLE001
                log.warning("Tracer exporter %r raised on shutdown: %s", exporter, exc)

    @property
    def exporters(self) -> list[Exporter]:
        return list(self._exporters)
