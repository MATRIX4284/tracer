"""Console exporters — the dev-loop sinks.

Two flavours: a human-readable one-line-per-span summary, and raw JSON for
piping into `jq`. Both are deliberately trivial; if you find yourself adding
retry or batching logic here, it belongs in BatchingExporter instead.
"""

from __future__ import annotations

import json
import sys
from typing import TextIO

from .. import semconv
from ..schema import Span
from ..types import SpanKind


class ConsoleExporter:
    """One readable line per span. The default in dev."""

    def __init__(self, stream: TextIO | None = None, *, verbose: bool = False) -> None:
        self._stream = stream or sys.stdout
        self._verbose = verbose

    def export(self, spans: list[Span]) -> None:
        for span in spans:
            self._stream.write(self._format(span) + "\n")
        self._stream.flush()

    def _format(self, span: Span) -> str:
        duration = span.duration_ms
        head = (
            f"[tracer] {span.kind.value:<9} {span.name:<24} "
            f"{duration:>7.1f}ms" if duration is not None
            else f"[tracer] {span.kind.value:<9} {span.name:<24}  (open)"
        )
        parts = [head, f"status={span.status.value}"]

        if span.kind is SpanKind.LLM and span.llm:
            llm = span.llm
            u = llm.usage
            req = llm.request
            parts.append(f"model={req.model}")
            # Show the true prompt size, not the provider's uncached remainder.
            parts.append(f"in={u.total_input_tokens} out={u.output_tokens}")
            if u.cache_read_input_tokens:
                parts.append(f"cache_hit={u.cache_hit_ratio:.0%}")
            if llm.cost:
                parts.append(f"cost=${llm.cost.total:.4f}")
            # Reasoning controls — each shown only WHEN PRESENT, so a plain call
            # stays a plain line but a reasoning call reveals what drove its cost.
            if req.effort:
                parts.append(f"effort={req.effort}")
            elif req.thinking_mode:
                parts.append(f"thinking={req.thinking_mode}")
            # Streaming latency — the numbers users feel. Absent on non-streamed
            # calls, so they never clutter a non-streaming line.
            if llm.time_to_first_token_ms is not None:
                parts.append(f"ttft={llm.time_to_first_token_ms:.0f}ms")
            if llm.output_tokens_per_second is not None:
                parts.append(f"tps={llm.output_tokens_per_second:.0f}")
            if llm.response and llm.response.stop_reason:
                reason = llm.response.stop_reason
                marker = " ⚠" if reason.is_silent_failure else ""
                parts.append(f"stop={reason.value}{marker}")

        if span.kind is SpanKind.AGENT and span.agent:
            # The run-level rollup: what a user of the agent actually waited for,
            # and where that time went.
            a = span.agent
            if a.task_succeeded is not None:
                parts.append(f"task={'ok' if a.task_succeeded else 'FAILED'}")
            # On a failed run, name the step that caused it — no need to open the
            # child spans to see whether a tool or the model took the run down.
            if a.failed_step:
                where = f"{a.failed_step_kind}:{a.failed_step}" if a.failed_step_kind else a.failed_step
                parts.append(f"failed_at={where}")
            if a.total_steps:
                parts.append(f"steps={a.total_steps}")
            if span.timing and (dom := span.timing.dominant()):
                parts.append(f"time_in={dom}")  # model / tool / retrieval / ...

        if span.kind is SpanKind.TOOL and span.tool:
            parts.append(f"tool={span.tool.tool_name}")
            if span.tool.hallucinated:
                parts.append("HALLUCINATED ⚠")

        # PII exposure is a signal worth seeing at a glance, on any span kind.
        if pii := span.attributes.get(semconv.T_PII_COUNT):
            parts.append(f"pii={pii}")

        if span.error:
            parts.append(f"error={span.error.error_type.value}")

        line = "  ".join(parts)
        if self._verbose:
            line += "\n" + json.dumps(
                json.loads(span.model_dump_json()), indent=2, default=str
            )
        return line

    def shutdown(self) -> None:  # nothing to release
        pass


class JSONExporter:
    """One JSON object per line. Pipe into `jq`, or tail into a file."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream or sys.stdout

    def export(self, spans: list[Span]) -> None:
        for span in spans:
            self._stream.write(span.model_dump_json() + "\n")
        self._stream.flush()

    def shutdown(self) -> None:
        pass
