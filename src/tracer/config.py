"""Configuration — how a user picks their backend without changing code.

This is the concrete form of design-doc §5.2: the backend is a *runtime* choice.
The same application binary ships spans to Langfuse, to a self-hosted ClickHouse,
or to stdout, depending only on config.

Resolution order (last wins):
    1. bundled defaults
    2. ``tracer.yaml`` (or the path in ``TRACER_CONFIG``)
    3. ``TRACER_*`` environment variables
    4. arguments passed to :func:`init`
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

from .core import Tracer, set_tracer
from .exporters.base import BatchConfig, BatchingExporter, Exporter
from .exporters.console import ConsoleExporter, JSONExporter
from .redaction import Redactor
from .sampling import (
    AlwaysOn,
    NeverSamplePayloads,
    ProbabilisticSampler,
    Sampler,
    default_sampler,
)

log = logging.getLogger(__name__)

_DEFAULT_PATHS = ("tracer.yaml", "tracer.yml")


def _expand(value: Any) -> Any:
    """Expand ${VAR} so secrets live in the environment, not in the YAML."""
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def _build_exporter(spec: dict[str, Any]) -> Exporter | None:
    """Construct one exporter from its config block.

    A misconfigured exporter is logged and skipped rather than raised: a typo in
    an observability config should not stop the application from booting.
    """
    kind = (spec.get("type") or "").lower()
    try:
        if kind == "console":
            return ConsoleExporter(verbose=bool(spec.get("verbose", False)))
        if kind == "json":
            return JSONExporter()
        if kind == "otlp":
            from .exporters.otlp import OTLPExporter

            endpoint = spec.get("endpoint")
            if not endpoint:
                log.error("Tracer: otlp exporter needs an 'endpoint'. Skipping.")
                return None
            return OTLPExporter(
                endpoint=endpoint,
                headers=spec.get("headers") or {},
                service_name=spec.get("service_name", "tracer"),
            )
        if kind == "prometheus":
            from .exporters.prometheus import PrometheusExporter

            return PrometheusExporter(
                port=spec.get("port"),
                addr=spec.get("addr", "0.0.0.0"),
                namespace=spec.get("namespace", "tracer"),
            )
        log.error("Tracer: unknown exporter type %r. Skipping.", kind)
        return None
    except Exception as exc:  # noqa: BLE001
        log.error("Tracer: failed to build %r exporter: %s. Skipping.", kind, exc)
        return None


def _build_sampler(raw: dict[str, Any], environment: str) -> Sampler:
    """Build the sampler from config, falling back to the environment default."""
    spec = raw.get("sampling")
    if spec is None:
        return default_sampler(environment)

    mode = str(spec.get("mode", "probabilistic")).lower()
    if mode in ("always_on", "all"):
        return AlwaysOn()
    if mode in ("no_payloads", "metrics_only"):
        return NeverSamplePayloads()

    try:
        return ProbabilisticSampler(
            payload_rate=float(spec.get("payload_rate", 0.1)),
            span_rate=float(spec.get("span_rate", 1.0)),
            always_keep_errors=bool(spec.get("always_keep_errors", True)),
            always_keep_silent_failures=bool(
                spec.get("always_keep_silent_failures", True)
            ),
            always_keep_cache_misses=bool(spec.get("always_keep_cache_misses", True)),
        )
    except (TypeError, ValueError) as exc:
        # A bad sampling config must not boot an app with NO sampling. Fall back
        # to the environment default, which is conservative in prod.
        log.error("Tracer: invalid sampling config (%s). Using the default.", exc)
        return default_sampler(environment)


def _build_redactor(raw: dict[str, Any]) -> tuple[Redactor, bool]:
    spec = raw.get("redaction") or {}
    enabled = bool(spec.get("enabled", True))
    if not enabled:
        # Loud, because this is a foot-gun: it means raw prompts leave the process.
        log.warning(
            "Tracer: redaction is DISABLED. Raw prompts, completions and tool "
            "payloads will be exported verbatim. Do not do this in production."
        )
    return (
        Redactor(
            hash_suffix=bool(spec.get("hash_suffix", True)),
            deny_keys=tuple(spec.get("deny_keys") or ()),
        ),
        enabled,
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = path or os.environ.get("TRACER_CONFIG")
    candidates = [Path(path)] if path else [Path(p) for p in _DEFAULT_PATHS]

    raw: dict[str, Any] = {}
    for candidate in candidates:
        if candidate.exists():
            with open(candidate) as fh:
                raw = yaml.safe_load(fh) or {}
            break

    raw = _expand(raw)

    # Environment overrides.
    if env := os.environ.get("TRACER_ENVIRONMENT"):
        raw["environment"] = env
    if release := os.environ.get("TRACER_RELEASE"):
        raw["release"] = release
    if (disabled := os.environ.get("TRACER_DISABLED")) is not None:
        raw["enabled"] = disabled.lower() not in ("1", "true", "yes")
    if endpoint := os.environ.get("TRACER_OTLP_ENDPOINT"):
        # The single-env-var fast path: point at a collector and go.
        headers = {}
        if auth := os.environ.get("TRACER_OTLP_HEADERS"):
            for pair in auth.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    headers[k.strip()] = v.strip()
        raw.setdefault("exporters", []).append(
            {"type": "otlp", "endpoint": endpoint, "headers": headers}
        )
    if port := os.environ.get("TRACER_PROMETHEUS_PORT"):
        # Single-env-var fast path: expose /metrics on a port and let Prometheus
        # scrape it.
        raw.setdefault("exporters", []).append(
            {"type": "prometheus", "port": int(port)}
        )

    return raw


def init(
    *,
    config_path: str | Path | None = None,
    exporters: list[Exporter] | None = None,
    environment: str | None = None,
    release: str | None = None,
    enabled: bool | None = None,
) -> Tracer:
    """Build the process-wide tracer and install it.

        import tracer
        tracer.init()                      # reads tracer.yaml / TRACER_*
        tracer.init(exporters=[ConsoleExporter()])   # or configure in code
    """
    raw = load_config(config_path)

    specs = raw.get("exporters") or []
    built: list[Exporter] = [] if exporters is None else list(exporters)
    if exporters is None:
        for spec in specs:
            exporter = _build_exporter(spec)
            if exporter is not None:
                built.append(exporter)

    env = environment or raw.get("environment") or os.environ.get("ENV") or "dev"

    # No sink configured is almost always a mistake in prod but perfectly normal
    # in a test, so it's a warning that names the fix, not an error.
    if not built:
        log.warning(
            "Tracer: no exporters configured — spans will be discarded. "
            "Add an 'exporters:' block to tracer.yaml, set TRACER_OTLP_ENDPOINT, "
            "or pass exporters=[...] to tracer.init()."
        )

    batch = BatchConfig(**(raw.get("batch") or {}))
    wrapped = [BatchingExporter(e, batch) for e in built]

    sampler = _build_sampler(raw, env)
    redactor, redact = _build_redactor(raw)

    tracer = Tracer(
        exporters=wrapped,
        environment=env,
        release=release or raw.get("release"),
        git_sha=raw.get("git_sha") or os.environ.get("GIT_SHA"),
        sampler=sampler,
        redactor=redactor,
        redact=redact,
        enabled=raw.get("enabled", True) if enabled is None else enabled,
    )
    set_tracer(tracer)
    return tracer
