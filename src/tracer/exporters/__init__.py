from .base import (
    BatchConfig,
    BatchingExporter,
    Exporter,
    ExporterStats,
    FanOutExporter,
)
from .console import ConsoleExporter, JSONExporter

__all__ = [
    "BatchConfig",
    "BatchingExporter",
    "ConsoleExporter",
    "Exporter",
    "ExporterStats",
    "FanOutExporter",
    "JSONExporter",
    "OTLPExporter",
    "PrometheusExporter",
]


def __getattr__(name: str):
    # OTLPExporter and PrometheusExporter are imported lazily so that the base
    # package has no hard dependency on the OpenTelemetry SDK or prometheus_client.
    if name == "OTLPExporter":
        from .otlp import OTLPExporter

        return OTLPExporter
    if name == "PrometheusExporter":
        from .prometheus import PrometheusExporter

        return PrometheusExporter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
