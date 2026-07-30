"""Tracer — observability for LLM and agent stacks.

Quickstart:

    import tracer
    from tracer.exporters import ConsoleExporter

    tracer.init(exporters=[ConsoleExporter()])
    tracer.instrument_all()          # patches anthropic / openai in place

    @tracer.agent("research")
    def run(question): ...           # every LLM call inside is now traced
"""

from .config import init, load_config
from .context import TraceContext, bind, current
from .core import Tracer, get_tracer, set_tracer
from .decorators import agent, tool, trace
from .instrument import (
    instrument_all,
    instrument_anthropic,
    instrument_openai,
    uninstrument_all,
)
from .core import default_processors
from .pricing import PricingTable, default_table
from .processors import (
    CacheMissDetector,
    CostProcessor,
    Processor,
    RedactionProcessor,
    SamplingProcessor,
)
from .redaction import DEFAULT_DETECTORS, Detector, Redactor
from .sampling import (
    AlwaysOn,
    NeverSamplePayloads,
    ProbabilisticSampler,
    Sampler,
    SamplingDecision,
    default_sampler,
)
from .schema import (
    AgentSpanData,
    Cost,
    ErrorInfo,
    EvalScore,
    GuardrailSpanData,
    LLMRequest,
    LLMResponse,
    LLMSpanData,
    RetrievalSpanData,
    Span,
    SubtreeTiming,
    TokenUsage,
    ToolSpanData,
)
from .semconv import to_otel_attributes
from .types import (
    CacheTTL,
    ErrorType,
    GuardrailAction,
    SpanKind,
    SpanStatus,
    StopReason,
    TerminationReason,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_DETECTORS",
    "AgentSpanData",
    "AlwaysOn",
    "CacheMissDetector",
    "CacheTTL",
    "Cost",
    "CostProcessor",
    "Detector",
    "ErrorInfo",
    "ErrorType",
    "EvalScore",
    "NeverSamplePayloads",
    "ProbabilisticSampler",
    "RedactionProcessor",
    "Redactor",
    "Sampler",
    "SamplingDecision",
    "SamplingProcessor",
    "default_processors",
    "default_sampler",
    "GuardrailAction",
    "GuardrailSpanData",
    "LLMRequest",
    "LLMResponse",
    "LLMSpanData",
    "PricingTable",
    "Processor",
    "RetrievalSpanData",
    "Span",
    "SpanKind",
    "SubtreeTiming",
    "SpanStatus",
    "StopReason",
    "TraceContext",
    "Tracer",
    "TerminationReason",
    "TokenUsage",
    "ToolSpanData",
    "agent",
    "bind",
    "current",
    "default_table",
    "get_tracer",
    "init",
    "instrument_all",
    "instrument_anthropic",
    "instrument_openai",
    "load_config",
    "set_tracer",
    "to_otel_attributes",
    "tool",
    "trace",
    "uninstrument_all",
]
