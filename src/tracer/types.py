"""Enumerations shared across the span schema.

Every enum here is a closed vocabulary that dashboards and alerts group by, so
values are stable strings rather than auto-numbered members.
"""

from __future__ import annotations

from enum import Enum


class SpanKind(str, Enum):
    """What sort of work a span represents.

    The set is deliberately small. If you find yourself wanting a tenth kind,
    it probably belongs in the span's ``name`` or attributes instead — every
    kind here has at least one metric or processor keyed off it.
    """

    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVER = "retriever"
    EMBEDDING = "embedding"
    RERANKER = "reranker"
    GUARDRAIL = "guardrail"
    MEMORY = "memory"
    CHAIN = "chain"


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    CANCELLED = "cancelled"


class StopReason(str, Enum):
    """Why the model stopped generating.

    This is the primary silent-failure detector: a 200 response with
    ``MAX_TOKENS`` is a truncated answer, and one with ``REFUSAL`` is no answer
    at all. Both look like success to an HTTP-status-only monitor.
    """

    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    TOOL_USE = "tool_use"
    PAUSE_TURN = "pause_turn"
    REFUSAL = "refusal"
    MODEL_CONTEXT_WINDOW_EXCEEDED = "model_context_window_exceeded"

    @property
    def is_silent_failure(self) -> bool:
        """True for stop reasons that yield an incomplete or absent answer
        while still returning HTTP 200."""
        return self in {
            StopReason.MAX_TOKENS,
            StopReason.REFUSAL,
            StopReason.MODEL_CONTEXT_WINDOW_EXCEEDED,
        }


class ErrorType(str, Enum):
    """Provider error taxonomy. Retryability is a property of the class, which
    is why we classify rather than just counting failures: 429, 529 and 400 are
    three different problems with three different responses."""

    INVALID_REQUEST = "invalid_request_error"  # 400
    AUTHENTICATION = "authentication_error"  # 401
    PERMISSION = "permission_error"  # 403
    NOT_FOUND = "not_found_error"  # 404
    REQUEST_TOO_LARGE = "request_too_large"  # 413
    RATE_LIMIT = "rate_limit_error"  # 429
    API_ERROR = "api_error"  # 500
    OVERLOADED = "overloaded_error"  # 529
    TIMEOUT = "timeout"  # client-side
    CONNECTION = "connection_error"  # client-side
    UNKNOWN = "unknown"

    @property
    def is_retryable(self) -> bool:
        return self in {
            ErrorType.RATE_LIMIT,
            ErrorType.API_ERROR,
            ErrorType.OVERLOADED,
            ErrorType.TIMEOUT,
            ErrorType.CONNECTION,
        }

    @classmethod
    def from_status(cls, status_code: int) -> "ErrorType":
        return {
            400: cls.INVALID_REQUEST,
            401: cls.AUTHENTICATION,
            403: cls.PERMISSION,
            404: cls.NOT_FOUND,
            413: cls.REQUEST_TOO_LARGE,
            429: cls.RATE_LIMIT,
            500: cls.API_ERROR,
            529: cls.OVERLOADED,
        }.get(status_code, cls.API_ERROR if status_code >= 500 else cls.UNKNOWN)


class TerminationReason(str, Enum):
    """Why an agent run ended. The distribution of this across runs is the
    single most diagnostic agent-level metric."""

    GOAL_REACHED = "goal_reached"
    MAX_STEPS = "max_steps"
    ERROR = "error"
    TIMEOUT = "timeout"
    USER_ABORT = "user_abort"


class GuardrailAction(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"
    REWRITE = "rewrite"


class CacheTTL(str, Enum):
    """Prompt-cache TTL. Determines the cache-write cost multiplier, so it must
    be captured on the request, not inferred later."""

    FIVE_MINUTES = "5m"
    ONE_HOUR = "1h"
