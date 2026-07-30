"""Capturing prompt payloads at the SDK boundary.

Shared by every instrumentor, because every one of them faces the same three
problems and they must be solved identically or the redactor gets an object it
cannot walk.

**Bound it.** A prompt can be a megabyte (a stuffed RAG context, a 200k-token
document). Storing that verbatim on every span turns your trace backend into an
expensive copy of your corpus, and hands the redactor a blob it must regex.
Fields are truncated with an explicit marker rather than silently.

**Flatten it.** Provider SDKs accept pydantic models, content-block objects,
tuples and generators — not just dicts. The redactor walks dicts, lists and
strings. Anything richer is coerced here, so it is both scrubbable and
serializable.

**Never raise.** A weird payload must degrade to a placeholder, not blow up the
caller's API call.

The captured payload is what redaction scrubs and what sampling drops. Capturing
here — at the SDK boundary — is deliberate: it is the only place we see the
*actual bytes sent to the model*. A framework's idea of "the prompt" is a
reconstruction, and reconstructions drift.
"""

from __future__ import annotations

from typing import Any

MAX_FIELD_CHARS = 20_000
"""Per-string cap. Generous enough for a real prompt, small enough that one
pathological payload cannot dominate a span."""

MAX_MESSAGES = 100
"""Long agent conversations resend the whole history every turn. Keep the most
recent turns — the ones that explain what just happened."""

MAX_DEPTH = 8


def _clip(text: str) -> str:
    if len(text) <= MAX_FIELD_CHARS:
        return text
    return text[:MAX_FIELD_CHARS] + f"…[TRUNCATED {len(text) - MAX_FIELD_CHARS} chars]"


def to_jsonable(value: Any, _depth: int = 0) -> Any:
    """Coerce any provider payload into dict/list/str/number, bounded."""
    if _depth > MAX_DEPTH:
        return "<max-depth>"
    try:
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return _clip(value)
        if isinstance(value, dict):
            return {str(k): to_jsonable(v, _depth + 1) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [to_jsonable(v, _depth + 1) for v in value]

        # pydantic models — content blocks, message objects
        dump = getattr(value, "model_dump", None)
        if callable(dump):
            return to_jsonable(dump(), _depth + 1)

        return _clip(str(value))
    except Exception:  # noqa: BLE001
        return "<unrepresentable>"


def capture_messages(messages: Any) -> list[dict[str, Any]]:
    """Normalize a provider's `messages` into a list of plain dicts.

    Returns ``[]`` rather than raising on anything unexpected — a payload we
    cannot read is a missing payload, never a broken API call.
    """
    if not messages:
        return []
    try:
        items = list(messages)[-MAX_MESSAGES:]
        out: list[dict[str, Any]] = []
        for m in items:
            coerced = to_jsonable(m)
            out.append(coerced if isinstance(coerced, dict) else {"content": coerced})
        return out
    except Exception:  # noqa: BLE001
        return []
