"""PII and secret redaction.

Redaction runs in the processor pipeline **before any exporter sees the span**.
That ordering is the whole security property: it is structurally impossible for
an exporter to receive an unredacted payload, because the exporter is downstream
of the redactor and never sees the original object.

Three design rules, each of which is a lesson from how redactors usually fail:

**It runs in dev too.** The temptation is to skip redaction locally for easier
debugging. Don't: a redaction bug then only manifests in production, which is
exactly where you cannot afford to find it. Dev captures *more* payloads, but it
redacts them the same way.

**It preserves structure.** Tool arguments stay a dict with the same keys; a list
stays a list of the same length. You replace the *value*, never the shape — a
redactor that flattens `{"to": "a@b.c"}` into `"[REDACTED]"` destroys the
debugging value you were trying to keep.

**It fails closed on the value, open on the span.** If a detector throws, the
field is replaced wholesale rather than passed through (fail *closed* — never leak
on error), but the span still gets exported (fail *open* — never break the app).
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Pattern

log = logging.getLogger(__name__)

# Regexing a multi-megabyte blob is a denial of service on your own request path.
# Anything larger is truncated rather than scanned.
MAX_SCAN_CHARS = 200_000

# How deep to walk nested tool arguments / results before giving up.
MAX_DEPTH = 12


def _luhn(digits: str) -> bool:
    """Luhn checksum.

    Without this, every 16-digit order ID, invoice number and trace ID in your
    payloads gets redacted as a credit card. False positives are not harmless:
    they destroy exactly the debugging data you kept payloads for.
    """
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = ord(ch) - 48
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True)
class Detector:
    name: str
    pattern: Pattern[str]
    validate: Callable[[str], bool] | None = None
    """Optional second-stage check. Used to kill false positives (see Luhn)."""


def _card_ok(match: str) -> bool:
    digits = re.sub(r"[^0-9]", "", match)
    return 13 <= len(digits) <= 19 and _luhn(digits)


# Ordered: the most specific patterns run first, so a JWT is not partially
# consumed by a looser token rule.
DEFAULT_DETECTORS: tuple[Detector, ...] = (
    Detector(
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    Detector("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    Detector("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    Detector("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    Detector("OPENAI_KEY", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b")),
    Detector("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}\b")),
    Detector("SLACK_TOKEN", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    Detector("BEARER_TOKEN", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b")),
    Detector("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    Detector("CREDIT_CARD", re.compile(r"\b(?:\d[ \-]?){13,19}\b"), validate=_card_ok),
    Detector("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    Detector(
        "PHONE",
        re.compile(r"(?<![\w.])\+?\d{1,3}[\s.\-]?\(?\d{2,4}\)?[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}(?![\w.])"),
    ),
    Detector("IPV4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
)


@dataclass
class RedactionResult:
    """What was found. Surfaced on the span so PII exposure is itself a metric —
    a spike in EMAIL hits on a route that should never see one is a signal."""

    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def types(self) -> list[str]:
        return sorted(self.counts)

    def add(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n


class Redactor:
    """Replaces sensitive values in place, preserving structure.

    Replacement form is ``[REDACTED:EMAIL:a1b2]``. The type is kept because
    "an email was here" is useful and "something was here" is not. The short hash
    is kept because it lets you see that *the same* value appeared in two places
    — the single most common thing you need when debugging a redacted trace —
    without revealing what it was.
    """

    def __init__(
        self,
        detectors: Iterable[Detector] = DEFAULT_DETECTORS,
        *,
        hash_suffix: bool = True,
        deny_keys: Iterable[str] = (),
    ) -> None:
        self._detectors = tuple(detectors)
        self._hash_suffix = hash_suffix
        # Keys whose VALUE is always redacted regardless of content. Belt and
        # braces for fields you know are sensitive but whose format you cannot
        # pattern-match — `password`, `api_key`, `authorization`.
        self._deny_keys = {k.lower() for k in deny_keys} | {
            "password",
            "passwd",
            "secret",
            "api_key",
            "apikey",
            "access_token",
            "refresh_token",
            "authorization",
            "auth",
            "credential",
            "credentials",
            "private_key",
            "session_token",
        }

    # -- primitives -------------------------------------------------------

    def _placeholder(self, name: str, value: str) -> str:
        if not self._hash_suffix:
            return f"[REDACTED:{name}]"
        digest = hashlib.blake2b(value.encode("utf-8", "replace"), digest_size=2).hexdigest()
        return f"[REDACTED:{name}:{digest}]"

    def redact_text(self, text: str, result: RedactionResult) -> str:
        if not text:
            return text
        if len(text) > MAX_SCAN_CHARS:
            # Refuse to scan an unbounded blob on the request path. Truncating is
            # safe; scanning it is a self-inflicted latency spike.
            text = text[:MAX_SCAN_CHARS] + f"…[TRUNCATED {len(text) - MAX_SCAN_CHARS} chars]"

        for detector in self._detectors:
            def _sub(m: re.Match[str], _d=detector) -> str:
                matched = m.group(0)
                if _d.validate is not None and not _d.validate(matched):
                    return matched  # false positive — leave it alone
                result.add(_d.name)
                return self._placeholder(_d.name, matched)

            try:
                text = detector.pattern.sub(_sub, text)
            except Exception as exc:  # noqa: BLE001
                # Fail CLOSED on the value: a detector that blows up must not
                # cause the raw text to be exported.
                log.warning("Redactor %s failed: %s — redacting field wholesale.", detector.name, exc)
                result.add(f"{detector.name}_ERROR")
                return "[REDACTED:DETECTOR_ERROR]"
        return text

    def redact_value(self, value: Any, result: RedactionResult, _depth: int = 0) -> Any:
        """Walk any payload, preserving its shape."""
        if _depth > MAX_DEPTH:
            return "[REDACTED:MAX_DEPTH]"

        if isinstance(value, str):
            return self.redact_text(value, result)
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if isinstance(k, str) and k.lower() in self._deny_keys:
                    result.add("DENY_KEY")
                    out[k] = self._placeholder("DENY_KEY", str(v))
                else:
                    out[k] = self.redact_value(v, result, _depth + 1)
            return out
        if isinstance(value, list):
            return [self.redact_value(v, result, _depth + 1) for v in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(v, result, _depth + 1) for v in value)
        # int / float / bool / None carry no PII on their own.
        return value
