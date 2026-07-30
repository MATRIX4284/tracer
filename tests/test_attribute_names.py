"""The attribute vocabulary has exactly ONE home: semconv.py.

This is a governance test, not a behaviour test. Attribute names had drifted into
two places — constants in semconv.py AND raw string literals at emit sites in the
processors, integrations and instrumentors. A name in two places is a name that
can be mistyped in one of them, and a mistyped attribute is invisible: the string
silently becomes a different key and a dashboard query returns nothing.

So: every `tracer.*` attribute a span carries must correspond to a declared
constant, and no source file outside semconv.py may write a `tracer.*` attribute
as a raw literal.
"""

from __future__ import annotations

import re
from pathlib import Path

import tracer.semconv as sc

SRC = Path(__file__).resolve().parent.parent / "src" / "tracer"

# These are config FILENAMES, not span attributes — a false positive for the
# `tracer.*` literal scan.
_NON_ATTRIBUTE = {"tracer.yaml", "tracer.yml"}


def _declared_names() -> set[str]:
    # Only module-level CONSTANTS (UPPER_CASE names) — never dunders like
    # __name__ (which is literally "tracer.semconv" and would otherwise sneak a
    # non-attribute into the list, a small lie in exactly the place honesty
    # matters most).
    return {
        v for k, v in vars(sc).items()
        if k.isupper() and isinstance(v, str) and v.startswith("tracer.")
    }


def test_declared_names_are_all_real_constants_not_dunders():
    """Guards the false positive: `import tracer.semconv` makes __name__ ==
    'tracer.semconv', a string starting with 'tracer.' that is NOT an attribute.
    The name list must contain only real constants."""
    assert "tracer.semconv" not in _declared_names()


def _literal_occurrences() -> dict[str, list[str]]:
    """Every `tracer.*` string literal in the source tree, and where it lives."""
    found: dict[str, list[str]] = {}
    for path in SRC.rglob("*.py"):
        for m in re.finditer(r'["\'](tracer\.[a-z0-9_.]+)["\']', path.read_text()):
            name = m.group(1)
            if name in _NON_ATTRIBUTE:
                continue
            found.setdefault(name, []).append(path.name)
    return found


def test_no_tracer_attribute_is_written_as_an_inline_literal():
    """Every emit site must reference a semconv constant, so the vocabulary has a
    single source of truth. semconv.py itself is where the literals are ALLOWED —
    that is the one home."""
    offenders = {
        name: files
        for name, files in _literal_occurrences().items()
        if any(f != "semconv.py" for f in files)
    }
    assert not offenders, (
        "tracer.* attribute names written as raw literals outside semconv.py "
        f"(promote each to a constant): {offenders}"
    )


def test_every_literal_matches_a_declared_constant():
    """A literal that is not also a declared constant is an orphan — nothing
    guarantees it is spelled the way anyone querying it expects."""
    declared = _declared_names()
    orphans = {
        name for name, files in _literal_occurrences().items()
        # semconv.py is where the literal and the constant coincide; that's fine.
        if name not in declared
    }
    assert not orphans, f"tracer.* literals with no matching constant: {orphans}"


def test_the_promoted_names_are_actually_declared():
    """Guards the specific 10 that were inline before this was consolidated."""
    for name in (
        "tracer.cache.suspected_miss", "tracer.pii.types", "tracer.pii.count",
        "tracer.redaction.failed", "tracer.sampling.reason",
        "tracer.payloads_dropped", "tracer.llm.source",
        "tracer.usage.from_framework", "tracer.usage.unavailable",
        "tracer.usage.hint",
    ):
        assert name in _declared_names(), f"{name} lost its constant"
