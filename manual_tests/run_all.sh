#!/usr/bin/env bash
# Level 0 + Level 1 — the offline gate. Exits non-zero on any failure, so this
# drops straight into CI.
#
#   ./manual_tests/run_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
fails=0

echo "=== L0: automated suite ==="
$PY -m pytest -q 2>&1 | tail -1 || fails=$((fails+1))

echo
echo "=== L0: examples ==="
for f in example_codes/0*.py; do
  (cd example_codes && ../$PY "$(basename "$f")" >/dev/null 2>&1) \
    && echo "  ✓ $(basename "$f")" || { echo "  ✗ $(basename "$f")"; fails=$((fails+1)); }
done

echo
echo "=== L1: the four claims ==="
for t in t1_fail_open t2_overhead t3_pii_audit t4_latency; do
  if $PY "manual_tests/$t.py" >/tmp/tracer_$t.log 2>&1; then
    echo "  ✓ $t"
  else
    echo "  ✗ $t  (see /tmp/tracer_$t.log)"; fails=$((fails+1))
  fi
done

echo
if [ $fails -eq 0 ]; then
  echo -e "\033[92mALL OFFLINE GATES PASSED.\033[0m Next: Level 2 (live providers) — needs credentials."
else
  echo -e "\033[91m$fails GATE(S) FAILED — do not ship.\033[0m"
fi
exit $fails
