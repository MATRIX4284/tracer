# Manual testing plan

**The principle: don't manually re-test what the 200 automated tests already
cover.** Manual testing exists for what automation *cannot* reach — real networks,
real backends, real timing, real failure, and real human judgement about whether a
trace is actually usable.

```bash
.venv/bin/pytest -q          # 200 tests. Run this first; if it's red, stop.
```

| Already automated — do NOT hand-test | Where |
|---|---|
| Token normalization across providers | `test_schema.py`, `test_instrument_*.py` |
| Cache-aware pricing, date-versioned rates | `test_pricing.py` (8) |
| Cloud attribution + mispricing regression | `test_cloud_platforms.py` (11) |
| Redaction correctness, Luhn, structure | `test_redaction.py` (24) |
| Sampling maths, trace-consistency | `test_sampling.py` (17) |
| Latency metrics actually computed | `test_latency.py` (16) |
| Exporter batching, retry, circuit breaker | `test_exporters.py` (9) |
| OTel conversion, id folding | `test_otlp.py` (13) |
| Framework adapters, no double-counting | `test_integration_*.py` (17) |

Everything below is what remains.

---

## Level 0 — Smoke (5 min, every change)

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                                  # expect: 200 passed
cd example_codes && for f in 0*.py; do ../.venv/bin/python "$f" >/dev/null && echo "✓ $f"; done
```

**Pass:** 200 passed, 6 ✓. **Fail → stop.** Nothing below is meaningful if this is red.

---

## Level 1 — The four claims that matter most (10 min)

Scripted because they are the hardest to do by hand and the most damaging if false.
Each exits non-zero on failure, so they drop straight into CI.

```bash
./manual_tests/run_all.sh                        # L0 + all of L1, one command

# or individually:
.venv/bin/python manual_tests/t1_fail_open.py    # "Tracer never breaks your app"
.venv/bin/python manual_tests/t2_overhead.py     # "Tracer adds no latency"
.venv/bin/python manual_tests/t3_pii_audit.py    # "no payload escapes unredacted"
.venv/bin/python manual_tests/t4_latency.py      # "TTFT/TPOT/ITL/jitter are real"
```

### T1 — Fail-open (10 checks)

Simulates dead backend, slow backend, full queue, broken processor, garbage config,
and an app exception raised *while* the backend is down.

**Pass:** all 10 ✓. Notably: *20 spans against a 2-second backend complete in
&lt;50ms* (proves export is off the hot path) and *the app's own exception propagates
unchanged* (proves Tracer observes failures without swallowing them).

> **This is the ship/no-ship gate.** A monitoring tool that takes down the thing it
> monitors is worse than no monitoring. If any T1 check fails, do not ship.

### T2 — Overhead

Benchmarks uninstrumented vs. disabled vs. fully-on (span + cost + redaction +
sampling + queued export), n=2000.

**Pass:** &lt;1ms per call enabled, &lt;100µs disabled. Reference numbers on a dev
laptop:

```
  disabled overhead :    1.7µs   ( +7.5%)
  enabled  overhead :   26.5µs  (+116.6%)
  Tracer's share of a real 500ms LLM call: 0.0053%
```

The `+116%` looks alarming and is meaningless — it's 116% of a *stubbed* call that
takes 23µs. Against a real network call it's five-thousandths of a percent. **Judge
the µs, not the %.**

### T3 — PII audit (adversarial)

Plants 17 distinct canaries — one per field that can hold text, including nested
dicts, list elements, deny-keys, and the user-attribute escape hatch — runs a real
agent, then greps the exporter's serialized view for every one.

**Pass:** 17/17 redacted, **and** 2/2 legitimate values survive (a 16-digit order ID
and an invoice number must NOT be eaten as credit cards).

> Unit tests check the redactor redacts. T3 checks **nothing leaks to the
> exporter** — a different question, and the one that matters. A leak is almost
> never a broken regex; it's a field someone forgot to wire in.

### T4 — Latency (17 checks)

Offline, but with **real sleeps**, so every metric is checked against a gap whose
true value we know — equalities, not vibes.

**Pass:** all 21 ✓. It verifies the identity `TTLT ≈ TTFT + (tokens−1) × TPOT`
reconstructs to within 1ms; that **TPOT ignores a 500ms prefill** (otherwise a slow
queue looks like a slow model and you tune the wrong thing); that **jitter separates
two streams with the same mean ITL**; and that a **non-streamed call reports `None`,
not a fake `0`**.

> **This test exists because an example caught two real bugs.** The `.stream()` +
> `.text_stream` idiom — the most common in the SDK — recorded **nothing**: zero
> tokens, zero cost, no latency, which looks exactly like a working integration.
> `MessageStream.__init__` binds `text_stream` to a generator on the *real* object,
> so an ObjectProxy's `__iter__` is bypassed. Every unit test had covered
> `create(stream=True)` instead. Fixed by hooking `_iterator` — the one choke point
> both paths pull from — and pinned with two regression tests.

**Percentiles — know which kind you're asking for.** T4 checks the *within-call*
ones: p50/p95/p99 of the inter-token gaps in a single response, which is a real
distribution (a 400-token answer has 399 gaps). The *cross-call* kind — "p99 TTFT
across all my requests" — is your **backend's** job and is deliberately not
computed here: TTFT is one value per call, and pre-aggregating in the client would
destroy the ability to slice by user/tenant/model later. Watch for `p95 == p99` on
short responses: with 7 gaps there is no tail, which is why `stream_delta_count`
is reported beside them.

**Also run example 7**, which is the only place the latency metrics are visible:

```bash
cd example_codes && ../.venv/bin/python 07_streaming_latency.py
```

It streams twice — once smooth, once stuttering — with the *same* average, so you
can see that only jitter and p95 tell them apart.

---

## Level 2 — Live providers (30 min, needs credentials)

Everything so far stubs the network. This is the only level that proves we parse
what providers *actually* send — the thing that silently breaks when an SDK updates.

### 2.1 Azure AI Foundry

```bash
export AZURE_FOUNDRY_RESOURCE=my-resource
export AZURE_FOUNDRY_API_KEY=...
cd example_codes && ../.venv/bin/python 01_llm_basic.py
```

**Check the banner says `mode: LIVE`** — otherwise you tested the stub again.

| Verify | Expect |
|---|---|
| `provider` | `foundry`, not `anthropic` (attribution) |
| `cost` | non-zero, and matches Claude rates (pricing via alias) |
| `stop_reason` | populated |
| span name | `foundry.messages.create` |

### 2.2 Prompt caching — the money check

Run the same large prompt twice within 5 minutes:

```python
system = [{"type": "text", "text": "<~5k tokens>", "cache_control": {"type": "ephemeral"}}]
# call twice
```

**Expect:** call 1 has `cache_creation_input_tokens > 0`; call 2 has
`cache_read_input_tokens > 0` and a **visibly lower cost**. If call 2 shows
`cache_hit=0%`, either caching isn't working (a silent invalidator in *your* prompt)
or our capture is wrong — **investigate before trusting any cost number**.

### 2.3 Streaming latency — the numbers only reality produces

```python
with client.messages.stream(model=MODEL, max_tokens=500, messages=[...]) as s:
    for _ in s.text_stream: pass
```

| Metric | Sanity check |
|---|---|
| TTFT | 200–2000ms typical. **&lt;10ms means you're measuring a stub.** |
| TTLT ≥ TTFT | always |
| `TTLT ≈ TTFT + (output_tokens × TPOT)` | the identity should hold |
| TPS | 20–100 tok/s typical for Opus |
| jitter | non-zero on a real network (zero = synthetic) |

### 2.4 Real error handling

Deliberately trigger each. **The app must still get its exception.**

```bash
# 401: wrong key            -> error_type=authentication_error, is_retryable=False
# 404: bad model id         -> not_found_error
# 429: hammer the endpoint  -> rate_limit_error, is_retryable=True
# max_tokens=1              -> stop_reason=max_tokens, silent_failure=True
```

### 2.5 Other providers

Repeat 2.1–2.3 for each provider in use. **The one that matters most is OpenAI**,
because of the token-semantics normalization:

```
assert usage.total_input_tokens == <OpenAI's prompt_tokens>
assert usage.input_tokens == <prompt_tokens - cached_tokens>
```

If `total_input_tokens` doesn't equal OpenAI's raw `prompt_tokens`, the
normalization is broken and cross-provider dashboards are lying.

---

## Level 3 — Backend integration (20 min)

The OTLP tests assert we *produce* valid spans. This checks a real backend
*renders* them.

### 3.1 Jaeger

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest
export TRACER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
cd example_codes && ../.venv/bin/python 04_langgraph_agent.py
open http://localhost:16686
```

| Verify | Expect |
|---|---|
| One trace, connected | no orphan spans |
| Waterfall nesting | LLM spans **under** their graph node |
| `gen_ai.*` attrs | model, tokens, finish_reason recognised |
| `tracer.*` attrs | cache tokens, cost, silent_failure present |
| Timing | spans line up with wall clock |

### 3.2 Langfuse / Phoenix / Datadog

```yaml
exporters:
  - type: otlp
    endpoint: https://cloud.langfuse.com/api/public/otel
    headers: { Authorization: "Basic ${LANGFUSE_KEY}" }
```

**Record honestly what renders natively vs. lands as generic metadata.** The
standard `gen_ai.*` keys should light up native features; our `tracer.*` extensions
(cache breakdown, cache-aware cost, `silent_failure`) may not drive the vendor's
own cost column, because vendors compute cost their own way from the standard
fields.

> **This is a real open question, not a known quantity.** If our cache-aware cost
> doesn't surface natively, that's the concrete argument for the self-hosted path —
> and it's exactly the kind of thing to find out before a customer does.

### 3.3 Fan-out

Configure **two** exporters, kill one mid-run (`docker stop` the collector).

**Expect:** the healthy sink keeps receiving; the app never notices; the dead one's
circuit opens. Check `tracer.get_tracer().exporters[*].stats`.

---

## Level 4 — Frameworks (20 min)

### 4.1 The double-counting check — run this on every framework

```python
llm_spans = [s for s in collector.spans if s.kind is SpanKind.LLM]
assert len(llm_spans) == <number of LLM calls you actually made>
```

**One span per call.** Two means cost is doubled — the single worst framework bug,
because it presents as a pricing regression and is horrible to trace back.

### 4.2 LangChain / LangGraph

```bash
cd example_codes && ../.venv/bin/python 03_langchain_chain.py
../.venv/bin/python 04_langgraph_agent.py
```

Verify with your *own* chain: every node appears; the tree is connected; tools are
`tool` spans; a failing node is `status=error` **and the error still raises**.

### 4.3 CrewAI

```bash
../.venv/bin/python 05_crewai_crew.py
```

**Known limitation, verify it's still only this:** LLM spans may sit at depth 0
rather than under their task (contextvars don't cross CrewAI's thread pool). The
example detects and prints this. **Tokens, cost and errors must still be correct**
— only tree *shape* degrades. If cost is wrong, that's a new bug.

### 4.4 Parallelism

Run a LangChain `.batch()` or a parallel graph.

**Expect:** framework spans nest correctly (explicit `run_id` tree); LLM spans *may*
orphan (documented). **No cross-contamination between concurrent traces** — trace A's
spans must never parent under trace B.

---

## Level 5 — Config (10 min)

```bash
# YAML discovery
cat > tracer.yaml <<'EOF'
environment: prod
exporters: [{type: console}]
sampling: {mode: probabilistic, payload_rate: 0.1}
redaction: {enabled: true}
EOF
.venv/bin/python -c "import tracer; t=tracer.init(); print(t.environment, t.exporters)"

# env override
TRACER_ENVIRONMENT=staging .venv/bin/python -c "import tracer; print(tracer.init().environment)"

# kill switch
TRACER_DISABLED=1 .venv/bin/python -c "import tracer; print(tracer.init().enabled)"   # False

# ${VAR} expansion, secrets stay in env
GIT_SHA=abc123 .venv/bin/python -c "import tracer; print(tracer.init().git_sha)"
```

| Also verify | Expect |
|---|---|
| No exporters configured | **warns**, doesn't crash |
| `redaction: {enabled: false}` | **loud warning** — this is a foot-gun |
| Unknown exporter type | logged + skipped, app boots |

---

## Level 6 — Production readiness (soak, 1 hr+)

The one thing no unit test can do: **run it under sustained real load.**

| Check | How | Pass |
|---|---|---|
| **Memory** | `tracemalloc` / RSS over 1hr at steady RPS | flat. Growth = a span leak (the `_runs` / `_spans` dicts are the suspects) |
| **Thread health** | `threading.enumerate()` | exporter threads don't multiply |
| **Queue depth** | `exporter.stats` | `dropped_queue_full == 0` at your real RPS |
| **Circuit** | `stats.circuit_open` | False in steady state |
| **Unknown models** | `default_table().unknown_models` | **empty**, or every call is unpriced |
| **Clean shutdown** | SIGTERM | atexit drains; no lost spans, no hang |

```python
# Self-monitoring — wire this into your /healthz
for e in tracer.get_tracer().exporters:
    print(e.name, e.stats)   # exported / dropped_queue_full / failed_batches / circuit_open
```

---

## Level 7 — Judgement (no script can do this)

Run your **real** agent on a **real** task and look at the trace. Ask:

1. **Could I debug a failure from this alone?** If not, what's missing?
2. **Is the tree the shape I expect?** Surprises are usually real bugs in the *app*.
3. **Does cost-per-task match my bill?** Compare a day of traces to the invoice.
   This is the ultimate check on everything in Level 1–2.
4. **Is anything in the payloads I'd be unhappy to see in a vendor UI?** T3 covers
   known PII classes; your domain has its own (patient IDs, account numbers) → add
   them to `redaction.deny_keys`.
5. **What's noise?** If 90% of spans are never looked at, sample harder.

---

## Regression checklist

| After changing… | Re-run |
|---|---|
| Any instrumentor | L0, L1-T3, L2 for that provider |
| The cost engine | L0, **L2.2 (caching)**, L7.3 (bill reconciliation) |
| Redaction / sampling | L0, **L1-T3** |
| Exporters | L0, **L1-T1**, L3 |
| Schema | everything (it's the foundation) |
| An SDK version bump | L2 in full — this is what silently breaks |

## What this plan deliberately does not cover

- **Load/stress beyond Level 6** — needs an environment we don't have.
- **Multi-process / distributed trace propagation** — Tracer is single-process
  today; cross-service context propagation is not implemented, so there's nothing
  to test.
- **The eval and drift layers** — not built (Phase 5/6).
- **Self-hosted ClickHouse backend** — not built.

Testing something that doesn't exist would be theatre. These are gaps in the
product, not gaps in the plan.
