# Reasoning & thinking controls — the cross-provider matrix

**The design in one line: read the *native* term, publish a *canonical* name, keep
the native term for traceability.**

Nobody agrees on any of this. Anthropic has an effort knob but no token budget;
Gemini has both; OpenAI has effort and reports a reasoning-token *count*; DeepSeek
implies reasoning from the model id with no parameter at all; Qwen hides its toggle
inside `extra_body`; Llama has no reasoning mode whatsoever.

A dashboard cannot union that. So Tracer canonicalizes — and where a provider
genuinely has no such concept, **the field stays `None` (NA) rather than being
invented**. The absence is the information.

---

## The matrix

| Concept | Canonical field | Anthropic (opus-4-8) | OpenAI (o-series / GPT-5) | Gemini | DeepSeek (R1) | Qwen3 / QwQ | Llama |
|---|---|---|---|---|---|---|---|
| **Turn reasoning on** | `thinking_mode` | `thinking.type="adaptive"` | implied by `reasoning_effort` | `thinking_config` | **implied by model id** | `enable_thinking` | **NA** |
| **Depth knob** | `effort`<br>*(→ `provider:value`)* | `anthropic:low…max` (5) | `openai:low/med/high` (3) | `google:MINIMAL…HIGH` (4) | **NA** | **NA** | **NA** |
| **Reasoning token budget** | `thinking_budget_tokens` | **NA** *(removed on 4.7+; `budget_tokens` pre-4.7 → 400 now)* | **NA** | `thinking_budget`<br>(0=off, −1=auto) | vLLM: `max_reasoning_tokens` | vLLM: `max_reasoning_tokens` | **NA** |
| **Agentic-loop budget** | `task_budget_tokens` | `output_config.task_budget` *(beta)* | **NA** | **NA** | **NA** | **NA** | **NA** |
| **Reasoning reported as…** | — | **blocks** (text) | **a token count** | **a token count** | **text** | **text** | **NA** |
| ↳ token count | `usage.thinking_tokens` | **NA** *(billed inside `output_tokens`, no counter)* | `reasoning_tokens` | `thoughts_token_count` | **NA** | **NA** | **NA** |
| ↳ text measured | `thinking_chars` / `thinking_blocks` | thinking blocks | **NA** | **NA** | `reasoning_content` | `reasoning_content` | **NA** |
| **Show/hide reasoning** | `thinking_display` | `thinking.display`<br>omitted/summarized | **NA** *(chat API)* | `include_thoughts` | **NA** | **NA** | **NA** |
| **What was literally sent** | `reasoning_native` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ (empty) |

### The three NAs that matter most

1. **Anthropic reports no reasoning-token count.** Thinking is billed *inside*
   `output_tokens` with no separate counter. So `thinking_tokens` is `None` — not
   `0`. `0` would claim the model did no reasoning; `None` says we cannot know.
   Use `thinking_blocks` / `thinking_chars` as the derived signal there.
2. **`budget_tokens` does not exist on current Anthropic models.** It is *removed*
   on Opus 4.7/4.8 — sending it returns a **400**. If you came here looking to
   "set a thinking budget", the answer is `effort`. We still capture the field,
   because seeing it on a span against a current model instantly explains a 400
   nobody else can account for.
3. **Llama has no reasoning mode at all.** Every reasoning field is `None`. That
   is not a gap in Tracer.

---

## Canonical + native, together

`effort` is **one field with a namespaced value**: ``"<provider>:<value>"``. One
column to query, but the incomparable scales cannot silently merge.

```python
# OpenAI
request.effort            == "openai:high"
request.reasoning_native  == {"reasoning_effort": "high"}

# Anthropic
request.effort            == "anthropic:xhigh"
request.reasoning_native  == {"output_config.effort": "xhigh"}

# Gemini
request.effort                  == "google:HIGH"
request.thinking_budget_tokens  == 8192
request.reasoning_native        == {"thinking_config.thinking_budget": 8192}

# Qwen3 on vLLM
request.thinking_mode     == "enabled"
request.reasoning_native  == {"extra_body.chat_template_kwargs.enable_thinking": True}

# DeepSeek-R1 — no parameter exists; the model id IS the signal
request.thinking_mode     == "enabled"
request.reasoning_native  == {"implied_by_model": "deepseek-reasoner"}
```

### Why the prefix, not a bare value

The scales are different sizes — 5 levels vs 3 vs 4 — so **a bare `"high"` means
OpenAI's *maximum* but only Anthropic's *mid-range*.** Store the bare value and

```sql
SELECT effort, avg(cost) GROUP BY effort   -- silently averages two different scales
```

produces a chart that looks fine and means nothing. Namespaced, they fall into
separate buckets and the mistake becomes *impossible* rather than merely
documented. We normalize the field NAME (one column) and the value NAMESPACE (no
false merges) — never the value itself, since mapping `xhigh` onto `high` would be
a fiction.

**Cloud host ≠ scale owner.** Bedrock/Vertex/Foundry-hosted Claude folds into
`anthropic:` (same 5-level scale, different host), and Azure OpenAI into `openai:`.
The scale belongs to the model vendor, not to whoever runs the box — otherwise the
prefix would fragment the very comparison it exists to enable.

```python
# When you already know the provider, drop the prefix:
request.effort_value    == "high"       # bare
request.effort_provider == "openai"     # whose scale that's on
```

---

## Verified end-to-end

Every row below is produced by the real SDK path (`tests/test_reasoning_matrix.py`):

```
model                   provider  effort          mode     tok   chars
------------------------------------------------------------------------
DeepSeek-R1 (vLLM)      local     None            enabled  -     8
Qwen3 think ON          local     None            enabled  -     1
Llama-3 (no reasoning)  local     None            None     -     -
GPT-5                   openai    openai:high     enabled  1200  -
```

Note the namespaced `openai:high` (GPT-5's max) and the honest `None` for the
open-weight families that expose no effort knob.

---

## Two traps worth knowing

**Qwen's toggle hides in `extra_body`.** The OpenAI SDK rejects unknown top-level
kwargs, so every vLLM/SGLang extension must travel inside `extra_body`. Look only
at the top level and you would conclude — wrongly — that Qwen has no reasoning
control. Tracer checks both.

**`reasoning_content` is not a standard field.** DeepSeek-R1 and vLLM's reasoning
parsers return the chain of thought as `reasoning_content` on the message. The
OpenAI SDK preserves it only because its models allow extras (`model_extra`), so it
would be easy to drop it entirely.

---

## Model family

`reasoning_native["model_family"]` records `llama` / `qwen` / `deepseek` / `mixtral`
/ `mistral` / `phi` / `gemma` / `falcon` / `yi` / `command-r` / `gpt-oss`.

It is **metadata only, never used for pricing.** Model ids are messy in the wild
(`meta-llama/Llama-3.3-70B-Instruct`, `deepseek-ai/DeepSeek-R1`, or a local
finetune with any name at all), so a wrong guess must never become a wrong dollar
figure. Pricing keys on `provider` + `model`.

Matching is **most-specific-first**: `mistralai/Mixtral-8x7B` contains *both*
"mixtral" and "mistral" (inside the org name), so a looser match ordered first
would label a Mixtral as a Mistral — silently, and forever.

---

## Where these models get traced

| Backend | Adapter | Notes |
|---|---|---|
| Llama / Qwen / DeepSeek on **vLLM, Ollama, TGI, SGLang, LM Studio** | **none needed** | OpenAI-compatible → the OpenAI instrumentor. Labelled `local`, priced `$0.00` |
| DeepSeek **hosted API** | none needed | labelled `deepseek` |
| Llama / Qwen / DeepSeek on **Together, Groq, Fireworks, OpenRouter** | none needed | labelled by host |
| **Anthropic** (any cloud) | `instrument_anthropic()` | standard **and beta** namespaces |
| **Gemini** | `instrument_gemini()` | |

Adding a family is usually **zero code** — see
[`adding-a-provider.md`](adding-a-provider.md).

> **Pricing:** DeepSeek/Qwen/Llama on a hosted provider ship **unpriced** — cost
> returns `None` and the pair lands in `table.unknown_models`. Deliberate: I would
> not ship rates I could not verify. Add them to `pricing.yaml`. Self-hosted
> (`local`) correctly prices at `$0.00` — you are not billed per token, though the
> GPU-hours are real and this engine cannot model them.
