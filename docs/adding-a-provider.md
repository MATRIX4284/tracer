# Adding a provider

Three tiers, depending on what you're integrating. Most cases are tier 1 and need
**no code at all**.

---

## Tier 1 — OpenAI-compatible: zero code

**vLLM, Ollama, TGI, LM Studio, Together, Groq, Fireworks, OpenRouter, Anyscale,
DeepSeek, Mistral, LiteLLM** — and Gemini's OpenAI-compat shim — all speak the
OpenAI wire protocol. If you call them through the `openai` SDK with a
`base_url`, they are **already instrumented**. Nothing to write.

```python
client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="x")  # vLLM
```

Tracer identifies the real backend from `base_url` and labels the span
`local.chat.completions.create` with `provider="local"` — *not* `openai`.
That matters: otherwise your self-hosted Llama shows up as OpenAI spend on the
cost dashboard and gets priced at GPT rates.

Recognised hosts live in `_HOST_PROVIDERS` in
[`instrument/openai.py`](../src/tracer/instrument/openai.py). Anything on
localhost or a private IP becomes `local`; an unknown host becomes
`openai-compatible:<host>` — an honest label beats a wrong one.

### Self-hosted cost: read this

`local` models price at **$0.00** via a `default` entry in `pricing.yaml`, so you
don't have to enumerate every checkpoint you load.

That zero is **honest but incomplete**. You are genuinely not billed per token —
but the inference wasn't free, it cost GPU-hours. The `Cost` model cannot express
that, and I did not fake a per-token rate to paper over it. For self-hosted fleets
the meaningful metrics are utilization-shaped (GPU busy %, KV-cache occupancy,
queue depth, batch size, tokens/sec/GPU), which is a USE-style infra concern, not
a per-call one. That's Phase 6 (FinOps), not something the per-span cost engine
should guess at.

---

## Tier 1b — Azure, Bedrock, Vertex: also zero code

**Every cloud-hosted client in both SDKs subclasses the resource class we already
patch**, so they are traced the moment you call `instrument_all()`. Verified:

| Client | Reuses | Traced? |
|---|---|---|
| `openai.AzureOpenAI` | `Completions.create` | ✅ |
| `anthropic.AnthropicFoundry` | `Messages.create` | ✅ |
| `anthropic.AnthropicBedrockMantle` | `Messages.create` | ✅ |
| `anthropic.AnthropicVertex` / `AnthropicAWS` | `Messages.create` | ✅ |

What they needed was correct **attribution** and correct **pricing**. Three traps,
all of which produce wrong numbers rather than errors:

**1. The Azure cardinality bomb.** An Azure host is
`<your-resource>.openai.azure.com`. Left as an unknown host, *every Azure resource
in your org mints its own provider string* (`openai-compatible:myres.openai.azure.com`).
Group-by-provider on that and your dashboard explodes. Azure hosts are now matched
by suffix and collapse to a single `azure`.

**2. Bedrock prefixes model IDs.** Claude arrives as `anthropic.claude-opus-4-8`,
which matches nothing in the pricing table. Same model, same rate — the prefix is
now stripped (and Vertex's `model@snapshot` suffix with it).

**3. On Azure, `model=` is your DEPLOYMENT name.** Not a model name — an arbitrary
string like `my-gpt4-prod`. It can never match a pricing table. Two mitigations:

* Azure's *response* carries the real model name, and the cost processor already
  prefers the response model over the requested one. So this usually self-heals.
* When it doesn't (notably **streaming**, where there may be no response model),
  register the mapping explicitly:

  ```python
  tracer.default_table().register_model_alias("azure", "my-gpt4-prod", "gpt-4o")
  ```

### Attribution vs. pricing

Bedrock-hosted Claude is labelled `provider="bedrock"`, not `"anthropic"` — you
cannot answer *"what are we spending on Bedrock?"* if Bedrock spend is invisible as
a category. But it still prices correctly, because `provider_aliases` in
`pricing.yaml` maps `bedrock`/`vertex`/`foundry` → `anthropic` and `azure` →
`openai` for rate lookup. **Accurate attribution and correct pricing, without
duplicating the rate table four times.**

```
span                            provider    requested model              cost
anthropic.messages.create       anthropic   claude-opus-4-8              $5.00
foundry.messages.create         foundry     claude-opus-4-8              $5.00
bedrock.messages.create         bedrock     anthropic.claude-opus-4-8    $5.00
azure.chat.completions.create   azure       my-gpt4-prod-deployment      →gpt-4o
```

### The one Azure path that is NOT covered

Azure AI Foundry also serves non-OpenAI, non-Anthropic models (Llama, Mistral,
Phi…) through the **`azure-ai-inference` SDK** (`ChatCompletionsClient`). That is a
different SDK, not the `openai` one, so it needs a **tier-2 adapter** — see below.
If you use Foundry's OpenAI-compatible endpoint instead, you're back in tier 1.

---

## Tier 2 — a native SDK: one new file

Gemini is the worked example: [`instrument/gemini.py`](../src/tracer/instrument/gemini.py).
Copy it. A provider adapter answers exactly four questions:

| # | Question | Where |
|---|---|---|
| 1 | What did the caller ask for? | `_request_from(kwargs) -> LLMRequest` |
| 2 | What tokens did it burn? | `_usage_from(usage) -> TokenUsage` ← **the hard one** |
| 3 | Why did generation stop? | `_FINISH_REASONS` mapping |
| 4 | Where do I hook the SDK? | `instrument()` / `uninstrument()` |

Then two one-line registrations:

```python
# src/tracer/instrument/__init__.py
def instrument_gemini() -> None:
    from .gemini import instrument
    instrument()
# ...and add it to the tuple in instrument_all()
```

And a pricing block in [`pricing.yaml`](../src/tracer/data/pricing.yaml).

**Nothing else changes.** Not the schema, not the Tracer core, not the processor
pipeline, not a single exporter. A new provider is one file, one registration,
one pricing block. That is the entire point of normalizing at the schema layer.

### The hard part is always token semantics

Providers do not agree on what "input tokens" means, and the disagreement is
silent:

| Provider | Its prompt-token field | Includes cached tokens? |
|---|---|---|
| Anthropic | `usage.input_tokens` | **No** — it's the uncached remainder |
| OpenAI | `usage.prompt_tokens` | **Yes** |
| Gemini | `usage_metadata.prompt_token_count` | **Yes** |

Tracer's schema uses the Anthropic semantics, so the OpenAI and Gemini adapters
**subtract the cached portion**. Get this wrong and a cross-provider dashboard is
silently comparing two different quantities — the cache and cost numbers will be
wrong for one provider and nothing will tell you.

Two rules for any new adapter's `_usage_from`:

* **Clamp:** `max(0, prompt - cached)`. A provider reporting `cached > prompt`
  would otherwise produce negative tokens and a negative cost, quietly corrupting
  every rollup it touched.
* **`output_tokens` means everything generated, reasoning included.** Gemini
  reports reasoning separately from `candidates_token_count`, so the adapter folds
  it in — otherwise Gemini's output looks smaller than it is, and its cost comes
  out low.

### Boilerplate

Anthropic, OpenAI and Gemini share a good deal of shape (open span → call → record
→ close, plus a stream proxy). I have **not** extracted a shared adapter base yet,
deliberately: three is the point where the right abstraction becomes visible rather
than guessed at. If you add a fourth provider, extract it then — the four functions
in the table above are already the seam.

---

## Tier 3 — when the provider measures something we don't

This is the one case that changes the core, and Gemini triggered it.

Gemini reports `thoughts_token_count` — an exact reasoning-token count.
**Anthropic has no such field**; thinking is billed inside `output_tokens` with no
separate counter. So supporting Gemini meant adding `TokenUsage.thinking_tokens`.

It is **nullable, and that is load-bearing**:

* `None` = "this provider does not tell us" (Anthropic)
* `0` = "it told us, and the answer was zero" (Gemini, no reasoning)

Collapsing those into `0` would claim an Anthropic call did no reasoning — a claim
we cannot make. Roll-ups preserve the distinction: `None + None` stays `None`, but
`None + 1200` becomes `1200`, so a mixed-provider run reports the reasoning tokens
we actually know about without implying the rest were zero.

**The general rule:** if a provider exposes a quantity no other provider does, add
an *optional* field to the schema and let `None` mean "not measured". Never
default it to zero — a confident zero is worse than an honest gap, because a gap
prompts a question and a zero doesn't.

---

## Checklist for a new provider

- [ ] Is it OpenAI-compatible? → **stop, you're done**; just check `_HOST_PROVIDERS`
- [ ] `_request_from` — model, max_tokens, tools, effort/thinking config
- [ ] `_usage_from` — **does its prompt count include cached tokens?** Subtract if so. Clamp at 0.
- [ ] Does it report reasoning tokens separately? Fold into `output_tokens`, and set `thinking_tokens`.
- [ ] `_FINISH_REASONS` — map its vocabulary; anything safety-shaped → `REFUSAL`, truncation → `MAX_TOKENS`. Keep the original in `stop_details`.
- [ ] Streaming: proxy it, **never consume it**. Record TTFT on the first chunk.
- [ ] Errors: classify via `_classify`, then **re-raise unchanged**.
- [ ] `uninstrument`: read `cls.__dict__[attr]`, not `getattr` — wrapt's wrapper is a descriptor and `getattr` returns a *bound* wrapper, so the isinstance check misses and patches stack.
- [ ] Pricing block in `pricing.yaml`. Don't invent rates you can't verify — an unknown model fails open to `None` and lands in `table.unknown_models`.
- [ ] Register in `instrument/__init__.py`.
