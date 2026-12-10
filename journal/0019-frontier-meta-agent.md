# ADR-0019: Frontier Meta Agent (GPT-6.2-sol)

**Date**: 2026-12-10
**Status**: accepted
**Deciders**: Daria, Claude

## Context

With qwen3.7-flash as the Meta Agent, the efficiency arm (s28–s31) took lfm to 0.89–0.95 held-back success, but action efficiency stayed at 0.66–0.69. Mostly the Meta Agent ignored the guidance to read solved tasks, and it never used `run_tests`. AGENTS.md's phase 10 says to swap only the Meta Agent for a frontier model. This tells us whether the ceiling is the improver or the setup.

The Meta Agent's prompt is large. The first message alone is ~109k tokens for GPT-6.2-sol (~168k for Opus, whose tokenizer counts more), and contexts grow ~1.3–1.6× over a session. Every turn resends the whole context, so the price of input and of the cache decides the cost.

## Decision

Run four sessions, s32–s35, with `-n 8`, using GPT-6.2-sol (`openai/gpt-6.2-sol`, pinned to provider `openai`) as the Meta Agent. They use the same code, tasks, Task Runner, pod and best rule as s28–s31, and are compared against them. The Meta Agent's config changes as follows:

- **Model and provider:** `openai/gpt-6.2-sol` on `openai`, at $2/M input, $10/M output, $0.10/M cache read and $2.50/M cache write. Its context is 1.05M tokens.
- **Caching** is automatic, so no `cache_control` is sent. `Config.cache_ttl` (None here) adds a top-level `cache_control` for providers that need one, such as Anthropic.
- **Temperature** is not sent (`temperature: null`), because the endpoint doesn't take it.
- **Reasoning effort** is `medium` (qwen ran `high`). Thinking is billed as output, and "high" isn't the same amount of thinking across models, so matching the label wouldn't make the arms equal anyway.
- **`max_context`** is 900k.
- **`MIN_CREDITS`** goes from $2 to $10, because a frontier turn at a large context costs far more than a qwen one.
- **The preflight** (`required_parameters`) ignores `cache_control`, since no endpoint lists it as a supported parameter.

**Checked 2026-12-10, with real calls on s28's first message:**
- *Caching through the frozen client:* preflight passes, the first turn writes the cache ($0.27), and the second reads it ($0.01).
- *Thinking:* ~0 reasoning tokens on an opening turn at medium.
- *Not checked:* whether the cache lives through a 20–40 min eval. A rewrite costs ~$0.30–0.70, so either way the cost stays bounded.

**Estimated cost per session**, from s28/s29's turn counts:
- *Typical* (57 turns, like s28): ~$3–5.
- *Long* (144 turns, like s29): ~$8–10.
- *Worst case* (every session long, the cache expiring on every eval, double the thinking): ~$20.

## Alternatives Considered

### Claude Opus 5.5

- **Pros**: The frontier model we'd planned on. Its top-level `cache_control` with a 1h TTL was verified to work through OpenRouter (write $1.33, read $0.03).
- **Cons**: $4/$20 per M, and its tokenizer counts ~1.5× more tokens for the same text: ~$9–23 per session, ~$55 worst case (~$220 for four).
- **Why not**: Cost. Daria's call: GPT-6.2-sol at about a third to half the price.

### Gemini Pro (`gemini-4-carbon`)

- **Pros**: Frontier, with a 1M context.
- **Cons**: Same price as Opus.
- **Why not**: Not cheaper.

### No caching / explicit per-block breakpoints

- **Why not**: GPT-6.2-sol caches automatically. The `cache_ttl` option stays for an Anthropic arm.

### Reasoning effort `high`, like qwen

- **Pros**: Same label as the qwen arm.
- **Cons**: More output cost, and the label doesn't mean equal thinking across models.
- **Why not**: Daria's call: medium, to keep cost in hand.

## Consequences

### Positive

- An estimated ~$15–40 for four sessions (~$80 worst case).
- Switching arms is a config edit, and the qwen settings are kept as a comment in `meta_agent/config.yaml`.

### Negative

- The arms differ in effort and temperature as well as in the model. Those are part of what "swap the Meta Agent" means here, but they are confounds.
- The $10 credit floor also applies to qwen runs.
- The README's bare Opus benchmark (2026-12-01, before ADR-0014, train only) was dropped from the scores table: it predates the current world and was never run on held-back.

### Risks

- If the cache expires during evals, each first turn after a submit rewrites the context (~$0.30–0.70).
- Without compaction, a long session could hit the 900k cap. It ends cleanly, as before.
