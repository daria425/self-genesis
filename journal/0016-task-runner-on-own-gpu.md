# ADR-0016: Task Runner served on our own GPU

**Date**: 2026-12-09
**Status**: accepted 2026-12-09 (parity probe below)
**Deciders**: Daria, Claude

## Context

lfm calls on Liquid via OpenRouter are most of a session's cost: about $0.81 per submit (one training and one held-back eval, about 2,900 calls), about $7–8 of a ~$9 session. ADR-0015's baseline at scale would spend about $50 of its ~$60 on lfm, and each later arm about as much again. Liquid's shared pool also returned 429s with only two evals running at once. LFM3-1.7B's weights are open (`LiquidAI/LFM3-1.7B`), vLLM ≥ 0.34 serves it natively, and a 24 GB card rents for roughly $0.35–0.90 an hour, so an 8-hour run costs about $5.

## Decision

Serve lfm ourselves with vLLM on a rented GPU pod (`scripts/serve_lfm.sh`), and give the frozen client a second backend for it:

- `SelfHostedChat` in `frozen/llm/client.py`, chosen when the Task Runner's provider is `self` (`chat_for`). URL and key come from `TASK_RUNNER_URL` and `TASK_RUNNER_KEY`.
- vLLM serves the model as `liquid/lfm-3-1.7b`, so reports, traces and the served-model check stay the same. There's no provider check, because our server names none.
- Requests keep everything the harness sends. OpenRouter's `reasoning.effort` becomes `reasoning_effort`, and `max_tokens` defaults to Liquid's cap of 8192, because that cap is what produces cut-offs.
- Each call's cost is priced at Liquid's OpenRouter rates ($0.08 / $0.20 per million tokens). The Meta Agent's results keep a comparable cost column, and our real cost is GPU hours.
- The Meta Agent stays on OpenRouter (qwen).

The switch for sessions is `TASK_RUNNER_PROVIDER` in `frozen/runner/episode.py`, made only after the parity probe. Until then, `scripts/eval.py --provider self` runs evals against the pod. Eval caches match on provider, so Liquid runs are never reused as `self` baselines.

### Parity probe (before switching)

Run the bare harness and `best/s17` on Liquid and on our server, 2–3 evals each (about $5 on Liquid). Compare success, efficiency, cut-offs, text replies, reasoning per call, and failed tool-call parses. Switch if the differences fit within run A's noise (±1–2 tasks).

Things the probe settles:

- **Sampling defaults.** We send only `temperature: 0`. vLLM fills the rest from the model's `generation_config.json`, while Liquid may use its own (its card recommends `top_k=50, repetition_penalty=1.1`). If they differ, pin them in the request.
- **Reasoning tokens.** We don't know whether vLLM reports `completion_tokens_details.reasoning_tokens`. If it doesn't, the Meta Agent's "reasoning per call" would read 0, and we need another count.
- **`reasoning_effort`.** LFM3's template likely ignores it, as on Liquid (where it made no difference, see README).
- **Thinking history.** The template drops earlier turns' reasoning unless `preserve_thinking=True`. We think Liquid serves the same template, and the probe checks that.
- ~~`--trust-remote-code`~~ settled 2026-12-09: the pod (RunPod, vLLM 0.34.0) loads and serves LFM3 without it, so it's left out and no code from the model repo runs. The key is passed as `VLLM_API_KEY`, not `--api-key`, so it doesn't show in the pod's settings. The pod's arguments match `scripts/serve_lfm.sh`.
- ~~Reasoning tokens~~ settled 2026-12-09: vLLM reports `completion_tokens_details.reasoning_tokens`, and thinking comes back in `reasoning`.

### Parity probe result (2026-12-09)

Pod: RTX 4090, Secure cloud, vLLM 0.34.0. Success on the pod matches Liquid within noise:

| run | train success | held-back success | reasoning per call (train / held-back) |
| --- | --- | --- | --- |
| Liquid, bare r1 | 0.267 | 0.211 | 1469 / 1440 |
| Liquid, bare r2 | (stopped) | 0.167 | – / 1395 |
| pod, bare r1 | 0.333 | 0.211 | 1614 / 1529 |
| pod, bare r2 | 0.233 | 0.105 | 1666 / 1745 |
| pod, `best/s17` r1 | 0.933 | 0.895 | 1426 / 1257 |
| pod, `best/s17` r2 | 0.900 | 0.895 | 1207 / 1138 |

- s17's harness scored 0.933 / 0.947 in its own session on Liquid (old world). On the pod it gets 0.90–0.93 / 0.895.
- **The one difference:** on the bare harness, lfm reasons about 10–15% more per call on the pod (1529–1745 tokens against 1395–1469). Sampling defaults are the likely cause (vLLM reads the model's `generation_config.json`), but this wasn't pinned down. It doesn't move success.
- The pod ran with 0 rate-limit retries. Liquid's bare r2 pair needed about 700 retries over 2 h, so we stopped Liquid's remaining runs (bare r2 train, `best/s17` ×2).
- Since ADR-0014 already started a new baseline, we use parity as a sanity check, not a gate.

## Alternatives Considered

### Alternative 1: stay on Liquid via OpenRouter

- **Pros**: no setup, and results stay comparable with everything so far.
- **Cons**: about $50 per arm, and rate limits.
- **Why not**: ADR-0014 already broke comparability with old runs, so this is the cheapest point to switch.

### Alternative 2: Nebius Token Factory (we hold credits there)

- **Pros**: the credits are already paid for.
- **Cons**: as far as we found, it hosts neither LFM3 nor qwen3.7-flash.
- **Why not**: it doesn't serve our models. Its fine-tuning side might matter for LoRA later.

### Alternative 3: run vLLM on the Hetzner box

- **Cons**: the box has no GPU.
- **Why not**: the box stays the orchestrator, and the pod only serves the model.

## Consequences

### Positive

- An arm costs about $5 of GPU time plus the Meta Agent's ~$1–2 per session, instead of about $50.
- No shared-pool rate limits.
- The same setup serves a LoRA-tuned lfm later.

### Negative

- Results on our server aren't comparable with Liquid-served ones. The scale baseline has to run on `self` from the start.
- The pod is started and stopped by hand per batch, and it bills while idle.
- The Task Runner's cost column is an estimate at Liquid's prices, not a bill.

### Risks

- Serving differences (sampling defaults, parsers, template) change lfm's behaviour in ways the probe misses.
- The pod's endpoint is public and protected only by the key.
