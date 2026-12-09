# ADR-0015: A baseline at scale on the fixed world

**Date**: 2026-12-09
**Status**: accepted (revised 2026-12-09: 10 sessions, 2 at a time, Task Runner on our own GPU)
**Deciders**: Daria, Claude

## Context

Runs A and B showed the noise is as large as the differences we were reading. One harness evaluated 5 times moves 1–2 tasks. Four sessions with the same setup (s14–s17) land at 0.83–0.97 training and 0.89–0.95 held-back. Half of them wrote the retry fix and half didn't, with no difference in success. ADR-0014 then changed the sim's `get_recipe` message, so none of these results carry over. Every later comparison (ADR-0012, the frontier Meta Agent) needs a baseline measured as a spread, on the fixed world.

## Decision

Run 5 sessions, s18–s22, with the current setup: lfm Task Runner, qwen Meta Agent, `-n 8`, the same first message, fresh baselines (the world hash in eval reports keeps old baselines from being reused). Run them one after another on the box: Liquid rate-limited a single eval running next to s17. Then evaluate each session's best 3 more times on training and held-back.

What we report, per session and across them:

- best training and held-back success and efficiency, as a mean and range over the re-evals
- whether the session wrote the retry fix (a code change that re-asks after a reply without a tool call), and at which submit
- **how runs end**, by our own classification (below), with and without the retry fix: fewer runs ending without an action, or steadier re-eval scores, would show what the fix is worth where success can't

### How runs end (ours, not shown to the Meta Agent)

Each run already carries the runner's `status` (`done`, `step_cap`, `unparseable`, `timeout`, `crashed`, `stopped`, `infra_error`), plus `finish_reason` on every model call. An analysis script splits these further:

| ending | from |
| --- | --- |
| solved | target in inventory |
| gave up | `done` without the target |
| out of steps | `step_cap` |
| cut off | `unparseable`, last call `finish_reason = length` |
| text reply | `unparseable`, last call with text and no tool call |
| crashed / timeout / stopped | runner status |

It lives in `scripts/` and reads `runs/`, so it changes nothing the Meta Agent sees. The Meta Agent already sees each run's status in its digest and `read_task`. Whether its submit results should show the split is a separate experiment.

### Revision 2026-12-09

The Task Runner now runs on our own vLLM pod (ADR-0016). That removes Liquid's rate limits and most of the cost, so:

- **10 sessions, s18–s27, 2 at a time** on the box. Two sessions need about 1.3 GB of the box's 3.2 GB free.
- **Cost:** the pod for about 10 h at $0.89/h (about $9), plus qwen at about $1–2 per session (about $15–20).
- **Langfuse** samples 10% of traces (`LANGFUSE_SAMPLE_RATE=0.1`). A session is about 33k units, so 10 sessions (~330k) would cost about $26 over the Core plan's included 100k a month. Everything is in `runs/` anyway.
- Alternative 2 below (parallel) is now the plan. Its reason against was Liquid's rate limit, which no longer applies.

## Alternatives Considered

### Alternative 1: 3 sessions

- **Pros**: cheaper (~$27).
- **Cons**: run B was 3 sessions, and the spread was still unclear.
- **Why not**: 5 is the smallest number where one odd session doesn't decide the picture.

### Alternative 2: 2 sessions in parallel

- **Pros**: half the wall time (~4 h instead of ~8 h).
- **Cons**: Liquid's shared pool already returned 429s with only two evals running.
- **Why not**: rate-limit retries would add noise and cost; revisit if the provider changes.

### Alternative 3: show the ending split to the Meta Agent now

- **Pros**: it might target the right failures sooner.
- **Cons**: changes the experiment we're trying to measure.
- **Why not**: baseline first, then compare it as its own arm.

## Consequences

### Positive

- Later setups are judged against a spread, and "better" means outside it.
- The retry fix gets measured where it should matter (how runs end, stability), not only on success.

### Negative

- Cost: ~$9 per session × 5 ≈ $45, plus ~$1 per re-eval pair × 15 ≈ $15, about $60. The account needs a top-up first (it had $37 before run B, and B used ~$27). The OpenRouter key's own limit ($150) also needs checking.
- Time: ~8 h of box time.

### Risks

- Liquid rate limits or outages during a long sequential run. Credit pauses and resume handle this, but they need watching.
- Five may still be too few if the spread is wide; we decide after seeing it.
