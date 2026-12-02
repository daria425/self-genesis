# Self-Genesis: Can an agentic system improve its own performance?

This project is motivated by the question: can a cheap model modify its own harness to match or beat a SOTA model in the execution of a task?
In other words, can Qwen 3.7 outperform Opus when tasked with **optimally** crafting Minecraft glowstone?

## How it works

- **Task Runner:** qwen3.7-flash plays a crafting task in a small Minecraft-style sim (`get_recipe`, `gather`, `craft`, `smelt`, `inventory`), driven by the harness in `harness/` (prompt, tools, control loop, config).
- **Grader:** code-based, reads only the final inventory and the action log. An ILP solver gives the optimal plan, so a run is scored on success, **action efficiency** (optimal world actions ÷ actions taken), invalid actions, lookups and waste.
- **Meta Agent:** the same qwen model. It reads a digest of the last training run plus the history of its earlier attempts, edits `harness/`, checks its work with `validate()`, and submits.
- **Gate:** a change is kept only if it is better on the 30 training tasks beyond measured noise margins, and no worse on 19 held-back tasks it never sees. Kept changes commit to a `meta/<session>` branch; everything else is reverted.

## Results so far

Success is 1.0 almost everywhere, so the interesting numbers are action efficiency (higher is better, 1.0 = optimal) and invalid actions per task (lower is better). One run per row, so differences under ~0.04 efficiency or ~1.3 invalid are noise.

| Harness | train efficiency | train invalid | held-back efficiency | held-back invalid |
| --- | --- | --- | --- | --- |
| bare qwen (noise runs) | 0.72–0.76 | 5.7–7.0 | 0.71–0.79 | 5.1–6.5 |
| **bare Opus 5.5** (reference, $12.75) | **0.947** | **1.23** | – | – |
| qwen, s2 after 2 kept changes (best so far) | **0.936** | **1.0** | 0.887 | 2.05 |
| qwen, s3 after 1 kept change | 0.853 | 2.4 | 0.833 | 2.79 |

**qwen improving its own harness roughly matched bare Opus on the training tasks** after two kept changes (one run each, within noise).

What we've seen the Meta Agent do:

- **s1–s2:** every change was to the prompt. The big jump (s2 it2) was a strict LOOKUP → PLAN → EXECUTE workflow.
- **s3:** once the prompt said code is a lever too, it changed code in 4 of 6 attempts: inventory tracking injected after every action, normalising plural item names, and its own `plan_resources` tool with a forced planning step. The last one died on a JSON syntax error, which is why it now has `validate()`.
- **Weak spots:** it overfits (s2's prompt lists ~55 training item names), states wrong facts in its prompts (e.g. "recipe id = item name"), and retries ideas that were already reverted. At temperature 0 it once looped in its own reasoning for 10 minutes until it hit the token limit; it now runs at 0.6.
- The held-back gate earned its keep: it stopped a change that "improved" training on noise alone (its code never loaded).

**Speed:** an iteration took 7–19 min (6 iterations ≈ 80 min). Running every task at once, and train and held-back evals together, cut both evals to ~3 min.

## Next steps

1. **Long unattended runs, with reliability.** Let a session run for many iterations (overnight, N ≫ 6) without babysitting:
   - continue after a failed iteration or a crash instead of stopping, and resume a session
   - a spend cap and a credit check before each iteration
   - a stopping rule, e.g. no kept change in K iterations
   - retries for API outages
   - a history that stays readable as it grows (it's sent in full every time)
2. **More search per iteration:** K Meta Agent attempts in parallel, each in its own worktree, keeping the best one that passes.
3. **Less noise:** repeat each task several times and compare means, so smaller real improvements can be kept and glitches don't reject good changes.
4. **Experiments:** compare the levers (prompt, code, tools, memory), then swap only the Meta Agent for a frontier model and see if it improves the harness more.
