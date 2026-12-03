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

## All sessions (s1–s7)

The Task Runner and the Meta Agent always use the same model. s1–s4 used qwen3.7-flash (Alibaba). From s5 on, both use **lfm-3-1.7b (Liquid)**, a much smaller model picked to see whether a dumber model can still improve itself. Every session starts from `main`'s bare harness. Metrics are success / action efficiency / invalid actions per task. Held-back numbers exist only for iterations that passed train.

| Session | Model · Meta Agent temp · digest | It | What the Meta Agent tried | Outcome | Train | Held-back |
| --- | --- | --- | --- | --- | --- | --- |
| qwen baseline | qwen3.7-flash | – | bare harness | – | 1.0 / 0.755 / 5.97 | – |
| s1 | qwen · 0 · full reasoning | 1 | prompt: gather naming and systematic approach | **kept** | 1.0 / 0.800 / 3.57 | 1.0 / 0.844 / 3.32 |
| s2 | qwen · 0 · full | 1 | prompt: rules for recurring failures, raw resource list | **kept** | 1.0 / 0.813 / 3.27 | 1.0 / 0.844 / 3.68 |
| | | 2 | prompt: strict LOOKUP → PLAN → EXECUTE workflow | **kept** | **1.0 / 0.936 / 1.0** | 1.0 / 0.887 / 2.05 |
| | | 3 | prompt: 7-phase order of operations | rejected (train) | 0.967 / 0.910 / 1.73 | – |
| s3 | qwen · 0 · full | 1 | prompt: 10 rules | **kept** | 1.0 / 0.853 / 2.40 | 1.0 / 0.833 / 2.79 |
| | | 2 | code: inventory tracking after every action | rejected (train) | 1.0 / 0.885 / 3.73 | – |
| | | 3 | code: fix singular/plural names | rejected (train) | 1.0 / 0.884 / 2.10 | – |
| | | 4 | code: plural fix, written to the wrong path so it never loaded | rejected (held-back) | 1.0 / 0.902 / 2.23 | 0.895 / 0.892 / 3.37 |
| | | 5 | code + tool: `plan_resources` | rejected (didn't load: JSON error) | – | – |
| | | 6 | – (looped in its reasoning to the token limit) | Meta Agent error | – | – |
| s4 | qwen · 0.6 · full | 1 | prompt: 8 rules | **kept** | 1.0 / 0.863 / 1.53 | 1.0 / 0.859 / 2.26 |
| | | 2 | code: inventory tracker | rejected (train) | 1.0 / 0.827 / 2.83 | – |
| | | 3 | prompt rewrite | rejected (train) | 1.0 / 0.868 / 2.10 | – |
| | | 4 | code: pickaxe-tier pre-check + inventory tracking | rejected (train) | 0.9 / 0.788 / 3.87 | – |
| | | 5 | prompt rewrite | rejected (train) | 1.0 / 0.800 / 4.30 | – |
| | | 6 | code: `[CHANGE: +N -M]` after each action | rejected (train) | 1.0 / 0.856 / 2.23 | – |
| lfm baseline | lfm-3-1.7b | – | bare harness | – | 0.267 / 0.661 / 12.7 | 0.158 / 0.604 / 15.5 |
| s5 | lfm · 0.6 · reasoning capped at 500 chars (~170k-token message) | 1–3 | nothing: took itself for the Task Runner, read no file, submitted "I exhausted my attempts" | no change ×3 | – | – |
| s6 | lfm · 0.6 · reasoning only before failed actions, role restated after the digest (~114k tokens) | 1 | prompt: pre-action checklist; Task Runner temp 0 → 0.25 | rejected (train: efficiency, invalid) | 0.60 / 0.488 / 19.9 | – |
| | | 2 | same idea again | rejected (train: efficiency, invalid) | 0.60 / 0.496 / 25.1 | – |
| | | 3 | same checklist; Task Runner temp → 0.9 | **kept** | **0.552 / 0.718 / 7.0** | 0.294 / 0.583 / 8.4 |
| s7 | lfm · 0.1 · as s6 | 1 | every write used a `harness/` path and was refused; still described a change | no change | – | – |
| | | 2 | prompt: checklist; Task Runner temp → 0.3 | rejected (train: efficiency, invalid) | 0.30 / 0.499 / 16.4 | – |
| | | 3 | Task Runner temp → 0.3, reasoning effort → high | rejected (train: success) | 0.241 / 0.796 / 12.4 | – |

What changed with lfm:

- **It is far weaker as a Task Runner:** about a quarter of the training tasks succeed (qwen: all). It guesses resource names (`wood`, `planks`), forgets the crafting table, and gives up with `done()`. That leaves much more to improve.
- **As a Meta Agent it struggles to stay in its role.** With 170k tokens of Task Runner runs in front of it (s5), it wrote like the Task Runner and changed nothing. Restating its role after the digest (s6) fixed that.
- **It has one idea:** in s6 and s7, every attempt was the same prompt checklist plus a different Task Runner temperature. It never touched code.
- **It keeps writing `harness/prompt.md` instead of `prompt.md`.** The path is refused, which wastes 4–5 turns per iteration and cost s7 it1 entirely.
- **s6 it1–it2 more than doubled success but were rejected,** because the gate also requires efficiency and invalid actions not to get worse. Efficiency is averaged over successful tasks only, so solving harder tasks pulls it down.
- **Liquid rate-limits** (429 from its shared pool), and a few tasks per eval end as excluded infra errors.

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
