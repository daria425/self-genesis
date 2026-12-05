# Self-Genesis: Can an agentic system improve its own performance?

This project is motivated by the question: can a cheap model modify its own harness to match or beat a SOTA model in the execution of a task?
In other words, can Qwen 3.7 outperform Opus when tasked with **optimally** crafting Minecraft glowstone?

## How it works

- **Task Runner:** lfm-3-1.7b (qwen3.7-flash until s4) plays a crafting task in a small Minecraft-style sim (`get_recipe`, `gather`, `craft`, `smelt`, `inventory`), driven by the harness in `harness/` (prompt, tools, control loop, config).
- **Grader:** code-based, reads only the final inventory and the action log. An ILP solver gives the optimal plan, so a run is scored on success, **action efficiency** (optimal world actions ÷ actions taken), invalid actions, lookups and waste.
- **Meta Agent:** qwen3.7-flash (from s10; lfm in s5–s9, the same model as the Task Runner before that). One conversation per session: it reads a digest of the baseline's training run, edits `harness/`, checks its work with `validate()`, and submits. Each submit is scored and the result comes back into the same conversation, so it builds on what it saw.
- **Best so far:** a submit becomes the session's best if it succeeds on more of the 30 training tasks (or as many, more efficiently) and on no fewer of the 19 held-back tasks it never sees. Nothing is reverted: every submit is committed to `meta/<session>`, and `best/<session>` points at the best. (s1–s7 used a keep-or-revert gate with noise margins instead.)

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

## All sessions (s1–s11)

Until s9 the Task Runner and the Meta Agent used the same model. s1–s4 used qwen3.7-flash (Alibaba). s5–s9 used **lfm-3-1.7b (Liquid)** for both, a much smaller model picked to see whether a dumber model can still improve itself. From s8 a session is one conversation (rows are submits, not iterations), and the result is judged against the session's best. Every session starts from `main`'s bare harness. Metrics are success / action efficiency / invalid actions per task. Held-back numbers exist only for iterations that passed train.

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
| s8 | lfm · 0.1 · as s6, one conversation | 1 | prompt: pickaxe tiers, fuel, gather only raw resources | **new best** | 0.643 / 0.696 / 10.8 | 0.667 / 0.500 / 12.3 |
| | | – | (ran out of OpenRouter credits) | Meta Agent error | – | – |
| s9 | lfm · 0.1 · as s8 | 1 | prompt: "Minecraft basics" (tiers, fuel, logs → planks, crafting table); `config.yaml` pasted on top | **new best** | **0.733 / 0.712 / 10.7** | **0.789 / 0.641 / 15.4** |
| | | 2–3 | notes describing further prompt edits, but no file written | no change ×2 | – | – |
| s10 | Meta Agent **qwen** · 0.6 · Task Runner lfm, as s8 | 1 | code: parse `get_recipe` output into a structured summary; prompt: plan backwards, fuel, tiers | **new best** | 0.655 / 0.498 / 33.8 | 0.444 / 0.380 / 40.7 |
| | | 2 | code: when a recipe needs planks and logs are held, tell it which lookup turns logs into planks | **new best** | **0.867 / 0.756 / 9.2** | **0.842 / 0.666 / 14.5** |
| | | 3 | code: more hints (iron, coal); one is wrong (`raw_iron` without a pickaxe) | not best (2 tasks lost to rate limits) | 0.857 / 0.759 / 7.8 | 0.889 / 0.687 / 14.1 |
| s11 | qwen · 0.6 · lfm Task Runner, best verdict hidden, `edit_file` | 1 | prompt rewrite: build the full dependency tree with `get_recipe` before acting | **new best** | 0.655 / 0.786 / 8.2 | 0.684 / 0.683 / 9.9 |
| | | 2 | code + tool: `check_recipe` to verify ingredients before `craft` | not best | 0.567 / 0.768 / 14.1 | 0.632 / 0.677 / 17.5 |
| | | – | broke `tools.json` and rewrote it ~20 times without fixing it; ran out of turns (submits 3–5 never happened) | Meta Agent out of turns | – | – |

What changed with lfm:

- **It is far weaker as a Task Runner:** about a quarter of the training tasks succeed (qwen: all). It guesses resource names (`wood`, `planks`), forgets the crafting table, and gives up with `done()`. That leaves much more to improve.
- **As a Meta Agent it struggles to stay in its role.** With 170k tokens of Task Runner runs in front of it (s5), it wrote like the Task Runner and changed nothing. Restating its role after the digest (s6) fixed that.
- **It has one idea:** in s6 and s7, every attempt was the same prompt checklist plus a different Task Runner temperature. It never touched code.
- **It keeps writing `harness/prompt.md` instead of `prompt.md`.** The path is refused, which wastes 4–5 turns per iteration and cost s7 it1 entirely.
- **s6 it1–it2 more than doubled success but were rejected,** because the gate also requires efficiency and invalid actions not to get worse. Efficiency is averaged over successful tasks only, so solving harder tasks pulls it down.
- **Liquid rate-limits** (429 from its shared pool), and a few tasks per eval end as excluded infra errors.

What the one-conversation loop showed (s8–s9):

- **The first edit is the best result yet:** a prompt section on basic game rules took training success from 0.27 to 0.73, and held-back from 0.16 to 0.79. It targeted tasks that actually failed.
- **But lfm doesn't use the loop.** After its first result it never edited again: it submitted notes describing changes it hadn't made, even though the result said nothing changed. Half its calls were still Task Runner actions (`inventory`, `gather`, …), and it never looked at a failed task in detail.
- **So from s10 the Meta Agent is qwen3.7-flash again, while lfm stays the Task Runner.** The weak Task Runner keeps the headroom; the improver is a model that has shown it can do the job. The question becomes: can a cheap model improve a weaker model's harness? A submit with no file change is now refused instead of counted.

What a qwen Meta Agent did with an lfm Task Runner (s10):

- **It used the loop the way it was meant to.** After each result it opened a failing task (`read_task`: torch, suspicious_stew, lantern) and built on its previous change.
- **It changed code, not just the prompt,** for the first time since s4: the harness now reads recipe lookups and injects hints at the moment they're needed.
- **Training success went from 0.27 to 0.87 and held-back from 0.16 to 0.84** in two submits, the best lfm result so far. The first submit more than doubled success but nearly tripled invalid actions; the second fixed that.
- **Some of its hints are wrong or item-specific** (iron, coal). That's for it to discover, and held-back still went up.
- **Infra noise matters:** submit 3 lost 2 tasks to rate limits and missed the best by one rate point, while improving everything else.
- From s11 it no longer sees whether a submit became the best (that's our bookkeeping, and could leak held-back results), and it can edit part of a file instead of rewriting it.

What s11 showed (best verdict hidden, `edit_file`):

- **It still built on its results without seeing the verdict.** Its first change, a prompt rewrite, took training success from 0.27 to 0.66 and held-back from 0.16 to 0.68, with the best efficiency and fewest invalid actions of any lfm run so far. Its second change was code: a new tool.
- **Then it got stuck on a JSON typo.** It rewrote `tools.json` as one long line with a missing `}`, then wrote the same broken file about 20 times, barely thinking and rarely running `validate()`, until it ran out of turns. One broken file cost three of its five submits.
- **Its context grows by about 20–35k tokens per submit** (107k at the start, 165k after two submits).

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
