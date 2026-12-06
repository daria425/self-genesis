# Self-Genesis: Can an agentic system improve its own performance?

This project is motivated by the question: can a cheap model modify its own harness to match or beat a SOTA model in the execution of a task?
In other words, can Qwen 3.7 outperform Opus when tasked with **optimally** crafting Minecraft glowstone?

Results so far, session by session: [Self-Genesis results chart](https://claude.ai/artifact/PdyC8pxSK15cKQ6ag4g14h). Run-by-run details live in the git history and `journal/`.

## The loop

```mermaid
graph TD
    start([start]):::terminal --> baseline[Eval the bare harness<br/>train + held-back]
    baseline --> digest[Digest of the training run<br/>every task, step by step]
    digest --> meta[Meta Agent<br/>reads and edits harness/]
    meta -- "list_files · read_file · edit_file · validate · read_task" --> meta
    meta -- "submit(note)" --> eval[Task Runner plays every task<br/>train + held-back]
    eval --> grade[Grader + solver<br/>success · efficiency · invalid · thinking]
    grade -- "training result only" --> meta
    grade --> best{New best?<br/>ours, hidden from the Meta Agent}
    best -- yes --> mark[best/session]
    best -- no --> stop
    mark --> stop{Stop?}
    stop -- "no: next submit" --> meta
    stop -- "perfect · 5 submits without a new best · out of submits" --> done([end]):::terminal
    stop -- "low credits · lost eval" --> paused([paused, resumable]):::terminal
    classDef terminal fill:#eee,stroke:#999
```

One session is one conversation. Every submit is scored and the result comes back into that same conversation, so the Meta Agent builds on what it saw. Nothing is reverted: if a change made things worse, undoing it is up to the Meta Agent.

## How it's built

- **Task Runner** (`harness/`): plays a crafting task in a small Minecraft-style sim with `get_recipe`, `gather`, `craft`, `smelt` and `inventory`. Its harness is a prompt, tool schemas, the control loop and a config. Model: **lfm-3-1.7b**, deliberately weak so there is room to improve.
- **Meta Agent** (`meta_agent/`): the improver. It reads a digest of the Task Runner's training runs and edits `harness/`, both prompt and code. Model: **qwen3.7-flash**.
- **Frozen side** (`frozen/`): everything that scores the Task Runner, out of the Meta Agent's reach.
  - **Sim:** recipes from real Minecraft data, tool tiers, fuel and a step cap.
  - **ILP solver:** computes the optimal plan for each task.
  - **Grader:** reads only the final inventory and the action log.
  - **Runner:** decides how each run ended.
- **Tasks:** 30 training tasks that the Meta Agent sees, 19 held-back tasks it never sees (used to pick the best), and 11 kept for a final test.
- **Scores:**
  - **Success:** is the target in the inventory at the end?
  - **Action efficiency:** optimal actions ÷ actions taken.
  - **Mistakes and waste:** invalid actions, lookups, waste.
  - **Thinking (since s13):** model calls, reasoning tokens, and replies cut off mid-thought.
- **Best:** a submit becomes the best if it solves more training tasks (or as many, more efficiently) and no fewer held-back ones.
- **Long runs:** each session runs in its own git worktree. It can pause on low credits and resume later, and it resets the harness when the Meta Agent gets stuck.
- **Tracing:** every model call is traced in Langfuse.

## What we've tried so far

**Same model on both sides (s1–s9)**

- **qwen as both agents (s1–s4):** the bare harness already solved every task, so improvement could only show up as efficiency. Its best was a strict lookup → plan → execute prompt. That roughly matched bare Opus on training efficiency (0.936 vs 0.947).
- **qwen's weak spots as improver:** it overfit (one prompt listed ~55 training item names), wrote wrong facts into prompts, and retried ideas that had already failed. The held-back gate caught a change whose code never even loaded.
- **lfm as both agents (s5–s9):** lfm as Task Runner solves only about a quarter of the tasks, which leaves lots of headroom. As improver it mostly failed:
  - It took itself for the Task Runner.
  - It repeated one idea (a checklist plus a temperature change).
  - It wrote notes about edits it never made.
  - Its single real edit (basic game rules) took training success from 0.27 to 0.73.

**A cheap model improving a weaker one (s10–s12)**

- **Split models (s10 on):** qwen improves, lfm plays. qwen read failing tasks after each result and changed code, not just the prompt. In two submits, training success went from 0.27 to 0.87 and held-back from 0.16 to 0.84. That's still the best lfm result.
- **Best verdict hidden and partial edits (s11):** the Meta Agent stopped seeing whether a submit became the best, and got a tool to edit part of a file. It still made progress, then lost three submits rewriting one broken JSON file about 20 times.
- **Long-run reliability (s12):** worktrees, resume, credit pauses and stuck resets all worked live. The session paused at submit 6 when credits ran low. Best: training 0.67, held-back 0.63.

**lfm's overthinking**

- **What it looks like:** about 99% of lfm's output is reasoning it can't switch off. In s12, a fifth of runs ended with lfm still thinking when it hit the output limit, having chosen no action. That was nearly half of all failures.
- **Model settings don't help:** lower reasoning effort and Liquid's recommended sampling both did nothing.
- **The bare harness rarely overthinks.** The Meta Agent's heavier, rule-laden harnesses do, much more.
- **Harness levers do work:**
  - Code that pre-digests recipe lookups cut lfm's thinking per call by ~40%.
  - Re-asking "call one tool now" after a cut-off rescued most cut-off runs on s12's harness (0.67 → 0.77 training success).
- **What we changed:** the Meta Agent now sees cut-offs and thinking costs by name, and is told the Task Runner's model is small. We left the fix itself for it to find.

## Next

- **s13:** a fresh session where the Meta Agent can see the thinking problem.
- **Longer runs:** sessions of many submits, then memory or compaction for the Meta Agent's growing context.
