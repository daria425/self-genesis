# Self-Genesis: Can an agentic system improve its own performance?

This project is motivated by the question: can a cheap model modify its own harness to match or beat a SOTA model in the execution of a task?
In other words, can Qwen 3.7 outperform Opus when tasked with **optimally** crafting Minecraft glowstone?

Run-by-run details live in the git history and `journal/`.

## Current scores

_Last updated 2026-12-10, after sessions s28–s31._

| Setup                                         | Who plays       | Harness              | Train success | Train efficiency | Held-back success | Held-back efficiency |
| --------------------------------------------- | --------------- | -------------------- | :-----------: | :--------------: | :---------------: | :------------------: |
| **Bare lfm**                                  | lfm-3-1.7b      | bare                 |   0.23–0.33   |    0.72–0.76     |     0.11–0.21     |      0.37–0.43       |
| **Bare Opus**                                 | Claude Opus 5.5 | bare                 |     1.00      |       0.95       |    not run yet    |     not run yet      |
| **Latest runs: lfm, harness improved by qwen** |                 |                      |               |                  |                   |                      |
| s28                                           | lfm-3-1.7b      | best of the session  |     0.93      |       0.66       |       0.95        |         0.65         |
| s29                                           | lfm-3-1.7b      | best of the session  |     0.93      |       0.69       |       0.95        |         0.67         |
| s30                                           | lfm-3-1.7b      | best of the session  |     0.90      |       0.69       |       0.89        |         0.60         |
| s31                                           | lfm-3-1.7b      | best of the session  |     0.97      |       0.67       |       0.95        |         0.59         |

**How to read it**

- **Success:** share of tasks where the target item ended up in the inventory.
- **Efficiency:** optimal number of actions ÷ actions taken, averaged over _solved_ tasks only. That's why bare lfm looks efficient: it only solves the easy ones.
- **Train** is the 30 tasks the Meta Agent sees; **held-back** is 19 tasks it never sees, used to pick each session's best.
- **Bare** means the starting harness: a plain prompt and loop, no changes by the Meta Agent.
- **Latest runs** are the sessions this section currently tracks; each row is one eval of that session's best harness. Bare lfm's ranges are the spread over 2 repeat evals.

**Where we are:** qwen's harness changes take lfm from solving about 1 task in 4 to about 9 in 10. Efficiency is the gap: ~0.67 against Opus's 0.95.

_Caveat:_ the Opus row ran on 2026-12-01, before a fix to how `get_recipe` labels recipe ids (ADR-0014). Same tasks, slightly different tool output. It hasn't been rerun since.

## Timeline

What we changed in the setup before each session, and the best held-back success it reached (tasks the Meta Agent never sees).

```mermaid
timeline
    title Setup changes → best held-back success
    section qwen plays, qwen improves
        s1–s4 : bare qwen already solves every task : best prompt matches Opus on efficiency (0.94 vs 0.95)
    section lfm plays, lfm improves
        s5–s9 : Task Runner swapped to the weak lfm-3-1.7b (bare 0.16) : one conversation per session, nothing reverted : best 0.79 (s9)
    section lfm plays, qwen improves
        s10 : Meta Agent swapped to qwen : 0.84
        s11 : best verdict hidden, edit_file tool : 0.68
        s12 : long-run reliability (worktree, resume, pauses) : 0.63, overthinking found
        s13 : Meta Agent sees lfm's thinking, cut-offs named : harness crashes scored as failures : 0.42 (3 submits)
        s14 : text-only replies named and counted : 0.89
    section same setup, repeated (noise)
        s15–s17 : identical to s14 : 0.89–0.95, so s14 was typical, not lucky
    section world fix
        ADR-0014 : get_recipe labels recipe ids : earlier results not comparable
    section lfm on our own GPU, same setup repeated
        s18–s22 : Task Runner served on our own GPU : 0.63–1.0, every best a prompt rewrite
    section asked to look at waste
        s28–s31 : waste shown per task, told to read solved low-efficiency tasks : 0.89–0.95, efficiency unchanged
```

## Takeaways for self-improving systems so far

What we changed around the Meta Agent, and what each change did. We never told it what fix to make; we changed what it could see and do.
The idea that the more an agent can see directly, the more capable it is, is the prevalent theme.

- **Highlighting task specific constraints** Its prompt says the Task Runner is a small 1.7B model whose thinking is most of each run's cost, and that heavy instructions make it overthink. Once the Meta Agent could also see that thinking (s13), its own note said it shortened the prompt "to reduce cut-off risk", and it moved recipe parsing into code. Cut-offs fell from a fifth of runs to 0–1 per eval.
- **Directing it to errors we want to fix** Cut-offs ("output limit reached during reasoning; no action returned") and text-only replies ("replied with text instead of a tool call") got their own names in its results. In two of the four sessions s14–s17, it wrote recovery code: when the Task Runner replies with text, re-ask for one tool call, up to 3 times. We can't prove the naming caused that (the same setup found it in some sessions and not others), but the one session without the name never found it.
- **Its bugs should be its feedback, not our outage.** Twice a broken harness was treated as infrastructure failure and paused the session: a `NameError` (s13), and a history-trimming helper that sent malformed messages (s18). Now both are graded as failed runs, with the error shown to the Meta Agent so it can fix them.
- **Giving it ways to check its own work.** `validate` (files parse and the harness loads) and refusing submits that changed nothing saved wasted evals. New, untested: `run_tests` tool lets it run pytest on tests it writes for its own code, so a bug like s18's can be caught before a submit spends a full eval on it.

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

## Next

- **A spread for the efficiency arm:** re-evaluate each s28–s31 best three times, as for the earlier baselines.
- **Frontier Meta Agent:** swap only the improver (Claude Opus 5.5) on the same setup, four sessions, and compare against s28–s31.
- **Training lfm itself:** move the best harness's habits into lfm's weights (LoRA), trained on a pool of 331 tasks outside the eval (built). Changed worlds (renamed items, changed rules) come with it, to tell learned habits from a memorised world.
- **Longer runs:** memory or compaction for the Meta Agent's growing context.
