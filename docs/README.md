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

- **Split models (s10 on):** qwen improves, lfm plays. qwen read failing tasks after each result and changed code, not just the prompt. In two submits, training success went from 0.27 to 0.87 and held-back from 0.16 to 0.84. That stayed the best lfm result until s14.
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

**Naming the failures (s13–s14)**

- **s13:** with thinking visible, the Meta Agent's own note says it shortened the prompt "to reduce cut-off risk", and it moved recipe parsing into a code tool. Cut-offs fell to 0–1 per eval. A new failure took their place: on the hardest tasks, after ~70 calls, lfm ended with a text "status update" instead of an action. Its best held-back was 0.42 (3 submits).
- **A crash is the Meta Agent's mistake, not ours:** one s13 submit raised a `NameError` on every task, and the runner treated that like a provider outage and paused. Now a crashing harness is scored as failed runs, with the error and line shown to the Meta Agent.
- **s14:** text-only replies got their own name and count, like cut-offs. In its very first submit, the Meta Agent added recovery: when lfm replies with text instead of an action, re-ask for one tool call (cut-offs aren't covered; see below). That's the lever we had kept as a possible hint. It found it unprompted. We can't credit the naming for that, though: s14's first message was identical to s13's (both reused one cached baseline), so the difference is the Meta Agent's own variance. Best: **training 0.93, held-back 0.89**, the best lfm result so far, at about $0.80 per submit. From submit 5 on, no run ended without an action.
- **How s14's recovery works:** the bare harness ends a run as soon as lfm's reply has no usable tool call. s14's Meta Agent changed that: if lfm replied with text instead, the harness keeps the reply, tells lfm "respond with exactly one tool call", and asks again, up to 3 times in a row. The count resets after every real action. A cut-off reply holds only reasoning and no text, so it isn't re-asked and still ends the run. Cut-offs are rare now (2 of ~245 runs in five repeat evals of s14's best), so this gap costs little.

```mermaid
flowchart TD
    A[Ask lfm for its next move] --> B{Reply has a usable tool call?}
    B -- yes --> C{done?}
    C -- yes --> E[Run ends: done]
    C -- no --> D[Do the action in the sim, reset retry count]
    D --> A
    B -- no --> F{Reply has text and fewer than 3 retries?}
    F -- "no (bare harness always lands here)" --> G[Run ends: unparseable]
    F -- yes --> H["Add the reply, plus 'respond with exactly one tool call'"]
    H --> A
```

- **What's still flat:** action efficiency stays around 0.6–0.7. lfm now finishes almost every task, but not with tight plans. At this level, submits differ by one task out of 30, which is noise.

**How much is noise? (runs A and B)**

- **Task Runner noise (run A):** s14's best harness, evaluated 5 times: training 0.87–0.93, held-back 0.84–0.89. One task either way is noise, and the same harness can move held-back by two.
- **Meta Agent noise (run B):** three more sessions with exactly s14's setup.

| session | wrote the retry fix? | best training | best held-back |
| ------- | -------------------- | ------------- | -------------- |
| s14     | yes, submit 1        | 0.93          | 0.89           |
| s15     | no, prompt only      | 0.97          | 0.89           |
| s16     | no, prompt only      | 0.83          | 0.89           |
| s17     | yes, submit 2        | 0.93          | 0.95           |

- **Every session reaches about 0.9,** most of it in the first submit's prompt rewrite (0.23 → ~0.8). s14 was typical, not lucky.
- **The retry fix is a real finding, but not the reason for the scores.** Half the sessions wrote a change to the control loop in code, unprompted and early, and kept it. That's the Meta Agent improving more than its prompt. But sessions without it score the same, so at this ceiling success can't tell the two routes apart.
- **Caveats on the retry fix:**
  - Retrying on an unusable reply is a common pattern, so the Meta Agent found the right known fix, not a new idea.
  - The results name the failure outright ("replied with text instead of a tool call"), which points straight at it. s13, the one session run without that name, didn't find it.
  - Whether it makes runs more robust (fewer runs ending without an action, steadier scores across repeat evals) is still untested.

**A bug in our world (ADR-0014)**

- `get_recipe` listed recipes as `dye_light_gray_wool: ...`, and nothing said the first word was a recipe id. lfm took ids for item names: in s15 it called `get_recipe("dye_light_gray_wool")` 80+ times, and s15's best submit was a prompt warning about exactly that. Lines now say `craft recipe id dye_light_gray_wool: ...` or `smelt iron_ore: ...`.
- On the bare harness, crafting or smelting with the wrong kind of name dropped from 29 to 10 per eval.
- Everything above ran on the old wording, so the next sessions start a new baseline.

**Our own GPU for the Task Runner**

- Liquid's shared endpoint kept rate-limiting us, so lfm now runs on a rented GPU (one RTX 4090) that serves only us. Success matched Liquid's on the same harnesses; lfm thinks ~10–15% more per call there.
- Results from Liquid and from our own GPU are kept as separate arms and never compared directly.

**A baseline at scale (s18–s22)**

Same setup as s14–s17, on the fixed world and our own GPU. We planned ten sessions and stopped after five to move on to the next experiment.

| session | how it ended                 | best training (success / efficiency) | best held-back (success / efficiency) | code changes it tried                           |
| ------- | ---------------------------- | ------------------------------------ | ------------------------------------- | ----------------------------------------------- |
| s18     | paused at submit 2 (our bug) | 0.83 / 0.67                          | 0.74 / 0.60                           | history trimming (broke every request)          |
| s19     | all 8 submits                | 0.97 / 0.77                          | 0.95 / 0.68                           | a scratchpad of known recipes                   |
| s20     | 5 submits without a new best | 0.93 / 0.71                          | 1.00 / 0.67                           | an inventory tracker                            |
| s21     | stopped by us at submit 4    | 0.87 / 0.64                          | 0.63 / 0.56                           | none                                            |
| s22     | stopped by us at submit 6    | 0.73 / 0.68                          | 0.79 / 0.57                           | fact extraction; skipping "bad" actions (→ 0.0) |

- **Every best was a prompt rewrite.** All five sessions tried code, and none of it won. The closest was s20's inventory tracker: the best efficiency of any submit (0.79 training, 0.82 held-back), but it lost a task, so it wasn't picked.
- **No session wrote the retry fix** this time (two of four did in s14–s17). Fewer text replies on the fixed world may have removed the reason, but we haven't checked.
- **The spread is wide:** held-back 0.63–1.0 from the same setup. A new setup has to clear that range, not one session, before we call it better.
- **Efficiency stays at 0.64–0.77 training.** That's the number the next experiment targets.

**Pointing it at efficiency (s28–s31)**

The Meta Agent's results now show each task's waste (raw materials gathered beyond the optimum), and its prompt asks it to read solved tasks with low efficiency, not only failing ones. Four sessions, otherwise the same setup as s18–s22.

| session | how it ended                 | best | best training (success / efficiency) | best held-back (success / efficiency) | what the best changed                                                           |
| ------- | ---------------------------- | ---- | ------------------------------------ | ------------------------------------- | ------------------------------------------------------------------------------- |
| s28     | all submits                  | 9    | 0.93 / 0.66                          | 0.95 / 0.65                           | prompt: a "critical knowledge" section (planks are crafted, not gathered, ...)  |
| s29     | 5 submits without a new best | 3    | 0.93 / 0.69                          | 0.95 / 0.67                           | prompt: "never guess resource names"                                            |
| s30     | all submits                  | 5    | 0.90 / 0.69                          | 0.89 / 0.60                           | **code:** plan the whole recipe chain in one call, then execute                 |
| s31     | all submits                  | 5    | 0.97 / 0.67                          | 0.95 / 0.59                           | **code:** each observation repeats the action that caused it; plus prompt rules |

- **Success got steadier, efficiency didn't move.** Best held-back success landed at 0.89–0.95 in all four sessions (0.63–1.0 before). Training efficiency stayed at 0.66–0.69, inside the old range, and waste went slightly up. On the 20 training tasks every best solved, s19 from the previous arm is still the most efficient harness.
- **Mostly, it didn't do what we asked.** Only s31 read solved tasks (5 of its 7 reads) and wrote a fix aimed at waste ("gather the minimum"); that submit lost a task and wasn't picked. s29 re-read the same failing task three times. No session used the new `run_tests` tool.
- **Code is back in the best harnesses.** In two sessions the best includes a code change, not just a prompt: a plan-then-execute loop (s30) and observations that repeat their action (s31). In s18–s22 every best was a prompt rewrite; the last code change in a best was s14/s17's retry fix.
- **Steadier success may not be this change.** Four sessions is a small sample, and each best has been evaluated once; re-evaluating each best three times comes next.
