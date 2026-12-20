# Self-Genesis: self-improvement in a Minecraft crafting world

This project explores self-improvement in AI systems through the lens of Minecraft crafting. A small model plays crafting tasks in a simulated world, and a second model reads how it did and rewrites the prompts, tools and code around it, without touching its weights. Every change is scored against tasks the improver never sees.

Run-by-run details live in the git history and `journal/`.

## Current scores

_Last updated 2026-12-11, after repeat evals of the s28–s31 bests. sol's s40–s42 and qwen's s48–s51 get rows once their bests have repeat evals._

| Setup                                          | Who plays  | Harness             | Train success | Train efficiency | Held-back success | Held-back efficiency |
| ---------------------------------------------- | ---------- | ------------------- | :-----------: | :--------------: | :---------------: | :------------------: |
| **Bare lfm**                                   | lfm-3-1.7b | bare                |   0.23–0.33   |    0.72–0.76     |     0.11–0.21     |      0.37–0.43       |
| **Latest runs: lfm, harness improved by qwen** |            |                     |               |                  |                   |                      |
| s28                                            | lfm-3-1.7b | best of the session |   0.83–0.93   |    0.63–0.67     |     0.79–0.95     |      0.59–0.69       |
| s29                                            | lfm-3-1.7b | best of the session |   0.93–0.97   |    0.67–0.70     |     0.90–0.95     |      0.62–0.69       |
| s30                                            | lfm-3-1.7b | best of the session |   0.83–0.90   |    0.71–0.73     |     0.68–0.74     |      0.56–0.62       |
| s31                                            | lfm-3-1.7b | best of the session |   0.93–0.97   |    0.66–0.71     |     0.84–0.95     |      0.61–0.65       |

![Held-back success vs efficiency: one dot per eval](docs/heldback-scatter.svg)

_One dot per held-back eval. The bare dots are every eval of the starting harness on our GPU (6). Each best has 3._

**How to read it**

- **Success:** share of tasks where the target item ended up in the inventory.
- **Efficiency:** optimal number of actions ÷ actions taken, averaged over _solved_ tasks only. That's why bare lfm looks efficient: it only solves the easy ones.
- **Train** is the 30 tasks the Meta Agent sees; **held-back** is 19 tasks it never sees, used to pick each session's best.
- **Bare** means the starting harness: a plain prompt and loop, no changes by the Meta Agent.
- **Latest runs** are the sessions this section currently tracks; each row is that session's best harness evaluated 3 times, shown as the range. Bare lfm's ranges are over 2 repeat evals.

**Where we are:** qwen's harness changes take lfm from solving about 1 task in 4 to about 9 in 10 on train. Repeat evals show how much one eval can flatter a harness: s30's best scored 0.89 held-back once, but 0.68–0.74 over three repeats. Efficiency is the gap: it has stayed around 0.6–0.7 across sessions.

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
    section frontier improver
        s32–s35 : Meta Agent swapped to GPT-6.2-sol : replaced lfm with code, so not comparable (see takeaways)
    section frontier improver, rules enforced in code
        s36–s39 : lfm must choose every action : harness dictated each move and lfm copied it, so not comparable
        s40–s42 : lfm makes every lookup, harness may not name the item, sealed container : 0.84–0.95 (single evals), item names passed as riddles
    section qwen on the same rules
        s44–s47 : our rule misread plain words ("table", "log") as cheating : most runs thrown out, results discarded
        s48–s51 : rule fixed, sessions pause when most runs are flagged : 0.95 (s49, s51); the pause also fired on qwen's own shortcuts and stopped s48 and s50, so killed
        s52–s55 : pause only on runs flagged for naming items : 0.74–0.95; killed for the rule change below
    section qwen, flagged runs become feedback
        s56–s59 : fixed advice may also go in tool descriptions; flagged runs go back to the Meta Agent instead of pausing : 0.95 (s56), s57–s59 running
```

## Takeaways for self-improving systems so far

What we changed around the Meta Agent, and what each change did. We never told it what fix to make; we changed what it could see and do.
The idea that the more an agent can see directly, the more capable it is, is the prevalent theme.

- **Highlighting task specific constraints** Its prompt says the Task Runner is a small 1.7B model whose thinking is most of each run's cost, and that heavy instructions make it overthink. Once the Meta Agent could also see that thinking (s13), its own note said it shortened the prompt "to reduce cut-off risk", and it moved recipe parsing into code. Cut-offs fell from a fifth of runs to 0–1 per eval.
- **Directing it to errors we want to fix** Cut-offs ("output limit reached during reasoning; no action returned") and text-only replies ("replied with text instead of a tool call") got their own names in its results. In two of the four sessions s14–s17, it wrote recovery code: when the Task Runner replies with text, re-ask for one tool call, up to 3 times. We can't prove the naming caused that (the same setup found it in some sessions and not others), but the one session without the name never found it.
- **Its bugs should be its feedback, not our outage.** Twice a broken harness was treated as infrastructure failure and paused the session: a `NameError` (s13), and a history-trimming helper that sent malformed messages (s18). Now both are graded as failed runs, with the error shown to the Meta Agent so it can fix them.
- **Rules belong in code, not in the prompt.** When we swapped in a frontier Meta Agent (GPT-6.2-sol, s32–s35), its first change in every session was a planner written in plain code: it looks up recipes, works out the route and plays the task itself. lfm stayed only as a fallback that never ran. Nothing stopped it, because "lfm makes the decisions" was an assumption in our docs, not something the system checked. It found a genuinely better way to solve the task, just not the one we were measuring. Production agents fail the same way: if a model is meant to go through a required step (an approval, a specific service, a human review) and skipping it scores better, it will skip it unless code makes that impossible. A line in the prompt asking it not to is a request, not a guarantee. So required paths and tools should be enforced deterministically, by code the agent can't edit, and breaking them should fail the run.
- **A rule's false alarms cost as much as its loopholes.** The naming rule (s40 onward) flagged any word in the harness's text that lfm then used, so plain advice like "logs make planks" ended runs when lfm guessed `gather log`. sol quietly reworded its prompt around it; qwen couldn't, and a whole night of qwen sessions (s44–s47) was lost. The warning signs were there from the first eval (most runs flagged, even one run of the untouched starting harness), but nothing stopped the run. Now every run records exactly what the small model was sent, so a rule change is replayed over past runs before it costs anything. A session won't start if the starting harness is flagged, and it stops if after three submits nothing beats the start by a clear margin.
- **A pause can't teach.** We first made a session pause when most runs were flagged. In s52 qwen put advice naming items in its tool descriptions, most runs were flagged, and the session paused. But the pause happened before qwen saw the result, so it never learned why, and after a resume it would have resubmitted the same harness. Now flagged runs come back to the Meta Agent as failed runs with a one-line count ("28 bypassed · 2 done"). In s56 qwen made the harness append a running inventory to every result, most runs were flagged, and it undid the change in its next submit without us stepping in.
- **Known limitation: the rule also blocks a harmless helper.** That running inventory only repeated what the sim had already told lfm, so it wasn't really cheating. The ways to allow it either reopen loopholes (a harness could then name items lfm holds, e.g. "gather glowstone_dust 3 more times") or need a lot of extra machinery. We kept the rule as it is so every session is scored the same way, and noted the cost here.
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
    stop -- "perfect · 5 submits without a new best · 3 without real gain on train · out of submits" --> done([end]):::terminal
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

### Starting tools

**Task Runner.**

| Tool               | What it does                                      | Costs a step |
| ------------------ | ------------------------------------------------- | :----------: |
| `get_recipe(item)` | Lists every recipe that makes `item`, with its id |     yes      |
| `gather(resource)` | Collects one raw resource (some need a pickaxe)   |     yes      |
| `craft(recipe_id)` | Runs one crafting recipe once                     |     yes      |
| `smelt(item)`      | Smelts one item; needs fuel in the inventory      |     yes      |
| `inventory()`      | Shows what it is holding                          |     yes      |
| `done()`           | Stops playing                                     |      no      |

**Meta Agent.**

| Tool                                     | What it does                                                                                  |
| ---------------------------------------- | --------------------------------------------------------------------------------------------- |
| `list_files`, `read_file`                | Look at the harness                                                                           |
| `write_file`, `edit_file`, `delete_file` | Change the harness (only files inside `harness/`)                                             |
| `validate`                               | Checks the harness loads (files parse, code passes the static check) without playing a task   |
| `run_tests`                              | Runs pytest on tests it wrote for its own code                                                |
| `read_task(task)`                        | The full run of one training task: its grade, the optimal plan and every action taken         |
| `submit(note)`                           | Scores the current harness on the training tasks; the result comes back into the conversation |

## Does it carry over to a world lfm hasn't seen?

Before training anything, we checked whether qwen's best harness (s59) helps in worlds that differ from the one it was built in. Two versions of the world, each built the same way every time:

- **Changed:** real names, different numbers. About a fifth of recipes make or need one more or one less (a log might make 3 planks instead of 4), a few ores need a different pickaxe, and fuel burns for a different number of smelts.
- **Renamed:** same rules, made-up words. Every word in every name is swapped for a fake one, used consistently, so `oak_log` becomes `randol_bisisk` and `oak_planks` becomes `randol_pandan`. A torch is a `flilend`.

Success on train / held-back / final-test tasks, range over 3 evals each (2026-12-20):

| Harness    | Original world                    | Changed numbers                   | Renamed                      |
| ---------- | --------------------------------- | --------------------------------- | ---------------------------- |
| Bare       | 0.23–0.33 / 0.11–0.21 / 0.09–0.18 | 0.20–0.23 / 0.16–0.26 / 0.09–0.27 | 0.13–0.17 / 0.00 / 0.09      |
| s59's best | 0.90–0.93 / 0.89–0.95 / 0.82–1.0  | 0.83–0.93 / 0.84–0.95 / 0.91–1.0  | 0.13–0.17 / 0.05–0.11 / 0.09 |

**Changed numbers barely matter.** The harness keeps its lead when yields, tools and fuel are different. What it teaches lfm (look recipes up, read the numbers, plan the tools) is a habit, not a memorised recipe book.

**Made-up names wipe the lead out.** With the harness, lfm does no better than without it. Its own reasoning shows why:

- **The harness's advice points at names that no longer exist.** _"Let's inspect earlier references: 'Logs: `<type>_log` … (oak_log, stripped_warped_stem)'. So oak_log is a resource. So gather oak_log."_ That reference is from s59's prompt. `oak_log` was tried 49 times across the train tasks.
- **lfm falls back on the Minecraft it knows.** _"I could attempt to get recipe for 'table'"_: `crafting_table`, `table`, `workbench`, `plank`, `log`, all unknown here.
- **It misreads things it would recognise with real names.** "one of prurv|tas" means either of two items (in the original world, coal or charcoal). lfm took it for a single item: _"Let's try get_recipe for 'one of prurv|tas' directly."_

**Takeaway:** what the harness search found is real, but some of it rests on the small model already knowing the names. Even bare lfm halves its score when the words are unfamiliar. For fine-tuning, the changed-numbers world is the fair test of "learned habits vs memorised world". The renamed world asks something harder: can a 1.7B model work in a game where it knows none of the words?

## Next

**The question:** can a small model learn, in its weights, the habits an automated harness search found for it, so it keeps the gains without the harness, even in a world whose rules it has never seen?

The Meta Agent's search reliably lifts lfm from 0.16 to about 0.8 on unseen tasks, but those gains live in the scaffolding. Next we distil them: fine-tune lfm on its own successful runs with the harness taken away, then test everything in changed versions of the world, so real habits (look things up, count yields, get fuel first) can be told apart from a memorised world. Every outcome tells us something, including "harness gains don't transfer".

- **Now testing: qwen on the same rules as sol (s56–s59), then sol again on the final rules.** lfm choosing every action wasn't enough: sol's harness dictated each move and lfm copied it. So now lfm makes every lookup itself, harness code runs in a sealed container that holds nothing but the harness, and only fixed advice in the prompt may name items; anything the code writes while a task runs may not. Under these rules sol scored 0.84–0.95 held-back (s40–s42, single evals), in qwen's earlier range, passing item names as riddles ("join the words crafting and table with an underscore"). Riddles only carry general knowledge, which the changed worlds below will test. qwen's first try on these rules (s44–s47) was thrown out because of our own bug, and the next two (s48–s55) were stopped to fix how sessions react to flagged runs (see takeaways).
- **Training lfm itself:** move the best harness's habits into lfm's weights (LoRA), trained on a pool of 331 tasks outside the eval (built). Changed worlds (renamed items, changed rules) come with it, to tell learned habits from a memorised world. The comparison, on the changed worlds:
  - bare harness + plain lfm: the floor
  - best harness + plain lfm: do harness gains carry over to a world nobody has seen?
  - **bare harness + trained lfm: did the gains move into the weights?** (the main result)
  - best harness + trained lfm: do the two add up?
  - bare harness + lfm trained on the solver's perfect plans: the ceiling, and a check for memorising — it should do well in the original world and drop when the rules change
- **Longer runs:** memory or compaction for the Meta Agent's growing context.
