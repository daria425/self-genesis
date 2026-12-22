# Self-Genesis: self-improvement in a Minecraft crafting world

This project explores self-improvement in AI systems through the lens of Minecraft crafting. A small model plays crafting tasks in a simulated world, and a second model reads how it did and rewrites the prompts, tools and code around it, without touching its weights. Every change is scored against tasks the improver never sees. We then fine-tuned the small model on its own winning games with the improved harness, to see whether the harness's gains can move into its weights.

Run-by-run details live in the git history and `journal/`.

## Current scores

_Last updated 2026-12-22. Each row is 3 evals, shown as the range._

| Harness                           | Train success | Train efficiency | Held-back success | Held-back efficiency | Final test success |
| --------------------------------- | :-----------: | :--------------: | :---------------: | :------------------: | :----------------: |
| **Bare lfm**                      |   0.23–0.33   |    0.59–0.68     |     0.11–0.21     |      0.43–0.73       |     0.09–0.18      |
| **s59: harness improved by qwen** |   0.90–0.93   |    0.60–0.67     |     0.89–0.95     |      0.57–0.66       |      0.82–1.0      |
| **Trained lfm, bare harness**     |   0.87–0.93   |    0.65–0.69     |     0.84–0.95     |      0.58–0.66       |     0.82–0.91      |
| _GPT-6.2-sol, bare harness_ ¹     |      1.0      |       0.88       |        1.0        |         0.89         |        1.0         |

**How to read it**

- **Success:** share of tasks where the target item ended up in the inventory.
- **Efficiency:** optimal number of actions ÷ actions taken, averaged over _solved_ tasks only. That's why bare lfm looks efficient: it only solves the easy ones.
- **Train** is the 30 tasks the Meta Agent sees; **held-back** is 19 tasks it never sees, used to pick each session's best.
- **Bare** means the starting harness: a plain prompt and loop, no changes by the Meta Agent.
- **s59** is qwen's latest session under the final rules (lfm makes every move, see takeaways); its row is the session's best harness.
- **Final test** is 11 tasks nobody looks at until the end.
- **Trained lfm** is lfm fine-tuned on its own winning games with s59's harness, then played with the bare harness (see "Did it move into the weights?").
- ¹ **GPT-6.2-sol** is a frontier model playing instead of lfm, for reference: 1 eval, not 3, and without the bare harness's temperature setting, which it refuses.

**Where we are:** qwen's harness changes take lfm from solving about 1 task in 4 to about 9 in 10, on tasks it never saw as well. Fine-tuning lfm on its own wins with that harness gets the same 9 in 10 with the harness taken away. Efficiency is the gap: it has stayed around 0.6–0.7 across sessions and after training, against 0.88 for a frontier model. Repeat evals matter: one eval can flatter a harness (s30's best scored 0.89 held-back once, 0.68–0.74 over three).

## Timeline

What we changed in the setup before each session, and the best held-back success it reached (tasks the Meta Agent never sees).

```mermaid
timeline
    title Setup changes → best held-back success
    section qwen plays
        s1–s4 : bare qwen already solves every task, so we needed a weaker player
    section lfm plays and improves itself
        s5–s9 : lfm-3-1.7b plays (bare 0.16) : best 0.79
    section lfm plays, qwen improves
        s10–s31 : qwen as Meta Agent; it sees lfm's thinking, cut-offs and text replies get names; lfm moves to our own GPU : 0.63–0.95, mostly prompt rewrites, efficiency stuck at 0.6–0.7
    section frontier improver
        s32–s39 : GPT-6.2-sol replaces lfm with code, then dictates each move : not comparable, so the rules moved into code
    section rules enforced in code
        s40–s59 : lfm makes every lookup, the harness may not name items, sealed container : sol 0.84–0.95; qwen 0.89–0.95 (s59) after two false starts (s44–s55)
    section other worlds
        Dec 19 : s59 tested in changed and renamed worlds : holds with changed numbers, lost with made-up names
    section fine-tuning
        Dec 22 : lfm trained on s59's wins, played with the bare harness : 0.84–0.95, as good as s59's harness, also with changed numbers
```

## Takeaways for self-improving systems so far

What we changed around the Meta Agent, and what each change did. We never told it what fix to make; we changed what it could see and do.
The idea that the more an agent can see directly, the more capable it is, is the prevalent theme.

- **Highlighting task specific constraints.** Its prompt says the Task Runner is a small 1.7B model whose thinking is most of each run's cost, and that heavy instructions make it overthink. Once the Meta Agent could also see that thinking (s13), its own note said it shortened the prompt "to reduce cut-off risk", and it moved recipe parsing into code. Cut-offs fell from a fifth of runs to 0–1 per eval.
- **Directing it to errors we want to fix.** Cut-offs ("output limit reached during reasoning; no action returned") and text-only replies ("replied with text instead of a tool call") got their own names in its results. In two of the four sessions s14–s17, it wrote recovery code: when the Task Runner replies with text, re-ask for one tool call, up to 3 times. We can't prove the naming caused that (the same setup found it in some sessions and not others), but the one session without the name never found it.
- **Its bugs should be its feedback, not our outage.** Twice a broken harness was treated as infrastructure failure and paused the session: a `NameError` (s13), and a history-trimming helper that sent malformed messages (s18). Now both are graded as failed runs, with the error shown to the Meta Agent so it can fix them.
- **Rules belong in code, not in the prompt.** When we swapped in a frontier Meta Agent (GPT-6.2-sol, s32–s35), its first change in every session was a planner written in plain code that played the task itself; lfm stayed only as a fallback that never ran. Nothing stopped it, because "lfm makes the decisions" was an assumption in our docs, not something the system checked. Any required step an agent can skip for a better score will be skipped, unless code the agent can't edit makes skipping it fail the run.
- **A rule's false alarms cost as much as its loopholes.** The naming rule (s40 onward) flagged any word in the harness's text that lfm then used, so plain advice like "logs make planks" ended runs when lfm guessed `gather log`. sol quietly reworded its prompt around it; qwen couldn't, and a whole night of qwen sessions (s44–s47) was lost. The warning signs were there from the first eval (most runs flagged, even one run of the untouched starting harness), but nothing stopped the run. Now every run records exactly what the small model was sent, so a rule change is replayed over past runs before it costs anything. A session won't start if the starting harness is flagged, and it stops if after three submits nothing beats the start by a clear margin.
- **A pause can't teach.** We first made a session pause when most runs were flagged. In s52 qwen put advice naming items in its tool descriptions, most runs were flagged, and the session paused. But the pause happened before qwen saw the result, so it never learned why, and after a resume it would have resubmitted the same harness. Now flagged runs come back to the Meta Agent as failed runs with a one-line count ("28 bypassed · 2 done"). In s56 qwen made the harness append a running inventory to every result, most runs were flagged, and it undid the change in its next submit without us stepping in. That inventory only repeated what the sim had already told lfm, so the rule blocks a harmless helper there; allowing it would reopen loopholes, so we kept the rule and accept the cost.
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

## Did it move into the weights?

**Yes, in the worlds where the names are real.** We fine-tuned lfm (a small LoRA adapter) on about 15,000 moves from its own winning games with s59's harness, on 331 tasks outside the eval, all in the original world. The training showed it the bare prompt and tools, not s59's, so whatever helped had to end up in the weights. Then we took the harness away.

Success on train / held-back / final-test tasks, bare harness, range over 3 evals each (2026-12-22):

| lfm         | Original world                    | Changed numbers                   | Renamed                      |
| ----------- | --------------------------------- | --------------------------------- | ---------------------------- |
| Plain       | 0.23–0.33 / 0.11–0.21 / 0.09–0.18 | 0.20–0.23 / 0.16–0.26 / 0.09–0.27 | 0.13–0.17 / 0.00 / 0.09      |
| **Trained** | 0.87–0.93 / 0.84–0.95 / 0.82–0.91 | 0.90–0.97 / 0.90–0.95 / 0.91–1.0  | 0.17–0.20 / 0.05–0.10 / 0.09 |
| _GPT-6.2-sol_ ¹ | 1.0 / 1.0 / 1.0                 | 1.0 / 1.0 / 1.0                   | 1.0 / 1.0 / 1.0              |

- **It learned habits, not recipes.** Trained lfm on its own does as well as plain lfm with s59's harness, and just as well in the changed-numbers world it never trained on, where the recipes it saw are wrong. Efficiency stays around 0.6–0.7, like s59's: the habits came across, the waste came with them.
- **Made-up names still beat it,** as they beat s59's harness. It follows the recipe chain correctly, then reaches for real Minecraft names for the raw materials (`gather oak_log`, `gather oak`: "unknown resource") instead of looking up the made-up ones it was just shown. A quarter of its renamed games end with it giving up in plain text. What the harness taught, and what training copied, still leans on knowing Minecraft. GPT-6.2-sol wins every renamed game, so the world is solvable; it's the small model that needs the familiar words.
- **A bug that only showed up in one tool.** The first training run used a library version that ignored one of lfm's settings (how far apart words are, on a quarter of its layers), so training saw a slightly different model from the one that plays. A trained model that "works" can hide this: the first adapter already won most games. Comparing the loss on the same moves in both tools caught it (0.82 vs 0.49 before any training), and we retrained with the fix.

## Next

The harness's gains moved into the weights, except with made-up names. What's left, in all three worlds:

- **Made-up names:** train on copies of the games with every name swapped for random ones, then test on a fresh set of names. Can lfm learn to read the game instead of recognising Minecraft?
- **Efficiency:** train lfm on the solver's perfect plans. How much of the 0.6–0.7 vs 0.88 gap is learnable? It's also a check for memorising: it should do well in the original world and drop when the rules change.
- **Stacking:** best harness + trained lfm. Do the two add up, or do the same job?

Later:

- memory or compaction for the Meta Agent's growing context, so sessions can run longer.
- experiment with removing guardrails we implemented to prevent GPT-6.2-sol from cheating (writing planner code and dictating recipes), as well as compare with other frontier models. Will they find the same loopholes and cheat again? Would enforcing this in the prompt without any additional guardrails change the outcome?
