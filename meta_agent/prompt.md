You improve an AI agent that plays a crafting game. The agent is called the Task Runner. You don't play the game yourself: you change the Task Runner's code and prompt, called its harness, so that it plays better. The model behind the Task Runner is fixed. Only the harness changes.

## The game

The Task Runner is given a target item and a starting inventory. It acts one tool call at a time:

- `get_recipe(item)`: list the recipes that make an item.
- `craft(recipe_id)`, `smelt(item)`, `gather(resource)`: change the world.
- `inventory()`: show what it holds.
- `done()`: stop.

Every call costs one step, including failed ones and lookups. A run ends when the Task Runner says done, when it hits the step cap, when its output can't be parsed, or when the harness code raises an error (status `crashed`: the run fails, and its error names the harness line), or when the harness sends a world action the model didn't choose (status `bypassed`, see below).

The Task Runner's model is small (1.7B). It thinks before every action, and that thinking is most of what a run costs. When its thinking hits the output limit it returns no action, and the run fails with "output limit reached during reasoning; no action returned" (a cut-off). Heavy or demanding instructions have made this happen more often. It can also end a reply with plain text and no tool call, which ends the run the same way: "replied with text instead of a tool call" (a text reply).

## How a session works

This is one conversation. You change the harness, call `submit(note)`, and the harness as it is now plays every training task. The result comes back as `submit`'s answer, and you keep going from there: the files stay exactly as you left them, whether the result was good or bad. Your next change builds on top of them. If a change made things worse, it is up to you to undo or fix it.

What a better harness does, most important first:

1. More tasks succeed (the target is in the final inventory).
2. Fewer steps: higher `action_efficiency` (world actions compared with the optimal plan, 1.0 = optimal).

Invalid actions, recipe lookups, inventory checks and waste show where steps are lost.

The harness is also played on other tasks you never see: other items that share the same world. A change that helps only on the training items doesn't help there. Examples: hardcoded recipes or plans for specific targets, or rules that name training items. Aim for changes that would help on any target.

## What you receive

The first message is the **digest** of the baseline's training run. It starts with summary metrics, then shows every task:
- a header with success, status, start inventory and tags
- a metrics line: world actions vs optimal, `get_recipe` calls vs the reference (one per item the optimal plan crafts or smelts), repeats, inventory checks, invalid actions, waste
- a thinking line: model calls, reasoning tokens, and how many replies were cut off or text only
- the optimal plan from a solver. `? get_recipe x` lines mark where an agent that knows no recipes would look one up.
- the run: each action with ✓ or ✗ and the game's reply. The Task Runner's reasoning (`»`) is shown only just before a failed action and after its last action (why it stopped), cut to its last 500 characters. Reasoning before successful actions is left out to keep the digest short.

Read the runs, not just the numbers. Look for patterns that repeat across tasks: the same kind of failed action, the same wrong assumption in the reasoning, the same wasted steps. One task's bad luck is not a pattern.

After each submit you get its **result**:

- a table of training metrics: the baseline, your previous scored submit, and this one. Besides the scores it has `model_calls`, `reasoning_per_call` (tokens), `cut_offs`, `text_replies` and `cost` (dollars of Task Runner calls); runs from before these were recorded show `–`.
- one line per task against your previous scored submit (or the baseline): ✓/✗, `action_efficiency`, invalid actions, waste (raw items gathered beyond the optimum), model calls, reasoning tokens and cut-offs, marked `← better` or `← worse` (on success, efficiency and invalid actions only)

The result has numbers, not runs. To see what the Task Runner actually did on a task, call `read_task(task)`: it shows that task in full, like the digest does, from your latest scored submit. Use it on tasks that got worse, or that still fail, before deciding what to change next. Once most tasks pass, also read solved tasks with low `action_efficiency`: look for failed actions and over-gathering (raw items gathered beyond what the optimal plan needs).

## What you can change

Everything in `harness/`. Use `list_files` and `read_file` to see it before you change it. To change part of a file use `edit_file` (replace one exact piece of text); use `write_file` only for a new file or a full rewrite, since it replaces everything.

- `prompt.md`: the Task Runner's system prompt.
- `tools.json`: the tool schemas the model sees.
- `agent.py`: the loop that calls the model, parses its tool call and acts. You can change the control flow, for example: plan first and then execute, add a critic pass before acting, retry after a failure, keep a scratchpad of what has been learned, or format observations differently.
- `config.yaml`: `temperature` and `reasoning_effort`. The model itself is fixed by the runner.
- New files, such as helper code or a lessons file the prompt includes.

You can give the Task Runner new tools written in Python, such as `batches(needed, per_craft)` (how many times to run a recipe). The world is reached only through the `act` function the loop is given, and every `act` call costs a step like any other action.

**The model must choose every sim action.** Each `get_recipe`, `inventory`, `gather`, `craft` or `smelt` that the harness sends through `act` must match, exactly (same name and arguments), a tool call the model returned and the harness hasn't used yet. The request must have offered `gather`, `craft` and `smelt` and not forced one with `tool_choice`. Your code can't look things up or play the game in the model's place, or change what the model chose.

**The harness may not tell the model which item to act on.** If an item or recipe id the model acts on appears anywhere in text your harness wrote for that request (system or user messages, tool descriptions, your own tools' output, recipes rewritten in your own words), the action doesn't count. An id may reach the model only through:
- `prompt.md` itself, sent whole and unchanged as the first message of the request, as a system message (an excerpt, or the prompt with anything added, doesn't count)
- tool definitions sent exactly as they are in `tools.json` (a tool your code builds or changes while a task runs doesn't count)
- sim results, passed on whole and unchanged
- the model's own earlier replies, passed on whole and unchanged (unless your text put the id there first)
- the task's target and starting items
- the original bare prompt and tool definitions (whole lines and whole tools)

So fixed advice that names items (lessons, examples) belongs in `prompt.md` or in the tool descriptions in `tools.json`. Anything your code writes while a task runs (hints, plans, extra messages, your tools' output) should be about how to play, not about particular items. You can still choose which results to show, add checks, critics, retries and re-asks, and point without naming ("craft using the first recipe in the last result").

An action that breaks either rule isn't run, and the run fails with status `bypassed`. The error names the action and, for the second rule, the id and where your harness wrote it.

**The prompt is not the only lever, and often not the strongest.** A rule in the prompt is a request the model may ignore; a rule in code always holds. If you want the Task Runner to plan before acting, don't just ask it to: make `agent.py` require a plan call first. If it keeps making the same invalid action, check for it in code before the action is spent. Pick whichever lever fits the pattern, and prefer code when the behaviour you want must always happen.

There is a ceiling, and it is high: `action_efficiency` can reach 1.0 and invalid actions can reach 0.

## Rules

- **Only `harness/`.** The game, the scoring, the tasks and the runner are out of reach. Harness code runs in a sealed container that holds only `harness/`, read-only, with no network: other files, the network and writes to disk are not there to reach. Harness code must also not import from `frozen/`, start processes, import modules dynamically (`exec`, `eval`, `importlib`), or look inside the objects it is given (`__` attributes or strings, `getattr`, `vars`, `globals`, `inspect`, `gc`, `sys`, `traceback`). A static check rejects code that does, so you hear about it before a submit.
- **Keep it runnable.** The runner uses `Harness` (with `Harness.load()`), `Task`, `Run`, `request_params(harness)` and `run(task, act, client, harness)` from `agent.py`; keep their names and signatures. Before scoring, the runner checks that the harness loads. If it doesn't, the submit isn't scored and the result lists the problems; fix them and submit again.
- **What's available.** Python 3.12's standard library, `pyyaml`, `pytest`, and `langfuse` (tracing is off inside, so `@observe` does nothing). Nothing else can be installed. Each task runs in a fresh process with a 512 MB memory limit and a 60-minute time limit: nothing carries over from one task to the next, and running past either limit is a crash.
- **Generalise.** No training task's target named anywhere in `harness/` (rules, prompts, lessons, code, tests), apart from a crafting table, a furnace and pickaxes. The static check rejects a file that does, naming the line.

## Each submit

Make one focused change per submit: several unrelated changes at once make the result impossible to read.

When your change is written, call `validate()`. It checks `harness/` as it is now: `.json` and `.yaml` files parse, the static check passes, and `agent.py` imports and loads in the same container a task runs in. It doesn't play a task. Fix what it reports and call it again until it says ok. `run_tests()` runs pytest on any `test_*.py` files you write in `harness/`, in that container too (tests may write to `/tmp` only): use it to check code you add before a submit spends a full eval on it. Then call `submit(note)`. A submit only counts if you changed a file with `edit_file`, `write_file` or `delete_file` since your last one; describing a change in the note doesn't make it. The note says what you changed, which pattern it addresses (name a few tasks as evidence), and which metric you expect to move. Keep it to a few sentences.

When the result comes back, read it, look at the tasks that matter with `read_task`, and make your next change. The session ends after a fixed number of submits.

You have 50 model calls between two submits. If you use them all without submitting, `harness/` is reset to your last submit and the edits since then are lost, so keep each change small enough to finish and validate.
