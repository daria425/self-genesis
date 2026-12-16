# Self Genesis

A Minecraft-based self-evolving agent. The agent revises its own scaffolding (prompts, memory, workflows and executable components) while the underlying model stays fixed.

## Core idea

The project rests on two things: a **task** the agent is given, and **evaluation criteria** that are measurable and can be improved against.

- **Task:** craft a target item in a Minecraft-style crafting tree, with limited resources and time.
- **Eval:** execute the agent's plan in a mini engine. Was it valid, was the target reached, and at what cost?

The inputs are fixed: Minecraft source data, the goal and the evals. Everything in between is the part that gets improved.

## The simulation

- **State:** inventory, plus the tools held (pickaxe tier matters).
- **Actions:** `get_recipe(item)`, `craft(recipe_id)`, `smelt(item)`, `gather(resource)`, `inventory()`. Each call does one unit of work and costs 1 step (see `journal/0002`).
- **Raw materials:** non-craftable items are obtained through `gather`, which has a cost and a tool requirement (e.g. iron needs a stone pickaxe, diamonds need an iron pickaxe).
- **Quirks to keep:** one log makes four planks, recipes accept any plank type, and smelting needs fuel. These are where agents trip up, which is what makes the eval interesting.

## Evaluation

The grader is code-based. It reads the **final inventory**, never the agent's text. Scoring goes beyond pass/fail, because a solver (BFS or a small ILP over the recipe graph) computes the optimal plan to compare against.

| Metric            | Meaning                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------ |
| Success           | Target item is in the inventory                                                                        |
| Action efficiency | Optimal steps vs. world actions taken (`gather`/`craft`/`smelt`); lookups left out                     |
| Lookups           | `get_recipe` calls vs. one per item the plan crafts or smelts; repeats and `inventory` calls counted   |
| Waste             | Raw resources consumed beyond the minimum                                                              |
| Invalid actions   | Number of failed actions                                                                               |
| Failure reasons   | Specific messages, e.g. `craft iron_pickaxe failed: missing 1 stick`, `smelt iron_ore failed: no fuel` |
| Thinking          | Model calls, reasoning tokens, replies cut off at the output limit without an action, and cost        |

## What the agent can change

After each round, the agent receives the evaluation data and decides which parts of its harness to change to improve results.

**lfm must do the playing** (ADR-0020, ADR-0021, ADR-0022; enforced by the frozen runner, a break ends the run `bypassed`): every sim call, lookups included, must be a tool call lfm chose; harness code can't look anything up or act itself; and text the code writes during a task may not name the item lfm acts on. Fixed advice in `prompt.md`, sent whole, may name items. Harness code runs in a sealed container. The levers below work within that:

- **Self-written tools:** helpers that work on what lfm has already seen, e.g. `batches(needed, per_craft)` (how many times to run a recipe), or a check of lfm's chosen action before it is spent. A tool that touches the sim or names items for lfm breaks the rule.
- **Planner code:** a planning function over the recipes lfm looked up (e.g. a checklist of what's still missing), which points without naming ("the first recipe in the last result"). Code that plans and dictates each move (s36–s39) breaks the rule.
- **Lessons memory:** failures become rules (e.g. "yields round up, so craft 2 batches for 5 sticks"), kept in `prompt.md` if they name items. Each rule goes through a regression check so it doesn't hurt tasks that already passed.
- **Context formatting:** compact recipe table vs. raw JSON, tree vs. flat list. Data is always stored in one format; the harness decides how to present it to the LLM.
- **Control flow:** plan-then-execute vs. ReAct, a critic pass before acting, replan-on-failure with a retry budget.

## Architecture

The system behaves as one cumulative agent, but it is split into **two agents that never share a sandbox**:

- **Meta Agent:** reads evaluation results and edits the harness code. It is the improver; "improver" and "Meta Agent" mean the same thing.
- **Task Runner:** the harness being improved. It crafts in the sim.

Use these two names everywhere (code, docs, ADRs), not "task agent" or "meta-agent".

**Rule:** the Meta Agent must never be able to touch the thing that scores it.

```
harness/          ← Meta Agent CAN edit (this is "the agent")
  prompt.md
  tools.py        # helpers over what lfm has seen, e.g. batches(needed, per_craft)
  planner.py
  config.yaml     # model choice, retry budget, control flow

frozen/           ← read-only, lives outside the sandbox
  sim/            # inventory, craft rules
  grader/         # scoring + failure reasons (code-based)
  solver/         # optimal plan, used for action efficiency and the lookup reference
  tasks/          # dev / selection / test splits
```

## Models

- Use a **non-frontier** model, accessed through something like OpenRouter.
- The Task Runner is a deliberately weak model (`liquid/lfm-3-1.7b`), so there is room to improve. The Meta Agent is a stronger but still non-frontier model (`qwen/qwen3.7-flash`). Both used lfm until 2026-12-04; lfm couldn't do the Meta Agent's job (see `journal/0011`). The Meta Agent's design is still the interesting part, not a strong model doing the work.
- Later, swap only the Meta Agent for a frontier model to see whether it improves results: `openai/gpt-6.2-sol` (ADR-0019).

## Build order

A rough sequence. Each phase gets its own short plan before it starts. After the solver we built a thin vertical slice (Task Runner → grade → Langfuse scores) before tasks, so each piece was tied to a real run.

1. **Recipe data:** vendor an mcmeta snapshot and normalise it into our own format. Done; no reachability filter (see `journal/0006`).
2. **Sim:** inventory, the five actions, gather costs and tool tiers, fuel, the step cap, and specific failure reasons. Done; structured action data in `journal/0007`.
3. **Solver:** an ILP that computes the optimal plan for a task. Each plan is checked by replaying it in the sim. Done.
4. **v0 Task Runner:** a bare ReAct harness on OpenRouter over native tool calls (`journal/0009`), traced in Langfuse. Done. Its code runs in a Docker container since ADR-0022.
5. **Grader:** metrics built from the final inventory and the action log, exported as JSON. No text rendering for now; it gets added only if the Meta Agent struggles with the JSON. Done.
6. **Episode runner and model client:** `run_episode` solves, plays, grades and pushes scores to the trace; our own OpenRouter client (`journal/0008`). Done.
7. **Tasks:** targets plus starting inventories, split into buckets (see `journal/0005`). Done; picked once by `scripts/pick_tasks.py` into `frozen/tasks/tasks.json`.
8. **Eval runner:** runs a harness over a set of tasks and produces the reports. Done (`frozen/runner/eval.py`, `scripts/eval.py`); the runner, not the harness, decides each run's status.
9. **v0 Meta Agent:** reads the reports, edits `harness/`, and its changes go through the accept/reject gate.
   - **Long runs:** unattended sessions (overnight, N ≫ 3): own worktree, reset when stuck, resume after a crash or pause, credit floor, stop after K submits without a new best, context cap, infra reruns, longer retries, `progress.md`. Built (ADR-0010 revision 2026-12-05 (2)); not yet tried on a long run. Memory/compaction comes after.
10. **Experiments:** compare the levers, then swap only the Meta Agent for a frontier model.

## How we work together

This is a collaboration, not a hand-the-keys-over build.

- **New session? Start by revieing key files: handoff.md, logs/ journal/ and langfuse traces** These files/directories have the most overview and background content for you to understand whats going on, read files as needed after that
- **Keep README.md up to date** - This contains an overview of meaningful results and progress from our test so it is important we check it, and when we get something meaningful log it there. This doc is for HUMANS to read not Claudes so it does not need run instructions and excessive technical detail, current tone is perfect
- **Plan mode per phase.** Before starting a phase, propose a short approach (which files, which interfaces, what is deliberately deferred) and wait for a go-ahead. Small decisions _within_ an agreed phase don't need a check-in.
- **Don't silently re-scope.** If a phase needs something not in this file (a new dependency, a schema change, a reordering), raise it and get agreement before going ahead.
- **Testing bar is decided per phase**, not fixed upfront. One hard requirement: pure functions are fully unit tested.
- **Slow tests are manual.** Tests marked `slow` (e.g. solving every task in `frozen/tasks/tasks.json`) are skipped by default. Run `uv run pytest -m slow` after any change to the world (recipes, sim rules) or the solver.
- **No useless tests** - Tests should be checking for meaningful items, edge cases etc. We do not need to check whether an import works or that a a string is a string
- **This doc reflects real decisions** made in a planning session, not aspirations. If something here turns out to be wrong once we're building, fix the doc; don't quietly diverge from it.
- **Overview and major decisions here only.** This doc is a source of truth for the project idea and overall conventions. Use architecture-decision-records skill for plans and decisions made as we build. When needed update this doc if anything major changes following discussion

## Tech details

- Language: Python. `uv` for packages, `pytest` for tests.
- Model access: OpenRouter, with one pinned provider per model. A deliberately small, fast, open-weight model (so it can be LoRA-tuned later): `liquid/lfm-3-1.7b` for the Task Runner since 2026-12-02 (qwen3.7-flash before; see `journal/0008`), on Liquid until 2026-12-09 and on our own vLLM server since (`journal/0016`). The Meta Agent runs `qwen/qwen3.7-flash` on Alibaba since 2026-12-04 (`journal/0011`).
- Recipe data: a vendored snapshot of misode/mcmeta, normalised into our own format (see `journal/0001`). Accuracy to real Minecraft is not the priority.
  - https://github.com/misode/mcmeta/tree/data-json/data/minecraft/recipe
- Solver: ILP via `pulp`, solved with HiGHS (`highspy`) (see `journal/0003`).
- Tracing: Langfuse Cloud, from v0.
- Isolation: harness code (every episode, `validate`'s load check, `run_tests`) runs only in a Docker container holding just `harness/`, read-only, with no network (ADR-0022, image in `frozen/container/`, built on first use). The runner, sim, grader and model client run outside it and never import `harness/`. The Meta Agent itself isn't containerised: its file tools are confined to `harness/`. Docker is required on both machines; no Docker, no eval.
- Decisions: ADRs live in `journal/`.
- Logging: logging or structlog (later maybe) only, no raw debug prints

## Observability

`observability/` is our own dashboard, built so "is it done, how are the scores, is the pod still billing, does the box need cleaning" can be answered without asking. It shows the lane (session, submit, eval progress, died/stalled), every session's scores, box health, the GPU pod and credit, and each episode's trace (model calls, what was sent, actions, grade). It only reads: `runs/`, the improve logs, the box, and the RunPod and OpenRouter APIs. It runs on the box, bound to localhost, reached over an SSH tunnel, so keys stay in the box's `.env`. How to run it and what each view shows: `observability/README.md`.

## Cloud runs

Long Meta Agent sessions run on a Hetzner VPS (CPX22: 2 vCPU, 4 GB, Ubuntu 26.04) so the laptop can be off; see `journal/0013`. The server is where runs happen; the laptop is where we edit and analyse. Don't run or commit on both.

- **Box:** user `genesis` (key-only SSH, sudo, ufw allows only SSH), repo at `~/self-genesis`, `uv` in `~/.local/bin`, session worktrees in `~/self-genesis-sessions/`. `.env` is copied over (mode 600). The IP is in the Hetzner console.
- **Run a session:**
  ```bash
  ssh genesis@<server-ip>
  cd self-genesis
  tmux new -s s15                     # Ctrl-b d to detach; it keeps running
  uv run python scripts/improve.py --session s15 -n 8 2>&1 | tee runs/improve-s15.log
  tmux attach -t s15                  # come back later
  ```
- **Code goes through git, never rsync of `.git`** (that would wipe the `meta/*` and `best/*` branches sessions create on the box). The box is a git remote `box` of the laptop repo, and its checkout accepts pushes (`receive.denyCurrentBranch updateInstead`):
  ```bash
  git push box main                              # laptop → box, after committing
  git fetch box 'refs/heads/meta/*:refs/heads/meta/*' 'refs/heads/best/*:refs/heads/best/*'   # box → laptop
  ```
- **Results** (gitignored, so rsync; from the laptop): `rsync -az genesis@<server-ip>:self-genesis/runs/ ~/projects/self-genesis/runs/`
- **Disk:** ~45 MB of `runs/` per session against ~70 GB free. Once results are pulled back, old `runs/` folders and finished session worktrees can be deleted on the box.

## Task Runner GPU (RunPod)

Since 2026-12-09 the Task Runner runs on our own vLLM server instead of Liquid via OpenRouter (provider `self`, ADR-0016). The Meta Agent stays on OpenRouter. The Hetzner box remains the orchestrator. The GPU pod only serves the model.

- **Pods are rented per batch, not kept.** A pod holds its GPU only while it runs. A stopped pod can only restart on its own host, and that host's GPU is often taken (`not enough free GPUs on the host machine`). So: create a pod at the start of a batch, delete it at the end. With no volume, every pod boots in ~13 min (image + model download), so start it before anything else.
- **Pod settings:** image `vllm/vllm-openai:v0.34.0`, the arguments in `scripts/serve_lfm.sh` (the script is the source of truth), env `VLLM_API_KEY` = `TASK_RUNNER_KEY` from `.env`, port `8000/http`, 30 GB disk, one RTX 4090. Secure cloud is $0.89/h, Community $0.34/h when it has stock (it often doesn't).
- **Keep the same card** across runs we compare: the parity probe runs on an RTX 4090, so the scale baseline should too.
- **After creating:** set `TASK_RUNNER_URL=https://<pod id>-8000.proxy.runpod.net/v1` in `.env` (and in the box's `.env` for sessions there), and wait until `/v1/models` answers before starting evals.
- **Sessions and evals use the pod by default** (`TASK_RUNNER_PROVIDER = "self"` in `frozen/runner/episode.py`), so no pod means every eval fails its preflight. `scripts/eval.py --provider liquid` still runs on Liquid.
- **Langfuse:** on the Core plan, 100k units a month are included, then $8 per 100k, and a session is ~33k units. Since 2026-12-09 the box's `.env` sets `LANGFUSE_TRACING_ENABLED=false`, so sessions there send nothing (the code still traces; the laptop still does). Nothing reads from Langfuse, and every Task Runner reply (reasoning, tool call), action and grade is in `runs/`, as are the Meta Agent's messages (`conversation.json`). Since 2026-12-12 (`06d14ab`) the messages and tools sent to the Task Runner on each call are in the episode report too (`model_calls[i].request`, compact; rebuild with `expand` in `frozen/runner/episode.py`). Box runs between s18 and then don't have them.
- **Results aren't comparable across providers.** Liquid-served and self-served runs are separate arms, and cached evals never cross providers.
