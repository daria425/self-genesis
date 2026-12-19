# ADR-0018: A training task pool and two changed worlds

**Date**: 2026-12-09
**Status**: accepted (2026-12-09)
**Deciders**: Daria, Claude

## Context

The next step is to move harness gains into lfm's weights with LoRA, as in Meta FAIR's "Self-Improving Memory" (optimise the harness, then SFT on its trajectories with a generic prompt). Two things are missing first.

1. **Training tasks.** All 60 tasks in `frozen/tasks/tasks.json` are for evaluation (train / held-back / test). Training on them would be training on the eval.
2. **A test that memorisation can't pass.** We have a perfect expert: the ILP solver. SFT on solver trajectories would likely beat any harness in this world, because held-back tasks share the recipe graph and lfm can simply learn it. That makes oracle SFT a ceiling arm, not the method (the solver is our measuring stick, and training on it puts the grader in the data). A world the model has never seen separates learned recipes from learned habits (look up first, count yields, get fuel before smelting).

## Decision

### 1. Training pool

- Draw **~300–500 training tasks** from `frozen/tasks/survey.csv` with the same filters as `scripts/pick_tasks.py` (5–60 optimal steps, the same bands, some non-empty starts), **excluding every family that has an eval task** (near-duplicates such as red_bed / blue_bed count as one family). The real size is whatever the world allows after the exclusion.
- Fixed seed, written once to `frozen/tasks/pool.json`, with a check that no pool task shares a family with an eval task.
- The pool is for generating training data only. It is never shown to the Meta Agent and never scored as an eval.

### 2. Changed worlds (two levels)

A seeded transform of the recipe book and the sim's rules. The solver runs on any world, so each changed world gets its own optimal plans, and each plan is replayed in the sim, as now.

- **Level 1, renamed:** every item, tag and recipe id is renamed by a seeded word-level map (each word maps to a made-up word everywhere, so `oak_log` / `oak_planks` stay visibly related: `flen_tisk` / `flen_morv`). That includes pickaxes and fuels. The structure is identical, so the same 60 tasks map one to one, with the same optimal step counts. Memorised names are useless; general habits still work, and everything is still discoverable through `get_recipe` and the raw-item notes.
- **Level 2, changed rules:** original names, different rules. Within bounds and seeded: ingredient counts and output yields change (e.g. one log makes 3 planks, not 4), tool tiers shift (which pickaxe a resource needs), and fuel values change. Memorised recipes are now wrong, not just unknown. Tasks are the same 60 targets, re-solved; a target that becomes unsolvable or leaves the 5–60 step band is dropped and reported.

How it plugs in:
- World variants live in `frozen/` (out of the Meta Agent's reach), selected by name (`base`, `renamed`, `changed`). Sim rules that are module constants today (tool rules, fuel, gatherable items) become part of the world, so a transform can change them.
- `scripts/eval.py --world <name>`. `world_hash` covers the variant, so cached evals never cross worlds.
- Meta Agent sessions stay on the base world. Changed worlds are eval-only, like the test split.

### First use (before any training)

Evaluate the bare harness and the best harness so far (s19 submit 4) on both changed worlds, with repeats. That alone says whether harness gains transfer.

## Alternatives Considered

### Held-out item families only (same rules, unseen items)

- **Pros**: no transform needed; the pool exclusion already gives it.
- **Cons**: unseen items still follow seen patterns (stairs, slabs, planks), so a model that memorised the world's patterns passes.
- **Why not**: too weak a test of memorisation. It comes for free anyway: held-back tasks are already from unseen families.

### Renamed only, or changed rules only

- **Pros**: half the work.
- **Cons**: renamed tests "unknown names"; changed rules tests "known names, wrong facts". These are different failure modes, and the gap between them is itself informative.
- **Why not**: Daria chose both levels.

### Training on the eval tasks' families with a fresh draw

- **Pros**: more data.
- **Cons**: near-duplicates leak (blue_bed trained, red_bed evaluated).
- **Why not**: leakage would inflate every trained arm.

## Consequences

### Positive

- Training data that doesn't touch the eval.
- A clean test of transfer, useful for harness-only results as well as for trained models.
- The world becomes data, not constants, which also helps future variants.

### Negative

- Moving sim rules into a world object touches the sim, solver and their tests; slow tests must be rerun (`uv run pytest -m slow`).
- Level 2 can make some tasks much harder or unsolvable; the task list differs from the base world.

### Risks

- Made-up names may tokenise badly for a 1.7B model, which adds difficulty beyond "unknown names". Check reasoning lengths on renamed vs base for the bare harness.
- Level 2 bounds too wide make the world absurd; too narrow and memorised recipes are still mostly right. Start mild and report how many plans actually changed.
- Pool size after family exclusion may be smaller than 300.

## Later steps (separate ADRs)

3. Data: oracle trajectories (solver plan plus its lookups, replayed in the sim) and self-distilled trajectories (the best harness on the pool, ~4 samples per task, successes kept by final inventory, prompt swapped for the bare one).
4. LoRA SFT on lfm-1.7B (new dependencies: `peft`, `trl`), served with vLLM `--enable-lora`.
5. Arms: bare, best harness, oracle LoRA, self-distilled LoRA, LoRA + best harness; on held-back plus both changed worlds, with repeats.

## Revision 2026-12-19: changed worlds built

Built as `frozen/data/worlds.py` (`world(name)`, seed 18, so each world is the same on every build), selected with `scripts/eval.py --world renamed|changed`. The rules became data first (`Rules` on the recipe book, `book.rules`; `BASE` unchanged), so the sim and solver play any world without further changes. The step cap stays global.

- **renamed** as decided: a seeded word-level map over every id, pickaxes, fuel tags and the crafting table included. All 60 tasks keep their optimal length.
- **changed**, kept mild: 30% of craft recipes change exactly one number (yield or one ingredient count, ±1, never below 1); smelting is untouched; 30% of gather rules move one pickaxe tier (at most iron); every fuel value moves by a quarter (coal 8 → 6, planks 1 → 2). 289 of 1,275 recipes differ; 44 of the 60 tasks get a different optimal plan.
- **Two guards**, both found by solving the 60 tasks in the first draft:
  - Recipes on a cycle (9 nuggets ↔ 1 ingot) never change: a changed number there can give out more than it takes, and the solver plans items from nothing.
  - No ore moves to a tier whose pickaxe is made from it (deepslate iron ore needing an iron pickaxe). The solver won't count a pickaxe as the tool for its own ingredients, so every iron-tier item became unsolvable (8 tasks).
- **Tasks** (`in_world` in `frozen/tasks/tasks.py`): same ids, items translated, re-solved; a task broken in the world or outside the picker's band (5–60 from an empty start, from 3 with a starting inventory) is dropped and listed in the report's `dropped`. Today both worlds keep all 60.
- The report records `world`; a variant's `world_hash` is the content hash plus `:<name>`, so its evals never stand in for the base world's. Base hashes keep their old form.
