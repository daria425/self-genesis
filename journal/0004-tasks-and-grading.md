# ADR-0004: Tasks and grading

**Date**: 2026-11-19
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The meta-agent improves the harness based on evaluation results. A bare score tells it whether something went wrong but not why, so it needs to see what the task agent actually did. The grader is code-based and reads the final inventory, never the agent's text.

## Decision

- **Task:** a target item plus a starting inventory. There's no resource budget, only the frozen step cap from ADR-0002.
- **Splits:** see ADR-0005 (proposed).
- **Metrics:**
  - Success: pass/fail, true if the target is in the final inventory.
  - Steps compared with the solver's optimum (world actions only since 2026-12-01, see below).
  - Waste: raw items gathered beyond the optimum.
  - The number of invalid actions.
- ~~**Text report:** the full action trace (each action, its result and its specific failure reason) plus a short written summary. The meta-agent reads this alongside the numbers.~~
- **Revised 2026-12-01: lookups scored apart from plan quality.** The solver's optimum has only world actions, but an agent that knows no recipes has to call `get_recipe`, so the old `efficiency` (optimal steps / all steps) couldn't reach 1.0 and its ceiling depended on the task (glowstone: 5/6 at best). In the first train run about half the steps over the optimum were `get_recipe` (169) or `inventory` (130) calls. Now:
  - `action_efficiency` = optimal steps / `action_steps` (`gather`/`craft`/`smelt`, failed ones included). Replaces `efficiency`.
  - `recipe_lookups` against `reference_lookups` = `len(plan.lookups)`, one per distinct item the plan crafts or smelts (items, not recipe ids, because `get_recipe(item)` returns every recipe for the item). `lookup_ratio` = their quotient, successes only. A reference, not a minimum: a recipe memory can take it below 1.0, which is a lever the Meta Agent can find.
  - `repeat_lookups` (same item looked up again) and `inventory_checks` (reference 0: the start is in the first message).
  - Lookups still cost a step and count towards the step cap (ADR-0002 unchanged), and failed lookups are still invalid actions.
  - Summary: `mean_action_efficiency`, `mean_lookup_ratio` (successes), `mean_repeat_lookups`, `mean_inventory_checks` (scored runs). `plans.md` marks each reference lookup where it is first needed.
  - Alternative rejected: make lookups free. Simpler, but it hides lookup cost, and cutting lookups with memory is exactly the kind of improvement we want to see.
- **Revised 2026-12-01: the Meta Agent reads a compact text digest** (`frozen/runner/digest.py`), not the run JSON. The model has a 1M context, so size isn't the limit, but the JSON's `data` repeats each `message` and the nesting roughly doubles the tokens (~204k vs ~106k for 30 train tasks), and it buries what matters. The digest shows every task in full: grade, the solver's optimal plan (with where the lookups go), and the run with the model's reasoning placed before each action. The reasoning comes from the runner's client wrapper (`model_calls` in the report), not from the harness. Showing train optimal plans risks the Meta Agent hardcoding recipes; the gate catches that, because gate items are different. Trim (e.g. full detail only for the worst tasks) only if the Meta Agent gets lost.
- ~~**Revised 2026-11-26:** no text report. The grader exports the metrics and the full action log (each action, its result and its specific failure reason) as JSON via `to_dict`, and the Meta Agent reads that. Text rendering gets added only if the Meta Agent struggles with the JSON.~~ (superseded by the digest above)

## Alternatives Considered

### Alternative 1: Partial credit for intermediate items

- **Pros**: a smoother signal.
- **Cons**: more grader logic.
- **Why not**: the trace already shows how far the agent got.

### Alternative 2: Numbers only

- **Pros**: compact.
- **Cons**: the meta-agent can't diagnose anything from those alone.
- **Why not**: the meta-agent needs to see what the agent did.

## Consequences

### Positive

- The meta-agent gets actionable evidence.
- Results are reproducible because the sim is deterministic.

### Negative

- The full log is long, which costs context for the Meta Agent.

### Risks

- A small train set may let the meta-agent overfit to it. ADR-0005 covers how that's detected.
