# ADR-0003: ILP solver with pulp

**Date**: 2026-11-19 (solver backend revised 2026-11-24; third objective and known gaps 2026-11-29)
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The grader needs the optimal plan for each task to score efficiency and waste. Items can have several recipes (ADR-0001), so working out the cheapest plan means choosing between recipes. Simple recursive expansion can't make that choice optimally.

## Decision

- **Method:** an integer linear program built with `pulp` 4, solved by HiGHS through `highspy`. Both are installed as normal wheels. pulp 4 no longer bundles CBC, so the solver is a separate dependency.
- **Variables:** how many times each recipe, smelt and gather is executed.
- **Constraints:** the inventory balance must reach the target from the starting inventory. Tool and crafting-table requirements must hold. Fuel must cover every smelt.
- **Objective:** lexicographic. First minimise raw cost (total raw items gathered), then minimise action steps, then (added 2026-11-29) minimise the number of distinct items made or gathered. The third step never changes raw cost or steps; it makes plans stick to one wood type where they can.
- **Known gap (2026-11-29):** the ILP chooses freely which item fills an "any of" slot and which fuel burns, but the sim decides by fixed priority (`any_of` order; coal before planks). A plan that is optimal on counts can then fail to replay, which raises `SolverError`. The task survey found about 65 of 1058 items like this. The kinds: mixed plank types, fuel priority, fuel bootstrap (a log smelted into charcoal before any fuel exists), and self-copying recipes (armor trim templates). Such items are simply not used as tasks. Exact fixes (a backtracking `order()` plus no-good cuts, or modelling the sim's priority in the ILP) were judged not worth the debugging for now.
- **Info actions** (`get_recipe`, `inventory`) aren't part of the optimum. ~~so every lookup the agent does costs it efficiency.~~ **Revised 2026-12-01:** lookups are scored separately (ADR-0004); the plan carries `lookups`, the items a cold-start agent has to look up.

## Alternatives Considered

### Alternative 1: Recursive expansion / BFS

- **Pros**: no dependency and easy to read.
- **Cons**: can't choose between alternative recipes optimally.
- **Why not**: the recipe data keeps every alternative recipe.

### Alternative 2: OR-Tools

- **Pros**: more powerful.
- **Cons**: heavier than we need.
- **Why not**: pulp is enough for this size of problem.

### Alternative 3: Pin `pulp<4` to keep the bundled CBC

- **Pros**: no separate solver dependency.
- **Cons**: stuck on an old major version.
- **Why not**: HiGHS is actively maintained, and an extra wheel costs little.

## Consequences

### Positive

- Exact optima with alternative recipes and tags.
- Easy to add constraints later.

### Negative

- One new dependency.
- Harder to read than a recursive planner.

### Risks

- The ILP counts how often each action runs but not the order. Tools and the crafting table are needed once but used many times, which is easy to model wrongly. Each optimal plan is checked by replaying it in the sim, so a solver bug fails that check loudly.
