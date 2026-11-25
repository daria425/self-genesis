# ADR-0003: ILP solver with pulp

**Date**: 2026-11-19 (solver backend revised 2026-11-24)
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The grader needs the optimal plan for each task to score efficiency and waste. Items can have several recipes (ADR-0001), so working out the cheapest plan means choosing between recipes. Simple recursive expansion can't make that choice optimally.

## Decision

- **Method:** an integer linear program built with `pulp` 4, solved by HiGHS through `highspy`. Both are installed as normal wheels. pulp 4 no longer bundles CBC, so the solver is a separate dependency.
- **Variables:** how many times each recipe, smelt and gather is executed.
- **Constraints:** the inventory balance must reach the target from the starting inventory. Tool and crafting-table requirements must hold. Fuel must cover every smelt.
- **Objective:** lexicographic. First minimise raw cost (total raw items gathered), then minimise action steps.
- **Info actions** (`get_recipe`, `inventory`) aren't part of the optimum, so every lookup the agent does costs it efficiency.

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
