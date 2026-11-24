# ADR-0001: Recipe data from a vendored mcmeta snapshot

**Date**: 2026-11-19
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The sim, solver and grader all need one shared recipe dataset. The sources structure their data differently, and matching real Minecraft exactly isn't the priority. The quirks matter more: "any plank" substitution, recipes that need a crafting table, and smelting.

## Decision

- **Source:** a trimmed snapshot of misode/mcmeta, vendored into `frozen/data/` and normalised into our own format.
- **Scope:** every `crafting_shaped`, `crafting_shapeless` and `smelting` recipe. All alternative recipes are kept. (Originally "reachable from raw materials"; ADR-0006 drops that filter.)
- **Shape:** reduced to ingredient counts. 3×3 recipes require a `crafting_table` in the inventory.
- **Wood:** several log types. Tags like `#minecraft:planks` accept any member.
- **Furnace:** its recipe stays in the data, but smelting doesn't require one.

## Alternatives Considered

### Alternative 1: PrismarineJS recipes.json

- **Pros**: a single file.
- **Cons**: uses numeric IDs and needs a join with `items.json`. It has no tags.
- **Why not**: the plank quirk would have to be built by hand.

### Alternative 2: Hand-written ~20 recipes

- **Pros**: quick to make, and no parser needed.
- **Cons**: too small to be interesting.
- **Why not**: not enough variety for the tasks or for self-improvement.

### Alternative 3: Prune to one recipe per item

- **Pros**: easier for the solver and the agent.
- **Cons**: less realistic.
- **Why not**: handling alternative recipes is part of the challenge for the agent.

## Consequences

### Positive

- The quirks come straight from the data.
- The task pool is rich.
- The format is ours, so the source can be swapped later.

### Negative

- We need to write a parser for tags and recipe types.
- Several recipes per item means the solver has to be an ILP (see ADR-0003).

### Risks

- Some mcmeta recipes use unusual formats. If our parser can't handle a recipe, we skip it and log it.
