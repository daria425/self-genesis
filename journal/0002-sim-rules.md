# ADR-0002: Sim rules

**Date**: 2026-11-19
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The sim defines what a valid move is and what a move costs. Its rules decide what "efficient" means and where agents trip up. It's fully deterministic, so outcomes depend only on what the agent does.

## Decision

- **Actions:**
  - `get_recipe(item)` returns every recipe for the item.
  - `craft(item, n)`, `smelt(item, n)` and `gather(resource)` change the inventory.
  - `inventory()` shows the current inventory.
- **Steps:** every call counts as 1 step, including `get_recipe`, `inventory` and `craft(item, n)` for any n. This rewards batching and looking things up efficiently, without making exploration impossible.
- **Failure is deterministic:** an action fails only on a real cause (missing ingredients, no crafting table, wrong tool tier, no fuel). A failed action still counts as a step and is logged with a specific reason.
- **Smelting** needs fuel only, no furnace. Fuel values are integers (e.g. coal = 8, plank = 1).
- **Tools:** having one in the inventory counts as holding it. There's no durability and no equip action.
- **Step cap:** a high maximum step count per episode, set in `frozen/`. The meta-agent can't change it.
- **No resource budget:** gathering is unlimited.

## Alternatives Considered

### Alternative 1: `craft(item, n)` counts as n steps

- **Pros**: straightforward accounting.
- **Cons**: the score would just count items.
- **Why not**: batching wouldn't be rewarded.

### Alternative 2: Free info actions

- **Pros**: the agent can explore freely.
- **Cons**: exploring costs nothing.
- **Why not**: there'd be no pressure to look things up efficiently or build better tools.

### Alternative 3: Random craft failures

- **Pros**: tests robustness.
- **Cons**: the optimal plan becomes an expected value.
- **Why not**: scores get noisy.

### Alternative 4: Furnace, equip action, durability

- **Pros**: more realistic.
- **Cons**: more rules to get wrong.
- **Why not**: deferred to avoid complexity we don't need yet.

## Consequences

### Positive

- Simple and reproducible.
- Every failure has a clear, readable reason for the grader's trace.

### Negative

- Less realistic than real Minecraft (no furnace use, no durability, unlimited gathering).

### Risks

- If the step cap is too low it decides outcomes instead of the agent's skill. Start it well above the solver's optimum and tune it later.
