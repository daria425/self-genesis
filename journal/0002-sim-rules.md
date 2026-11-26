# ADR-0002: Sim rules

**Date**: 2026-11-19 (actions revised 2026-11-24)
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The sim defines what a valid move is and what a move costs. Its rules decide what "efficient" means and where agents trip up. It's fully deterministic, so outcomes depend only on what the agent does.

## Decision

- **Actions:**
  - `get_recipe(item)` returns every recipe that makes the item, with recipe ids. Tag ingredients list the items they accept. For a raw item, it says which pickaxe gathering needs (or that no tool is needed), so the world's rules can be looked up instead of only found by failing.
  - `craft(recipe_id)` runs that recipe once. The agent has to name the recipe. When an ingredient accepts several items (e.g. any planks), the sim takes them in list order.
  - `smelt(item)` smelts 1 item. Each item has exactly one smelting recipe, so no recipe id is needed.
  - `gather(resource)` gives 1 of the resource.
  - `inventory()` shows the current inventory.
- **No quantity argument:** every action does one unit of work. Making 8 sticks takes 2 crafts.
- **Steps:** every call counts as 1 step, including `get_recipe` and `inventory`. This rewards looking things up efficiently, without making exploration impossible.
- **Failure is deterministic:** an action fails only on a real cause (missing ingredients, no crafting table, wrong tool tier, no fuel). A failed action still counts as a step and is logged with a specific reason.
- **Smelting** needs fuel only, no furnace. Fuel values are integers (coal and charcoal = 8, any plank = 1). Burning a fuel item gives that many smelts of credit, which carries over between calls. Coal and charcoal are burned before planks.
- **Tools:** having one in the inventory counts as holding it. There's no durability and no equip action.
- **Step cap:** a high maximum step count per episode, set in `frozen/`. The meta-agent can't change it.
- **No resource budget:** gathering is unlimited.

## Alternatives Considered

### Alternative 1: `craft(item, n)` with a quantity

- **Pros**: fewer calls, and batching can be rewarded.
- **Cons**: adds questions (is n batches or items? 1 step or n?).
- **Why not**: one unit of work per call is simpler (ADR-0006).

### Alternative 1b: `craft(item)`, with the sim picking the recipe

- **Pros**: the agent only thinks in items.
- **Cons**: hides the choice between alternative recipes.
- **Why not**: we'd rather test whether the agent picks the right recipe. If mid-tier models struggle with recipe ids, we revert to this.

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
