# ADR-0006: Keep the world simple

**Date**: 2026-11-20
**Status**: accepted
**Deciders**: Daria, Claude

## Context

The project is about AI infrastructure (the harness and the meta-agent), not about simulating Minecraft faithfully. Every extra world rule costs build time and adds noise to the eval without telling us anything new about the agent. The recipe data has 224 raw items (used as ingredients, never produced by a recipe). Curating gather rules, costs or availability for each of them would be a lot of work for little benefit.

## Decision

- **Every raw item can be gathered bare-handed**, with only these tool rules:
  - wooden pickaxe: cobblestone
  - stone pickaxe: iron
  - iron pickaxe: diamond
- **Revised 2026-11-29, storage loops:** seven items are only made by unpacking a storage block that is itself made from the item, so nothing could start the loop: wheat (hay_block), raw_iron, raw_gold, raw_copper (their blocks), slime_ball, honey_bottle, resin_clump. In Minecraft these come from mining, farming or mobs. They are now gatherable (`GATHERABLE_LOOP_ITEMS` in `frozen/data/recipes.py`); the storage block side stays craft-only, and the unpack recipes are kept. Raw ores need their ore's pickaxe (raw_iron and raw_copper: stone; raw_gold: iron), otherwise they would bypass the tool-tier quirk. `get_recipe` on such an item says it is raw, which pickaxe it needs, and still lists its recipes. Before this, 34 items (bread, cake, sticky_piston, ...) were unsolvable.
- **Revised 2026-11-30, blackstone:** a stone pickaxe takes any `stone_tool_materials` (cobblestone, cobbled_deepslate, blackstone). The first two needed a wooden pickaxe but blackstone was bare-handed, so optimal plans skipped the wooden tier. Blackstone now needs a wooden pickaxe too (one line in `TOOL_RULES`; recipe data unchanged). A test checks every stone tool material needs a pickaxe.
- **No reachability filter.** Every raw item is gatherable, so every kept recipe is reachable. This replaces the "reachable from raw materials" scope in ADR-0001.
- **Default rule for new sim decisions:** pick the simplest rule that keeps the quirks from AGENTS.md (plank yield, any plank, fuel, tool tiers). Add realism only if the eval needs it.

## Alternatives Considered

### Alternative 1: A curated gather table (tool tiers for all ores, a not-gatherable list, per-item costs)

- **Pros**: closer to real Minecraft.
- **Cons**: hand-curating 224 items, plus more rules to test.
- **Why not**: realism isn't the goal.

### Alternative 2: Keep the reachability filter anyway

- **Pros**: protects us if gather rules get stricter later.
- **Cons**: it filters nothing today.
- **Why not**: we can add it back if a not-gatherable list ever appears.

## Consequences

### Positive

- Phase 1 is done without a filter, and the sim stays small.
- The tool-tier quirk is still there, which is the part that matters for the eval.

### Negative

- Some odd things become gatherable (e.g. chainmail armour, mob heads).

### Risks

- Tasks could target items that are trivial because their parts are gathered directly. Task selection (phase 5) should pick targets that have real crafting depth.
