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
