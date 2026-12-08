# ADR-0014: get_recipe lines start with the call that uses them

**Date**: 2026-12-08
**Status**: accepted
**Deciders**: Daria, Claude

## Context

`get_recipe` listed each recipe as `<recipe id>: ingredients -> output [craft|smelt]`. Nothing marked the first word as a recipe id, and it was formatted like the `<item>:` header above it. Most ids equal the item name (`mushroom_stew`), so lfm never learned they are a separate thing. Where they differ, lfm took the id for an item: in s15 it called `get_recipe("dye_light_gray_wool")` 80+ times on light_gray_wool_stairs, and s15's best submit was a prompt warning about exactly this. Smelt routes were listed by id too, although `smelt()` takes the input item. This was a bug in our output, not one of the intended quirks (AGENTS.md).

## Decision

Each line now starts with how to use it, and the header counts the ways:

```
iron_ingot can be made 5 ways:
  - craft recipe id iron_ingot_from_nuggets: 9 x iron_nugget -> 1 iron_ingot (needs table)
  - smelt iron_ore: 1 x iron_ore -> 1 iron_ingot (needs fuel)
```

Smelt recipes with several possible inputs (glass, charcoal, nuggets from tools) read `smelt one input: ...`. Smelt recipe ids no longer appear in the message. Ingredient text and the structured `data` are unchanged (`frozen/sim/sim.py`, `describe_recipe`, `describe_routes`).

## Alternatives Considered

### Alternative 1: `craft("id")` call syntax at the start of each line

- **Pros**: the exact call to copy.
- **Cons**: hides the words "recipe id", which the tool description and prompt use for `craft(recipe_id)`.
- **Why not**: harder for a reader (human or lfm) to see which word is the id.

### Alternative 2: explain item names vs recipe ids in `harness/prompt.md`

- **Pros**: no world change.
- **Cons**: a hint in the bare harness; it's a lever the Meta Agent found itself (s15 submit 4).
- **Why not**: the bug is in the sim's output, so the fix belongs there; the harness stays bare.

## Consequences

### Positive

- An id can't be read as an item name, and smelt routes say what `smelt()` takes.

### Negative

- Results before and after this change aren't comparable: s1–s17, run A and run B ran on the old message. A new bare-harness baseline and a new multi-session baseline (lfm + qwen) are needed.

### Risks

- Lines are a little longer; more reading per `get_recipe` for a small model.
