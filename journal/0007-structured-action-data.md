# ADR-0007: Structured action data alongside readable messages

**Date**: 2026-11-26
**Status**: accepted (2026-11-27)
**Deciders**: Daria, Claude

## Context

Every sim action returns a readable `message` and a structured `data` payload. Only some actions fill `data` completely: `get_recipe` on a raw item returns `[]`, so its tool requirement exists only in the string (`frozen/sim/sim.py`, `_get_recipe`). AGENTS.md makes context formatting a harness lever, so the harness must be able to build any presentation (plain text, JSON, a table) from `data` alone.

## Decision

- `data` is the complete, authoritative payload for every action. `message` is a default rendering of it and never carries extra facts.
- Raw items return e.g. `{"raw": true, "min_pickaxe": "iron_pickaxe"}` (or `null` when no tool is needed). Fields are explicit; no shorthand like `>=`.
- The v0 harness keeps sending `message`. Switching to structured observations is left as a lever for the Meta Agent.
- `data` is always a plain-JSON dict, never `None`:
  - Successes that change the inventory carry `{"used", "made"}` (gather, craft, smelt; smelt's `used` includes burned fuel, plus `burned` and `fuel_credit`).
  - `inventory`: `{"inv", "fuel_credit"}`.
  - `get_recipe`: `{"item", "raw": false, "recipes": [{id, kind, output, count, needs_table, ingredients: [{qty, any_of, tag}]}]}`, or `{"item", "raw": true, "min_pickaxe"}`.
  - Every failure carries `{"reasons": [...]}`, a list because craft and smelt can fail for two reasons at once, plus details: `needs_tool` (`min_pickaxe`), `needs_table`, `missing` (`missing: [{qty, any_of, tag}]`), `no_fuel`, `not_raw`, `unknown_item`, `unknown_recipe`, `is_smelt` (`source`), `not_smeltable`, `unknown_action`, `bad_args`, `step_cap` (`step_cap`).
- Reason codes let the eval runner count failure kinds across runs without parsing messages.

## Alternatives Considered

### Alternative 1: The sim returns JSON strings only

- **Pros**: one format.
- **Cons**: fixes the presentation in `frozen/`, so formatting stops being a lever.
- **Why not**: the presentation belongs to the harness.

### Alternative 2: Keep string-only messages

- **Pros**: nothing to change.
- **Cons**: the harness would have to parse prose to restructure it.
- **Why not**: brittle, and it hides facts from structured formats.

## Consequences

### Positive

- The harness can swap formats without losing information.
- The grader's trace can reuse `data`.

### Negative

- Two representations to keep consistent.

### Risks

- `message` and `data` drift apart. Mitigation: tests that every fact in the message appears in `data`.
