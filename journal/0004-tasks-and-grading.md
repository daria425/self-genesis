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
  - Steps compared with the solver's optimum.
  - Waste: raw items gathered beyond the optimum.
  - The number of invalid actions.
- ~~**Text report:** the full action trace (each action, its result and its specific failure reason) plus a short written summary. The meta-agent reads this alongside the numbers.~~
- **Revised 2026-11-26:** no text report. The grader exports the metrics and the full action log (each action, its result and its specific failure reason) as JSON via `to_dict`, and the Meta Agent reads that. Text rendering gets added only if the Meta Agent struggles with the JSON.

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
