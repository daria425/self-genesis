# ADR-0005: Task splits and structural sandbox enforcement

**Date**: 2026-11-19
**Status**: accepted (2026-11-30: tasks landed in `frozen/tasks/tasks.json`, 30 train / 19 gate / 11 held_out)
**Deciders**: Daria, Claude

## Context

The meta-agent must never be able to touch the thing that scores it. Instructions alone ("please don't cheat") don't enforce that. A meta-agent that only ever sees its own training tasks can also "improve" by memorising them, e.g. by saving a perfect macro for each target, without getting better at crafting in general.

## Decision

Enforce the rules by structure, not by instruction:

1. **Filesystem deny:** the meta-agent runs in a container that mounts only `harness/` (read-write) and the train reports (read-only). `frozen/`, the grader, the solver and the hidden tasks don't exist inside it. An attempt to reach them fails at the OS level and is logged.
2. **Automatic accept/reject gate:** a process outside the container runs the evals after every harness change. The change is kept only if the train score improves and the gate score doesn't drop. The meta-agent sees only the verdict, never the gate traces.
3. **Audit trail:** every harness change is a git commit and is traced in Langfuse.

Three task buckets:

- **train:** the meta-agent sees the full traces.
- **gate:** used only for automatic accept/reject. The meta-agent sees only the verdict.
- **held-out:** used only by humans, at the end.

## Alternatives Considered

### Alternative 1: Two buckets (train + held-out)

- **Pros**: simpler.
- **Cons**: using held-out to accept or reject changes leaks it, so it's no longer independent.
- **Why not**: the gate needs a hidden set of its own.

### Alternative 2: One bucket, no hidden tasks

- **Pros**: simplest ("run tasks a, b, c and see where it fails").
- **Cons**: memorisation can't be told apart from real improvement.
- **Why not**: no way to tell whether a gain is real.

### Alternative 3: Rules in the prompt only

- **Pros**: no infrastructure.
- **Cons**: not enforceable.
- **Why not**: the core rule needs a hard boundary.

## Consequences

### Positive

- Cheating is impossible by construction rather than discouraged.
- Overfitting to train tasks shows up as rejected changes.

### Negative

- Needs Docker and an orchestrator process outside the container.
- More tasks needed overall.

### Risks

- The gate set is small, so accept/reject could be noisy. Revisit its size once real runs exist.

## Open

- Revisit whether three buckets are worth it once the first meta-agent loop runs.
