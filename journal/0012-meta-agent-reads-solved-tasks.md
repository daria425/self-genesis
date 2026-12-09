# ADR-0012: Meta Agent reads solved tasks for wasted actions

**Date**: 2026-12-07
**Status**: accepted (2026-12-09)
**Deciders**: Daria, Claude

## Context

In s14 success reached 0.93 but action efficiency stayed ~0.6–0.7. All 8 of the Meta Agent's `read_task` calls were on failing tasks (granite_stairs ×5, re-reading the same digest), and it never mentioned efficiency. Its prompt points it there: "Use it on tasks that got worse, or that still fail." On submit 3's solved tasks, ~45% of excess world actions were failed actions and ~40% over-gathering — all in runs it never opens.

## Decision

Change the `read_task` guidance in `meta_agent/prompt.md`: once most tasks pass, also read solved tasks with low `action_efficiency` and look for failed actions and over-gathering. Only the guidance changes; tools, results and the best rule stay as they are.

**Revised 2026-12-09:** each task's result line also shows `waste` (raw items gathered beyond the optimum) next to invalid actions, so both kinds of excess show without a `read_task`. Runs as one arm with `run_tests` (ADR-0017), after the scale baseline was stopped early (s18–s22).

## Alternatives Considered

### Show waste in the submit result

- **Pros**: no need for the Meta Agent to go looking (failed vs over-gathered per task).
- **Cons**: a bigger change to what it sees.
- **Why not**: not yet; try the cheaper lever first.

### Efficiency in the best rule

- **Pros**: rewards efficiency directly.
- **Cons**: invisible to the Meta Agent (the verdict is hidden).
- **Why not**: changes selection, not behaviour.

### No change

- **Pros**: no change to the experiment.
- **Cons**: it didn't find this in s14, and our own prompt steers it away.
- **Why not**: the evidence says it won't look on its own.

## Consequences

### Positive

- A cheap test of whether attention is the efficiency bottleneck.

### Negative

- More `read_task` calls, so a bigger context.
- Could distract it while success still has headroom.

### Risks

- It changes the experiment. Run it only after the noise sessions, so there is a known spread to compare against.
