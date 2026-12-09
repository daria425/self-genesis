# ADR-0017: Meta Agent runs its own tests

**Date**: 2026-12-09
**Status**: accepted
**Deciders**: Daria, Claude

## Context

In s18 submit 2 the Meta Agent added a history-trimming helper to `harness/agent.py` with a one-line bug: `trimmed.extend(pairs[-4:])` put `(assistant, tool)` tuples into `messages` instead of the messages themselves. Trimming starts once the history passes 10 messages, so every task ran 4 actions and then got HTTP 400 from vLLM on every call. The helper is a pure function, and a test with a long enough history would have caught the bug before a submit spent a full eval on it.

The Meta Agent can already write any file in `harness/` (`write_file`, `edit_file`), so it can write a `test_*.py`. But it can't run one: `validate` only parses data files, runs the static check and imports the harness. It executes no harness logic.

Separately, the 400s were counted as infra, which paused the session. That is fixed on its own: HTTP 400, 413 and 422 are now error kind `request`, graded `crashed`, and the server's message goes to the Meta Agent. This ADR covers only what would let it catch such bugs before submitting.

## Decision

Add a `run_tests` tool: run pytest on `harness/` only, in a subprocess, with a time limit, and return the pass/fail summary and failure output (trimmed). Add one line to `meta_agent/prompt.md` saying the tool exists and that pure helpers can be tested with it. Whether to write tests, what to test and how well are left to the Meta Agent.

- The test files are harness files, so the static check covers them (no `frozen` imports, no writes, no processes). The Task Runner never loads them.
- Pytest runs with the repo's pytest config off (`-c /dev/null` or similar), collects only `harness/`, and doesn't use the cache (`-p no:cacheprovider`), so the tests can't touch `tests/` or `frozen/`.
- `submit` doesn't run the tests. A failing test doesn't block a submit: the tool is an aid, not a gate.

It runs as its own arm after the scale baseline (ADR-0015), against that baseline's spread.

## Alternatives Considered

### `validate` plays a few turns against a fake model and sim and checks every request

- **Pros**: catches s18's bug for sure, with no effort from the Meta Agent.
- **Cons**: it only covers the message-building path. A bug in a helper elsewhere (a planner, a recipe parser) passes. It's also us adding the guard instead of the Meta Agent finding it.
- **Why not**: too narrow, and it moves work from the improver to us.

### Errors only (the `request` → `crashed` fix alone)

- **Pros**: already done. The Meta Agent sees the error at the next submit and can fix it.
- **Cons**: each such bug still costs a full submit (~$0.80 and ~25 min) before it's seen.
- **Why not**: kept, but it finds bugs after the fact. Tests could find them before.

### Run its tests at `submit` and block on failure

- **Pros**: no broken helper reaches an eval.
- **Cons**: a wrong test would block a good harness; it rewards writing no tests.
- **Why not**: let it choose. If it never runs them, that's a finding too.

## Consequences

### Positive

- A new lever in the spirit of `dry_run`: the Meta Agent checks its own code before spending an eval.
- Shows whether qwen writes tests unprompted, and whether they're any good (would its test for `_trim_messages` have used more than 10 messages?).

### Negative

- More turns and tokens per session if it tests a lot.
- `harness/` grows test files, which show up in `list_files` and diffs.

### Risks

- It runs Meta Agent code on the box outside a sandbox. Evals already do this with harness code, and the static check applies, so the exposure is the same as today. Docker isolation is still parked.
- Pytest has to be installed where sessions run (it's a dev dependency; check the box syncs it).
- It changes the experiment: compare only against the scale baseline, not s1–s17.
