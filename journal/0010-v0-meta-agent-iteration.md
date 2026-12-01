# ADR-0010: v0 Meta Agent and one improvement iteration

**Date**: 2026-12-01
**Status**: proposed
**Deciders**: Daria, Claude

## Context

Phase 9 needs the Meta Agent to read train results, edit `harness/`, and have its change kept only if it really helps. Three runs of the unchanged harness on train showed the noise: action efficiency 0.718–0.756 and invalid actions 5.7–7.0 per task. Success is 0.97–1.0, so it barely separates harnesses. Locally (no Docker yet), the harness runs in the same process as `frozen/`, so nothing stops its code from importing the recipe book.

## Decision

One iteration, automated end to end (`frozen/runner/improve.py`, `scripts/improve.py`). The loop over iterations is deferred: running it again with the same session continues.

1. **Baselines:** train and gate evals of the current harness, reused from `runs/` when one exists for the same `harness_hash` (content hash of `harness/`) and model.
2. **Meta Agent** (`meta_agent/`: prompt, config, tool loop; ours, not editable by it): the same model as the Task Runner. Its first message is the history plus the digest of the baseline train run. Tools: `list_files`, `read_file`, `write_file`, `delete_file`, all confined to `harness/` (symlinks resolved before the check), and `submit(note)`. 50 model calls at most.
3. **Check** (`frozen/runner/check.py`): changes only under `harness/`; an AST tripwire rejects `frozen` imports, process/network/dynamic imports, and file writes or deletes (`__main__` blocks and docstrings skipped); a smoke run of one train task in a subprocess.
4. **Train eval** of the candidate (in a subprocess, so the edited code is imported fresh). **Rule** (`frozen/runner/gate.py`, margins = the noise above): success must not drop; action efficiency must improve by more than 0.04 or invalid actions drop by more than 1.3; neither may get worse by more than its margin; no more runner crashes than the baseline.
5. **Gate eval** only if train passed: nothing worse by more than its margin.
6. **Keep or revert:** accepted changes are committed to `meta/<session>`, never `main`; anything else restores `harness/` (new files removed). A session's branch is created from `main` (or `--base`) on its first iteration; later iterations of the same session build on it, one at a time, so its history is linear. The runner switches back to the starting branch when the iteration ends. Merging a session's commits into `main` is a manual step after review.
7. **History** (`runs/meta/<session>/history.jsonl`, plus each attempt's diff and first message): note, changed files, train metrics before and after, outcome, reasons. The Meta Agent sees reasons for check and train failures. For a gate failure it only learns that the change did worse on held-back tasks: never the numbers or the tasks.

Other changes that come with this: the runner pins the Task Runner's model (ADR-0008, revised), and eval runs record `harness_hash`, a Langfuse session and tags. Each iteration is one Langfuse session (`meta-<session>-it<N>`) holding the Meta Agent trace, the smoke run and the evals.

## Alternatives Considered

### Alternative 1: A thin slice first (Meta Agent only, judged by hand)

- **Pros**: something to look at sooner.
- **Cons**: says nothing about whether a change helps, and the infra is needed anyway.
- **Why not**: Daria preferred the proper infra before the first real attempt.

### Alternative 2: Repeat runs per task instead of margins

- **Pros**: less noise per decision.
- **Cons**: N times the cost and time of every eval.
- **Why not yet**: margins first; `repeats` can be added if decisions look flaky.

### Alternative 3: Re-run the baseline every iteration

- **Pros**: baseline and candidate measured at the same time (same provider conditions).
- **Cons**: doubles the eval time of every iteration.
- **Why not**: the cache is keyed on harness content and model; after an accept, the candidate's own runs become the next baseline.

## Consequences

### Positive

- An attempt is judged on train and gate by code the Meta Agent can't reach, and only real gains beyond the noise are kept.
- Everything an attempt did is on disk and in Langfuse, so a bad decision can be traced.

### Negative

- Margins from three runs are rough; a real gain smaller than the noise is rejected.
- An iteration takes roughly 15–25 minutes (two evals plus the Meta Agent), more when baselines aren't cached.

### Risks

- The static check is a tripwire, not a sandbox: harness code could still read outside `harness/` (e.g. the recipe data) through means the scan doesn't catch. Docker closes that later (ADR-0005).
- A gate failure tells the Meta Agent something about the gate. With one bit per attempt and no numbers, the leak is small, but many attempts add up; held_out stays untouched for the final result.
