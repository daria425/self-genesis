# ADR-0010: v0 Meta Agent and one improvement iteration

**Date**: 2026-12-01
**Status**: proposed (revised 2026-12-03)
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

## Revision 2026-12-03: one conversation per session, nothing reverted, success first

**Why.** With lfm-3-1.7b (s5–s7) every iteration was a fresh chat: after a rejection the Meta Agent got the same baseline digest plus one history line, never its candidate's run or its own diff, so it submitted the same idea again and again. Daria: it should submit a change, get the result, and build on top of it with the context it has built up, like a coding agent that keeps going when tests fail. And the s6 gate rejected success 0.27 → 0.60 because efficiency (averaged over successful tasks only) dropped as harder tasks got solved, which contradicted the prompt's "success first".

**What changed** (replaces points 2, 4–7 above where they conflict):

- **Session = one conversation** (`improve_session`, `scripts/improve.py -n <submits>`). Baselines (train and gate) once; the first message is the baseline digest plus the role reminder (no history: a session name can't be reused, and a conversation can't be resumed).
- **`submit(note)` doesn't end the conversation.** Each submit is checked (static + load; failures come back as the result, not scored), then played on train and gate at once, then compared with the session's **best so far**. The result returns as `submit`'s tool result: verdict, train metrics for baseline / best / previous scored submit / this, and one line per task against the previous scored harness. Held-back numbers stay hidden.
- **Nothing is reverted.** The next change builds on the files as they are. Every submitted change is committed on `meta/<session>` with its outcome (`new_best`, `not_best`, `rejected_check`, `no_change`); `best/<session>` points at the best commit. Leftover edits at the end are committed too.
- **Best rule** (`gate.decide_best`, no margins): train success higher, or equal with higher action efficiency; and held-back success not lower. Noise can crown a lucky run now and then; accepted, since the verdict only steers the Meta Agent and points us at a commit.
- **`read_task(task)`**: a new Meta Agent tool showing one task in full (as in the digest) from the latest scored harness, so it can see why a task changed without a new full digest per submit.
- **File tools strip a leading `harness/`** instead of refusing it (lfm wrote `harness/agent.py` every time in s7).
- **Turn budget**: `max_turns` counts model calls since the last submit. The session stops early when the best is perfect on train, and doesn't start when the baseline already is.
- Langfuse: one session `meta-<session>`; evals tagged `baseline` / `candidate`, `submit<k>`.

**Deferred:** memory or compaction when the conversation outgrows the context (~114k first message + a few k per result), resume after a crash, collapsing repeated actions in the digest, K candidates.

## Revision 2026-12-05: no verdict for the Meta Agent; `edit_file`

- **The best is ours, not the Meta Agent's feedback.** A result no longer says `NEW BEST` / `not the new best` or shows a best column; it shows train metrics for baseline / previous scored submit / this, and the per-task lines. The prompt says what a better harness does (success first, then efficiency) and that other unseen tasks exist, not how the best is picked. Why (Daria): knowing the rule invites optimising for our selection rather than the task, and "not the best" could mean held-back success dropped, a bit of held-back information. `gate.decide_best`, `best/<session>` and the history are unchanged.
- **`edit_file(path, old, new)`**: replaces one exact piece of text (`old` must occur once). In s10 qwen rewrote the 7 KB `agent.py` 11 times between two submits with `write_file`; in s9 a full rewrite of `prompt.md` dropped the action list. An edit counts as a change for `submit`, like `write_file` and `delete_file`.

## Revision 2026-12-05 (2): reliability for long runs

The loop has to run unattended (N ≈ 20, overnight). s8 died on a 402 (out of credits), s10 lost a submit to two rate-limited tasks, and s11 spent its last 50 turns on one broken `tools.json`, so three of five submits never happened.

- **Worktree.** A session runs in `<repo>-sessions/<session>` on `meta/<session>`; the main checkout is never switched. Evals run the worktree's `scripts/eval.py` and write to the main `runs/` (`--runs`), so cached baselines still match. The worktree is removed at the end; the branches stay.
- **Stuck → reset, not end.** When a submit runs out of turns, the abandoned edits are saved as `stuck<k>.diff`, `harness/` is hard-reset to the last submit's commit (HEAD of `meta/<session>`), the Meta Agent is told so, and it gets a fresh budget; at most twice per run. The prompt says this up front.
- **Resume.** The conversation is saved after every turn (`conversation.json`), the baseline's run ids in `baseline.json`. `--resume` recreates the worktree, puts unsubmitted edits back in the tree, rebuilds best / previous from `history.jsonl` and continues the conversation with a short note. `-n` is the session's total.
- **Clean pauses.** A submit isn't played when credits are below $5 (OpenRouter `/credits`), and an eval that lost more than a quarter of its tasks (excluded or crashed) isn't scored; both end the session as `paused`, resumable, and the submit in flight is submitted again on resume. A session doesn't start below $5.
- **Stops.** No new best in 5 submits in a row (`PATIENCE`) ends the session, next to the perfect-train stop. A Meta Agent prompt past 700k tokens ends it as `context_full` (no compaction yet; qwen's limit is 1M; s11 grew 20–35k per submit).
- **Infra noise.** The eval runner plays `infra_error` tasks once more and keeps the second result (`rerun` in the report). The client retries 429/5xx four times (5 s, 15 s, 45 s, 2 min) instead of twice up to 30 s.
- **Readable trail.** `progress.md`: the baseline, one row per submit (held-back included, it's ours), resets, pauses and how the session ended.

Deferred: memory/compaction, K candidates in parallel, a cap on Task Runner calls per episode, Docker isolation.

## Revision 2026-12-05 (3): the Meta Agent sees the Task Runner's thinking

lfm-3-1.7b's reasoning can't be turned off on Liquid, and almost all of a run's output tokens are reasoning (~99%). In s12, 55 runs (19%) ended with a reply cut off at the output limit mid-thought and no tool call: nearly half of all failures, none of them successes. The Meta Agent saw only `unparseable` and the raw harness error.

Probes on the bare harness (train, one run each, `runs/probe-{A,B,C}`): `reasoning_effort: low` barely shortened reasoning (1,750 → 1,686 tokens per call) and solved 6/30 vs 8/30; Liquid's agent sampling (temp 0.1, top_k 50, repetition_penalty 1.1) matched medium (8/30). Neither changes the baseline. The bare harness gets cut off 0–1 times per train eval; the Meta Agent's rule-heavy prompts in s12 got cut off 4–10 times, while s10's code that pre-digests `get_recipe` output cut reasoning per call by ~40%. So the fix is a harness lever, and the Meta Agent needs to see the problem.

- **Recorded per call** (`episode._Watched`): `finish_reason`, whether it named a tool, reasoning tokens, cost. **Per run** (`report["usage"]`): model calls, reasoning tokens, cut-offs, cost.
- **Named failure.** A run that ends `unparseable` because its last reply was cut off without an action gets the error "output limit reached during reasoning; no action returned". The status stays `unparseable`.
- **Shown.** The eval summary and result table add `model_calls`, `reasoning_per_call`, `cut_offs`, `cost`; the digest adds a thinking line per task; the per-task result lines add calls and cut-offs (not part of `← better/worse`). Runs from before this show `–`.
- **Prompt.** The Meta Agent is told the Task Runner's model is small, that thinking is most of the cost, what a cut-off is, and that heavy instructions have made cut-offs more frequent. How to fix it (recovery, external state, shorter prompts) is left for it to find; `harness/` stays bare.

Cut-off recovery (drop the cut-off reply, re-ask "call exactly one tool now", at most once per turn and 5 times per run) was probed outside `harness/`: on the bare harness, with a state block, no gain (8/30, `runs/probe-R`, little to rescue); on `best/s12` alone, train success 0.667 → 0.767 and unparseable 5 → 2 (`runs/probe-S12R`; 7 of 9 cut-off tasks played on, 5 succeeded), for 0.8% more calls. Left out of the baseline on purpose: it's a lever the Meta Agent can now find; if it doesn't, a hint comes later.

Not changed: what counts as best, the baseline harness.

## Revision 2026-12-06: a crashing harness is a failed run, not lost data

s13 submit 2 shipped `agent.py` with a `NameError` that only fired while playing (`validate` only imports it). Every task raised, the eval runner recorded each as a runner crash (left out of every score), and `lost()` paused the session as if the provider had failed. The crash path predates the Meta Agent editing `agent.py`: then, a crash could only be our bug. Two holes: a session stops on the Meta Agent's mistake instead of showing it to it, and a harness that crashes on the hard tasks scores *higher*, because those tasks drop out of the score.

- **Blame.** `episode.run_episode` catches an exception from the harness's `run`; `blame` walks the traceback from the innermost frame and stops at the first one in `harness/` (the harness's fault) or `frozen/` (ours). Library frames are skipped.
- **Harness's fault:** the run is graded as it stands with status `crashed` (scored, success false, not excluded), error `harness crashed: <Type>: <message> (harness/<file>:<line>)`. An infra error or timeout on the last model call still wins: the provider failed first.
- **Ours:** the exception propagates as before; the eval runner records a runner crash, and `lost()` (infra errors + runner crashes only) can pause the session.
- The Meta Agent's prompt lists `crashed` among the ways a run ends.

Also (2026-12-06): the per-task result lines show reasoning tokens; a cached eval from before usage was recorded isn't reused as a baseline.

Also (2026-12-06): text replies. In s13, 11 of 12 unparseable runs per submit weren't cut-offs: lfm ended a reply normally with a text summary ("**Current status** ...") and no tool call, mostly on the hardest tasks (optimal plan ~30 steps vs ~14) after ~70 calls. A run that ends `unparseable` on such a reply gets the error `replied with text instead of a tool call: "<first 200 characters>"`; `usage`, the summary and the result table count `text_replies`. The Meta Agent's prompt names it next to cut-offs; the fix is left to it.

Also (2026-12-07): credit floor $5 → $2. One submit's evals cost $0.8–3.2 in s13–s14 (the high end with Task Runner re-asks), so a heavy submit can still run out mid-eval: its tasks end as infra errors, the session pauses and the submit is played again on resume. OpenRouter keys can also carry their own total limit, which `/credits` doesn't show (s14 paused on "Key limit exceeded"); we check that by hand.

## Revision 2026-12-16: held-back breaks train ties; the final best comes from repeated evals

s57 crowned submit 5 (train 0.833, held-back 0.684) over submits 6 and 8 (held-back 0.842): train success was tied, and train action efficiency, which is single-run noise at that size (0.705 vs 0.695), broke the tie. Each submit is played once, so a train tie is often one task, and rerunning only the crowned submit can't fix a wrong pick.

- **Tie-break** (`gate.decide_best`): held-back success still may not drop; then train success, then held-back success, then train action efficiency. Replayed over s28–s58 it changes the pick in s29, s53 and s57. The Meta Agent never sees the verdict (revision 2026-12-05), so this changes nothing it reads; only the patience stop can shift.
- **Finalize** (`frozen/runner/finalize.py`, `scripts/finalize.py <session>`): after a session, without the Meta Agent, shortlist the top 3 scored submits by their in-session run (same order), play each 3 more times on train and held-back (fresh; the shortlisting run is left out, it is biased upward), pick on the means, then play the pick 3 times on held_out. Each harness is today's `frozen/` with the submit's `harness/`, in a worktree beside the repo; reports already in `runs/` are reused, so a stopped finalize resumes. Result: `runs/meta/<session>/final.json`.
- **What to report:** the held_out mean of the finalized pick. Held-back already selects (the veto, now the tie-break too), so a best's held-back score is optimistic; held_out never selects, it only measures the one pick.
- **Cost:** pod time only (the Meta Agent isn't called). A train + held-back eval takes ~26–32 min, so k=3, reps=3 is ~4.2 h plus ~0.5 h held_out: ~4.7 h, ~$4.20 per session on a Secure 4090, ~$17 per lane of four.

Considered: a shortlist of every submit within one train task of the top (in flat sessions, the usual case, it shortlists about as many; s57 would have 5); judging on train and held-back pooled (more data, but blurs held-back's role); rerunning only the crowned submit (doesn't fix the pick).
