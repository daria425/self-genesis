# ADR-0011: Meta Agent on qwen3.7-flash, Task Runner on lfm-3-1.7b

**Date**: 2026-12-04
**Status**: accepted
**Deciders**: Daria, Claude

## Context

AGENTS.md said the Task Runner and the Meta Agent use the same model. Since 2026-12-02 both ran `liquid/lfm-3-1.7b` (ADR-0008 revision). As a Task Runner lfm is what we wanted: weak (train success 0.267 bare), so there is a lot to improve. As a Meta Agent it mostly couldn't do the job, across s5–s9:

- It took itself for the Task Runner: s5 read no file and submitted "I exhausted my attempts"; in s9, 7 of its 15 calls were Task Runner actions (`inventory`, `get_recipe`, `gather`, `done`), each answered "unknown tool", even after the role was restated after the digest.
- It never used `read_task` (s9), so it never looked at why a task failed.
- With the session loop (ADR-0010 revision) it made one edit and then submitted notes describing edits it never wrote (s9 submits 2 and 3), although the result said "nothing changed".
- Its edits were messy: `config.yaml` pasted into `prompt.md` (s6, s9).

Its one real edit per session did help (s9: train success 0.267 → 0.733, held-back 0.158 → 0.789), so the loop works; the improver model is the bottleneck.

## Decision

The Meta Agent runs `qwen/qwen3.7-flash` on Alibaba (pinned, 1M context, temperature 0.6, reasoning high), set in `meta_agent/config.yaml`. The Task Runner stays `liquid/lfm-3-1.7b` on Liquid (`TASK_RUNNER_MODEL`, frozen), so the cached lfm baseline still applies.

Also: `submit` is refused, and not counted, when no `write_file` or `delete_file` succeeded since the previous submit (`meta_agent/agent.py`). The turn budget keeps running, so refusals can't loop forever. `improve.py`'s git-based `no_change` stays as a backstop (e.g. a file rewritten unchanged).

## Alternatives Considered

### Keep lfm as both, fix the symptoms (hide Task Runner tool names from the digest, louder results)

- **Pros**: keeps the "same model" setup.
- **Cons**: s6 already restated the role and the result already said "nothing changed"; neither landed.
- **Why not**: we'd be tuning the Meta Agent's scaffolding around a model too small for the job, not studying self-improvement.

### Both on qwen3.7-flash again (s1–s4)

- **Pros**: same-model setup; qwen improved itself to about bare Opus level on train.
- **Cons**: qwen's bare baseline already succeeded on every training task, so little headroom was left.
- **Why not**: lfm as Task Runner leaves room to improve.

### Frontier Meta Agent now (phase 10)

- **Why not yet**: the question is whether a non-frontier improver can do it; frontier stays the later comparison.

## Consequences

### Positive

- The Meta Agent is a model that already showed it can read a digest and edit the harness (s1–s4).
- The Task Runner keeps lots of headroom.

### Negative

- The question changes from "can a model improve itself" to "can a cheap model improve a weaker model's harness". The phase-10 frontier swap is now a second step up, not the first.
- s10 onwards isn't comparable with s5–s9 (different improver).
- Alibaba is qwen3.7-flash's only provider.
