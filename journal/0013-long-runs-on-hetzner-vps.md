# ADR-0013: Long runs on a Hetzner VPS

**Date**: 2026-12-07
**Status**: accepted
**Deciders**: Daria, Claude

## Context

Meta Agent sessions run unattended for hours, so the laptop had to stay on. A session makes git worktrees and commits, writes `runs/` to disk, and pauses and resumes from disk, so it needs a normal persistent machine rather than a deploy platform.

## Decision

Long runs happen on a Hetzner CPX22 (2 vCPU, 4 GB, Ubuntu 26.04, ~€5/month): user `genesis`, key-only SSH, ufw allowing only SSH, `uv`, sessions in `tmux`. Code moves by git (`git push box main`; the box's checkout accepts pushes via `receive.denyCurrentBranch updateInstead`), results come back by rsync of `runs/`. The box is where runs happen; the laptop is where we edit and analyse. Commands are in `AGENTS.md` under "Cloud runs".

## Alternatives Considered

### Railway

- **Pros**: deploy from git, little setup.
- **Cons**: built for web services; disk resets on redeploy without a volume; no simple SSH + tmux workflow.
- **Why not**: our runs are long-lived jobs that write to their own repo and disk.

### Google Cloud (Compute Engine)

- **Pros**: a normal VM, `gcloud compute ssh`, possible new-account credit.
- **Cons**: e2-small ~$13/month; the free e2-micro (1 GB) is too small for 30 workers plus the solver; heavier console.
- **Why not**: same setup as Hetzner at higher cost, and no credit in hand.

### Keep running on the laptop

- **Pros**: nothing to set up.
- **Cons**: the laptop must stay on for hours.
- **Why not**: that is the problem being solved.

## Consequences

### Positive

- Runs survive the laptop being closed; sessions already pause and resume, so moving between machines is easy.
- Cheap: ~€5/month, ~45 MB of `runs/` per session against ~70 GB of disk.

### Negative

- The API keys (`.env`) live on the box.
- Two copies of the repo can drift if runs or commits happen on both.

### Risks

- rsync of `.git` from the laptop would wipe the box's `meta/*` and `best/*` branches; code goes through git only.
- The box is not a sandbox: Docker isolation of the agents stays parked.
