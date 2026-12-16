"""A finished session's final best, picked from repeated evals (ADR-0010 revision 2026-12-16).

In a session every submit is played once, and one run is noisy: a train tie between submits is
often one task. So after the session, without the Meta Agent:

1. shortlist the top `k` scored submits by their in-session run (train success, held-back
   success, train action efficiency: the order `gate.decide_best` uses);
2. play each shortlisted harness `reps` more times on train and held-back, fresh;
3. pick the one with the best means, in the same order;
4. play the pick `reps` times on held_out, which nothing ever selects on: that is the number
   to report.

Each harness is played with today's `frozen/` and the submit's `harness/`, in a worktree beside
the repo. Reports go to the main `runs/`; one already there for the same run id is reused, so a
finalize that stopped can be run again and only plays what is missing.
"""

import json
import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from frozen.runner.eval import RUNS
from frozen.runner.improve import Repo, eval_subprocess, lost, metrics

log = logging.getLogger(__name__)

K, REPS = 3, 3
AVERAGED = ("success", "action_efficiency", "invalid")

Evaluate = Callable[[Path, str, str, str, Sequence[str]], dict[str, Any]]


def rank_key(train: Mapping[str, Any], gate: Mapping[str, Any]) -> tuple[float, float, float]:
    """Higher is better. A run with no success has no efficiency: counts as 0. Pure."""
    return (train["success"] or 0.0, gate["success"] or 0.0, train["action_efficiency"] or 0.0)


def shortlist(history: Sequence[Mapping[str, Any]], k: int = K) -> list[Mapping[str, Any]]:
    """The top `k` scored submits by their in-session run; earlier first on a full tie. Pure."""
    scored = [h for h in history if h.get("train") and h.get("gate_private")]
    return sorted(scored, key=lambda h: rank_key(h["train"], h["gate_private"]), reverse=True)[:k]


def mean(runs: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Mean of each averaged metric over runs that have it (efficiency is None when a run
    solved nothing). Pure."""
    out: dict[str, float | None] = {}
    for name in AVERAGED:
        values = [r[name] for r in runs if r[name] is not None]
        out[name] = round(sum(values) / len(values), 3) if values else None
    return out


def pick(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The candidate with the best means; the earlier in the shortlist on a tie. Pure."""
    return max(candidates, key=lambda c: rank_key(c["train_mean"], c["gate_mean"]))


def _scored(report: Mapping[str, Any]) -> dict[str, Any]:
    return {**metrics(report["summary"]), "statuses": report["summary"].get("statuses")}


class _Worktree:
    """A detached worktree at the repo's HEAD whose `harness/` is swapped per submit."""

    def __init__(self, root: Path, session: str):
        self.repo, self.dir = Repo(root), root.parent / f"{root.name}-sessions" / f"{session}-final"

    def __enter__(self) -> "_Worktree":
        if self.dir.exists():
            self.repo.git("worktree", "remove", "--force", str(self.dir))
        self.repo.git("worktree", "add", "--detach", str(self.dir), "HEAD")
        return self

    def use(self, commit: str) -> None:
        """Exactly the submit's harness/: files it doesn't have are gone."""
        shutil.rmtree(self.dir / "harness")
        Repo(self.dir).git("checkout", commit, "--", "harness")

    def __exit__(self, *exc: object) -> None:
        self.repo.git("worktree", "remove", "--force", str(self.dir))


def finalize_session(session: str, root: Path, runs: Path = RUNS, *, k: int = K,
                     reps: int = REPS, evaluate: Evaluate | None = None) -> dict[str, Any]:
    """Shortlist, replay, pick, then held_out; writes `runs/meta/<session>/final.json`."""
    evaluate = evaluate or (lambda *a: eval_subprocess(*a, runs=runs))
    out_dir = runs / "meta" / session
    history = [json.loads(line) for line in (out_dir / "history.jsonl").read_text().splitlines()]
    short = shortlist(history, k)
    if not short:
        raise ValueError(f"{session}: no scored submit to finalize")

    def play(work: Path, bucket: str, run_id: str) -> dict[str, Any]:
        path = runs / run_id / f"{bucket}.json"
        report = (json.loads(path.read_text()) if path.exists()
                  else evaluate(work, bucket, run_id, session, ["finalize"]))
        if problem := lost(report):
            raise RuntimeError(problem)
        return report

    candidates: list[dict[str, Any]] = []
    with _Worktree(root, session) as wt:
        frozen_commit = Repo(root).head()
        for h in short:
            wt.use(h["commit"])
            label = f"{session}-final-s{h['submit']}"
            rep_runs, train, gate = [], [], []
            for i in range(1, reps + 1):
                with ThreadPoolExecutor(2) as pool:
                    t, g = pool.map(lambda b: play(wt.dir, b, f"{label}-r{i}-{b}"),
                                    ("train", "gate"))
                rep_runs.append({"train": t["run_id"], "gate": g["run_id"]})
                train.append(_scored(t))
                gate.append(_scored(g))
                log.info("%s submit %d rep %d: train %s, held-back %s", session, h["submit"], i,
                         train[-1]["success"], gate[-1]["success"])
            candidates.append({"submit": h["submit"], "commit": h["commit"],
                               "in_session": {"train": h["train"], "gate": h["gate_private"]},
                               "runs": rep_runs, "train": train, "gate": gate,
                               "train_mean": mean(train), "gate_mean": mean(gate)})
        best = pick(candidates)
        wt.use(best["commit"])
        held = [_scored(play(wt.dir, "held_out", f"{session}-final-pick-r{i}-held_out"))
                for i in range(1, reps + 1)]

    final = {"session": session, "frozen_commit": frozen_commit, "k": k, "reps": reps,
             "candidates": candidates, "pick": best["submit"], "pick_commit": best["commit"],
             "held_out": held, "held_out_mean": mean(held)}
    (out_dir / "final.json").write_text(json.dumps(final, indent=2))
    return final
