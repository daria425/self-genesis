"""One improvement iteration: baseline → digest → Meta Agent → check → train → gate → keep or revert.

The multi-iteration loop is deferred; running this again with the same session continues it
(ADR-0010). Everything here is outside the Meta Agent's reach: which tasks it sees (train
only), how a candidate is checked and scored, and what it is told about the gate (only that
it failed there, never the numbers or the tasks).

- Iterations commit to the branch `meta/<session>`, never to main. The working tree must
  be clean when one starts.
- Baselines (train and gate, both taken before the Meta Agent runs) are reused: an eval of
  the same harness content (`harness_hash`) on the same model is found in `runs/` instead of
  being re-run.
- Candidate evals and the load check happen in subprocesses, because `frozen/` imports
  `harness.agent` and the edited code has to be imported fresh.
- Train and gate evals run at the same time (baselines, then candidates). A candidate's gate
  result counts only if it passes train; otherwise it is dropped unrecorded.
- Everything an iteration did is appended to `runs/meta/<session>/history.jsonl`, with its
  diff and the Meta Agent's first message next to it.
- Langfuse: one session per iteration (`meta-<session>-it<N>`) holding the Meta Agent trace,
  and the evals.
"""

import json
import logging
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from frozen.data.recipes import RecipeBook
from frozen.runner.check import (data_problems, load_problems, outside_harness, static_problems,
                                  validate)
from frozen.runner.digest import render
from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER
from frozen.runner.eval import ROOT, RUNS, harness_hash
from frozen.runner.gate import decide_gate, decide_train

log = logging.getLogger(__name__)

SHOWN = (("success_rate", "success"), ("mean_action_efficiency", "action_efficiency"),
         ("mean_invalid_actions", "invalid"), ("mean_lookup_ratio", "lookup_ratio"),
         ("mean_inventory_checks", "inventory_checks"), ("mean_waste", "waste"))

Evaluate = Callable[[str, str, str, Sequence[str]], dict[str, Any]]  # bucket, run_id, session, tags
LoadCheck = Callable[[Path], list[str]]  # repo root -> why the harness doesn't load
Meta = Callable[[str, str], Any]  # first_message, session -> meta_agent.agent.Submission


# --- git ----------------------------------------------------------------------------

class Repo:
    """The few git operations an iteration needs."""

    def __init__(self, root: Path):
        self.root = root

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True,
                              text=True).stdout

    def status(self) -> list[tuple[str, str]]:
        """(code, path) for every changed or untracked file, renames as their new path."""
        out = []
        for line in self.git("status", "--porcelain", "-uall").splitlines():
            code, path = line[:2], line[3:]
            out.append((code, path.split(" -> ")[-1]))
        return out

    def changed(self) -> list[str]:
        return [p for _, p in self.status()]

    def branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD").strip()

    def checkout_branch(self, name: str, base: str) -> None:
        """Check out `name`, creating it from `base` if it doesn't exist yet."""
        if self.branch() == name:
            return
        exists = self.git("branch", "--list", name).strip()
        self.git("checkout", *([name] if exists else ["-b", name, base]))

    def diff(self, prefix: str = "harness") -> str:
        """Tracked changes plus untracked files under prefix, as one diff text."""
        text = self.git("diff", "--", prefix)
        for code, path in self.status():
            if code == "??" and path.startswith(prefix + "/"):
                body = (self.root / path).read_text(errors="replace")
                text += f"\n--- /dev/null\n+++ b/{path}\n" + "".join(
                    f"+{line}\n" for line in body.splitlines())
        return text

    def restore(self, prefix: str = "harness") -> None:
        """Throw away every change under prefix, new files included."""
        self.git("checkout", "--", prefix)
        self.git("clean", "-fdq", "--", prefix)

    def commit(self, prefix: str, message: str) -> str:
        self.git("add", "-A", "--", prefix)
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "--short", "HEAD").strip()


# --- history --------------------------------------------------------------------------

def load_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metrics(summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return None if summary is None else {short: summary.get(key) for key, short in SHOWN}


def is_perfect(record: Mapping[str, Any]) -> bool:
    """Whether the harness this iteration leaves behind scores perfectly on train: every task
    succeeds, at optimal action efficiency, with no invalid actions. Nothing left to gain."""
    m = record.get("train_after") if record.get("outcome") == "accepted" else record.get("train_before")
    return bool(m) and m["success"] == 1.0 and (m["action_efficiency"] or 0) >= 1.0 and m["invalid"] == 0


def _metrics_line(before: Mapping[str, Any] | None, after: Mapping[str, Any] | None) -> str:
    if before is None:
        return ""
    if after is None:
        return " · ".join(f"{k} {v}" for k, v in before.items())
    return " · ".join(f"{k} {before[k]} → {after[k]}" for k in before)


OUTCOME_TEXT = {
    "accepted": "KEPT: it is part of the current harness",
    "rejected_check": "reverted: failed the sanity check before scoring",
    "rejected_train": "reverted: not better on the training tasks",
    "rejected_gate": "reverted: better on training but worse on the held-back tasks "
                     "(details are withheld)",
    "no_submit": "discarded: you didn't call submit",
    "no_change": "nothing changed",
    "meta_error": "discarded: the model call failed",
    "runner_error": "discarded: the runner failed (not your fault)",
}


def render_history(records: Sequence[Mapping[str, Any]]) -> str:
    """What the Meta Agent is told about earlier attempts. Never shows gate numbers. Pure."""
    if not records:
        return "## History\n\nNo earlier attempts: this is the first."
    lines = ["## History", ""]
    for r in records:
        lines.append(f"### Attempt {r['iteration']} · {OUTCOME_TEXT[r['outcome']]}")
        if r.get("note"):
            lines.append(f"note: {r['note']}")
        if r.get("changed"):
            lines.append("changed: " + ", ".join(r["changed"]))
        train = _metrics_line(r.get("train_before"), r.get("train_after"))
        if train:
            lines.append(f"training: {train}")
        if r["outcome"] in ("rejected_check", "rejected_train") and r.get("reasons"):
            lines.append("why: " + "; ".join(r["reasons"]))
        lines.append("")
    return "\n".join(lines).rstrip()


# After the digest, so it's the last thing the Meta Agent reads: a long digest of Task Runner
# reasoning made lfm-3-1.7b take itself for the Task Runner (s5: no file read, no change).
ROLE_REMINDER = """## Your turn

That is the end of the digest. The runs above were played by the Task Runner, not by you. You are \
the Meta Agent: you don't play the game, and `get_recipe`, `craft`, `gather` and `done` are not \
your tools. Your job is to change `harness/` so the Task Runner plays better. Look at it with \
`list_files` and `read_file`, make one focused change with `write_file`, call `validate()`, then \
`submit(note)`."""


def first_message(history: str, digest: str) -> str:
    return (f"{history}\n\n## Digest of the current harness's latest training run\n\n{digest}"
            f"\n\n{ROLE_REMINDER}")


# --- runs -----------------------------------------------------------------------------

def find_run(bucket: str, version: str, runs: Path = RUNS,
             model: str = TASK_RUNNER_MODEL,
             provider: str = TASK_RUNNER_PROVIDER) -> dict[str, Any] | None:
    """The latest eval of this harness content on this bucket, model and provider, if any."""
    for path in sorted(runs.glob(f"*/{bucket}.json"), reverse=True):
        run = json.loads(path.read_text())
        if (run.get("harness_hash"), run.get("model"), run.get("provider")) == (
                version, model, provider):
            return run
    return None


def eval_subprocess(bucket: str, run_id: str, session: str, tags: Sequence[str]) -> dict[str, Any]:
    """`scripts/eval.py` in a fresh interpreter, so it imports the harness as it is on disk."""
    cmd = [sys.executable, str(ROOT / "scripts" / "eval.py"), bucket, "--run-id", run_id,
           "--session", session, *(a for t in tags for a in ("--tag", t))]
    log.info("eval %s (%s)", bucket, run_id)
    subprocess.run(cmd, cwd=ROOT, check=True)
    return json.loads((RUNS / run_id / f"{bucket}.json").read_text())


def meta_default(message: str, session: str) -> Any:
    """The real Meta Agent: frozen client, its own config, file tools on harness/."""
    from langfuse import propagate_attributes

    from frozen.llm.client import OpenRouterChat
    from meta_agent.agent import Config, FileTools, run

    client, config = OpenRouterChat(), Config.load()
    client.check_supported(config.params())
    with propagate_attributes(session_id=session, tags=["meta-agent"]):
        return run(message, client, FileTools(ROOT / "harness"), config,
                   validate=lambda: validate(ROOT))


# --- one iteration ----------------------------------------------------------------------

def improve_once(
    session: str,
    *,
    root: Path = ROOT,
    runs: Path = RUNS,
    evaluate: Evaluate = eval_subprocess,
    load_check: LoadCheck = load_problems,
    meta: Meta = meta_default,
    book: RecipeBook | None = None,
    base: str = "main",
) -> dict[str, Any]:
    """Run one iteration and return its history record (also appended to the history file).

    Works on `meta/<session>`, created from `base` on the session's first iteration, and
    switches back to the starting branch afterwards. Accepted changes stay on the session
    branch; merging them anywhere is left to us.
    """
    repo = Repo(root)
    if repo.changed():
        raise RuntimeError(f"working tree not clean: {repo.changed()[:5]}")
    start = repo.branch()
    repo.checkout_branch(f"meta/{session}", base)
    try:
        return _iterate(session, repo, runs, evaluate, load_check, meta, book)
    finally:
        repo.git("checkout", start)


def _iterate(session: str, repo: Repo, runs: Path, evaluate: Evaluate, load_check: LoadCheck, meta: Meta,
             book: RecipeBook | None) -> dict[str, Any]:
    harness_dir = repo.root / "harness"

    out_dir = runs / "meta" / session
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    history = load_history(history_path)
    n = len(history) + 1
    lf_session = f"meta-{session}-it{n}"
    version = harness_hash(harness_dir)
    record: dict[str, Any] = {"iteration": n, "session": session, "langfuse_session": lf_session,
                              "started": datetime.now(UTC).isoformat(timespec="seconds"),
                              "harness_before": version, "runs": {}}

    def baseline(bucket: str) -> dict[str, Any]:
        run = find_run(bucket, version, runs)
        if run is None:
            run = evaluate(bucket, f"{session}-it{n}-baseline-{bucket}", lf_session,
                           ["baseline", f"it{n}"])
        return run

    def candidate(bucket: str) -> dict[str, Any]:
        return evaluate(bucket, f"{session}-it{n}-{bucket}", lf_session, ["candidate", f"it{n}"])

    def both(evaluate_one: Callable[[str], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Train and gate at the same time (each eval is its own subprocess)."""
        with ThreadPoolExecutor(2) as pool:
            train, gate = pool.map(evaluate_one, ("train", "gate"))
        return train, gate

    def finish(outcome: str, reasons: Sequence[str] = ()) -> dict[str, Any]:
        record.update(outcome=outcome, reasons=list(reasons),
                      finished=datetime.now(UTC).isoformat(timespec="seconds"))
        if outcome != "accepted" and repo.changed():
            repo.restore()
        with history_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        log.info("iteration %d: %s %s", n, outcome, "; ".join(reasons))
        return record

    try:
        # Both baselines before the Meta Agent touches anything. Usually cached: after an
        # accepted change, that iteration's candidate runs are the new harness's baselines.
        base_train, base_gate = both(baseline)
        record["runs"].update(baseline_train=base_train["run_id"], baseline_gate=base_gate["run_id"])
        record["train_before"] = metrics(base_train["summary"])
        message = first_message(render_history(history), render(base_train, book or RecipeBook()))
        (out_dir / f"it{n}.first_message.md").write_text(message)

        sub = meta(message, lf_session)
        record.update(meta_status=sub.status, meta_turns=sub.turns, meta_error=sub.error,
                      note=sub.note)
        changed = repo.changed()
        record["changed"] = changed
        if changed:
            (out_dir / f"it{n}.diff").write_text(repo.diff())
        if sub.status == "error":
            return finish("meta_error", [sub.error or "model call failed"])
        if sub.status == "no_submit":
            return finish("no_submit")
        if not changed:
            return finish("no_change")

        problems = [f"changed outside harness/: {p}" for p in outside_harness(changed)]
        problems += data_problems(harness_dir) + static_problems(harness_dir)
        if not problems:  # a crash while playing shows up in the train eval as `crashed`
            problems = load_check(repo.root)
        if problems:
            return finish("rejected_check", problems)

        record["harness_after"] = harness_hash(harness_dir)
        cand_train, cand_gate = both(candidate)  # the gate run is used only if train passes
        record["runs"]["train"] = cand_train["run_id"]
        record["train_after"] = metrics(cand_train["summary"])
        train = decide_train(cand_train["summary"], base_train["summary"])
        if not train.passed:
            return finish("rejected_train", train.reasons)

        record["runs"]["gate"] = cand_gate["run_id"]
        # gate numbers stay in the record for us; render_history never shows them
        record["gate_private"] = {"before": metrics(base_gate["summary"]),
                                  "after": metrics(cand_gate["summary"])}
        gate = decide_gate(cand_gate["summary"], base_gate["summary"])
        record["gate_reasons_private"] = list(gate.reasons)
        if not gate.passed:
            return finish("rejected_gate")

        record["commit"] = repo.commit("harness", f"meta {session} it{n}: {sub.note.splitlines()[0][:60]}"
                                       f"\n\n{sub.note}")
        return finish("accepted", train.reasons)
    except Exception as e:
        log.exception("iteration %d failed", n)
        finish("runner_error", [f"{type(e).__name__}: {e}"])
        raise
