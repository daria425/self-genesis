"""One improvement session: baseline once → one Meta Agent conversation → each submit scored.

ADR-0010 (revised). Everything here is outside the Meta Agent's reach: which tasks it sees
(train only), how a candidate is checked and scored, and what it is told about the gate (only
that it failed there, never the numbers or the tasks).

- A session is one conversation. Each `submit(note)` is checked, played on train and gate at
  once, and compared with the session's best so far (`gate.decide_best`); the result goes back
  to the Meta Agent as `submit`'s tool result. Nothing is reverted: the next change builds on
  the files as they are.
- Git: every submitted change is committed on `meta/<session>` with its outcome, so the branch
  is the full trail. `best/<session>` points at the best commit (the base until something
  beats the baseline). Neither is merged anywhere; that's left to us. The working tree must be
  clean when a session starts, and a session name can't be reused.
- Baselines (train and gate) are taken once, before the Meta Agent starts, and reused from
  `runs/` when an eval of the same harness content (`harness_hash`) on the same model and
  provider exists.
- Candidate evals and the load check happen in subprocesses, because `frozen/` imports
  `harness.agent` and the edited code has to be imported fresh.
- Each submit is appended to `runs/meta/<session>/history.jsonl`, with its diff next to it;
  the first message is saved there too, and `session.json` at the end.
- Langfuse: one session (`meta-<session>`) holding the Meta Agent trace and every eval.
"""

import json
import logging
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from frozen.data.recipes import RecipeBook
from frozen.runner.check import (data_problems, load_problems, outside_harness, static_problems,
                                  validate)
from frozen.runner.digest import read_task, render, task_lines
from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER
from frozen.runner.eval import ROOT, RUNS, harness_hash
from frozen.runner.gate import decide_best

log = logging.getLogger(__name__)

SHOWN = (("success_rate", "success"), ("mean_action_efficiency", "action_efficiency"),
         ("mean_invalid_actions", "invalid"), ("mean_lookup_ratio", "lookup_ratio"),
         ("mean_inventory_checks", "inventory_checks"), ("mean_waste", "waste"))

Evaluate = Callable[[str, str, str, Sequence[str]], dict[str, Any]]  # bucket, run_id, session, tags
LoadCheck = Callable[[Path], list[str]]  # repo root -> why the harness doesn't load
OnSubmit = Callable[[str], tuple[str, bool]]  # note -> (result text for the Meta Agent, stop)
ReadTask = Callable[[str], str]  # task id -> its full run in the latest scored harness
Meta = Callable[[str, str, OnSubmit, ReadTask, int], Any]  # message, session, ..., max_submits -> Session


# --- git ----------------------------------------------------------------------------

class Repo:
    """The few git operations a session needs."""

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

    def has_branch(self, name: str) -> bool:
        return bool(self.git("branch", "--list", name).strip())

    def head(self) -> str:
        return self.git("rev-parse", "--short", "HEAD").strip()

    def point(self, branch: str, rev: str) -> None:
        """Create `branch` at `rev`, or move it there."""
        self.git("branch", "-f", branch, rev)

    def diff(self, prefix: str = "harness") -> str:
        """Tracked changes plus untracked files under prefix, as one diff text."""
        text = self.git("diff", "--", prefix)
        for code, path in self.status():
            if code == "??" and path.startswith(prefix + "/"):
                body = (self.root / path).read_text(errors="replace")
                text += f"\n--- /dev/null\n+++ b/{path}\n" + "".join(
                    f"+{line}\n" for line in body.splitlines())
        return text

    def commit_all(self, message: str) -> str:
        """Commit every change in the working tree (a session's branch holds whatever the Meta
        Agent left, outside harness/ too, so the tree is clean again afterwards)."""
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.head()


# --- what the Meta Agent reads ---------------------------------------------------------

def metrics(summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return None if summary is None else {short: summary.get(key) for key, short in SHOWN}


def is_perfect(train: Mapping[str, Any] | None) -> bool:
    """Whether these train metrics leave nothing to gain: every task succeeds, at optimal
    action efficiency, with no invalid actions. The session stops once the best is perfect."""
    return bool(train) and train["success"] == 1.0 and (train["action_efficiency"] or 0) >= 1.0 \
        and train["invalid"] == 0


# After the digest, so it's the last thing the Meta Agent reads: a long digest of Task Runner
# reasoning made lfm-3-1.7b take itself for the Task Runner (s5: no file read, no change).
ROLE_REMINDER = """## Your turn

That is the end of the digest. The runs above were played by the Task Runner, not by you. You are \
the Meta Agent: you don't play the game, and `get_recipe`, `craft`, `gather` and `done` are not \
your tools. Your job is to change `harness/` so the Task Runner plays better. Look at it with \
`list_files` and `read_file`, make one focused change with `write_file`, call `validate()`, then \
`submit(note)`."""


def first_message(digest: str) -> str:
    return (f"## Digest of the baseline's training run\n\n{digest}"
            f"\n\n{ROLE_REMINDER}")


def render_result(record: Mapping[str, Any], columns: Mapping[str, Mapping[str, Any]],
                  tasks: Sequence[str] = (), against: str = "") -> str:
    """`submit`'s tool result: the verdict, the training numbers in `columns` (label ->
    metrics, e.g. baseline / best / previous) next to this submit's, and one line per task
    against the previous scored harness. Never shows gate numbers. Pure."""
    k, outcome = record["submit"], record["outcome"]
    if outcome == "no_change":
        return f"Submit {k} · nothing changed since your last submit, so nothing was scored."
    if outcome == "rejected_check":
        return "\n".join([f"Submit {k} · not scored: the harness failed the check before playing",
                          *(f"- {p}" for p in record["reasons"])])
    verdict = "NEW BEST" if outcome == "new_best" else "not the new best"
    labels = [*columns, "this"]
    width = max(len(label) for label in labels) + 2
    lines = [f"Submit {k} · {verdict}: {'; '.join(record['reasons'])}", "",
             "training".ljust(18) + "".join(label.rjust(width) for label in labels)]
    for name, v in record["train"].items():
        lines.append(name.ljust(18) + "".join(_num(c[name]).rjust(width) for c in columns.values())
                     + _num(v).rjust(width))
    if tasks:
        lines += ["", f"per task, against {against}:", *tasks]
    return "\n".join(lines)


def _num(v: Any) -> str:
    return "–" if v is None else str(round(v, 3))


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


def meta_default(message: str, session: str, on_submit: OnSubmit, read_task: ReadTask,
                 max_submits: int, root: Path = ROOT, client: Any = None) -> Any:
    """The real Meta Agent: frozen client, its own config, file tools on harness/. `client`
    is only for tests; real runs use the OpenRouter client."""
    from langfuse import propagate_attributes

    from frozen.llm.client import OpenRouterChat
    from meta_agent.agent import Config, FileTools, run

    client, config = client or OpenRouterChat(), Config.load()
    client.check_supported(config.params())
    with propagate_attributes(session_id=session, tags=["meta-agent"]):
        return run(message, client, FileTools(root / "harness"), config, on_submit, max_submits,
                   validate=lambda: validate(root), read_task=read_task)


# --- one session ----------------------------------------------------------------------

def improve_session(
    session: str,
    max_submits: int,
    *,
    root: Path = ROOT,
    runs: Path = RUNS,
    evaluate: Evaluate = eval_subprocess,
    load_check: LoadCheck = load_problems,
    meta: Meta = meta_default,
    book: RecipeBook | None = None,
    base: str = "main",
) -> dict[str, Any]:
    """Run one session and return its summary (also saved as `session.json`).

    Works on `meta/<session>`, created from `base`, and switches back to the starting branch
    afterwards. Anything the Meta Agent left unsubmitted at the end is committed too, so the
    tree is clean again.
    """
    repo = Repo(root)
    if repo.changed():
        raise RuntimeError(f"working tree not clean: {repo.changed()[:5]}")
    out_dir = runs / "meta" / session
    if repo.has_branch(f"meta/{session}") or out_dir.exists():
        raise RuntimeError(f"session {session} exists already; pick a new name")
    start = repo.branch()
    repo.git("checkout", "-q", "-b", f"meta/{session}", base)
    try:
        return _session(session, max_submits, repo, out_dir, runs, evaluate, load_check, meta, book)
    finally:
        if repo.changed():
            repo.commit_all(f"meta {session}: unsubmitted edits at the end")
        repo.git("checkout", "-q", start)


def _session(session: str, max_submits: int, repo: Repo, out_dir: Path, runs: Path,
             evaluate: Evaluate, load_check: LoadCheck, meta: Meta,
             book: RecipeBook | None) -> dict[str, Any]:
    harness_dir = repo.root / "harness"
    out_dir.mkdir(parents=True)
    history_path = out_dir / "history.jsonl"
    lf_session = f"meta-{session}"
    started = datetime.now(UTC).isoformat(timespec="seconds")

    def both(run_one: Callable[[str], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Train and gate at the same time (each eval is its own subprocess)."""
        with ThreadPoolExecutor(2) as pool:
            train, gate = pool.map(run_one, ("train", "gate"))
        return train, gate

    version = harness_hash(harness_dir)

    def baseline(bucket: str) -> dict[str, Any]:
        return find_run(bucket, version, runs) or evaluate(
            bucket, f"{session}-baseline-{bucket}", lf_session, ["baseline"])

    base_train, base_gate = both(baseline)
    best = {"submit": 0, "commit": repo.head(), "train": base_train, "gate": base_gate}
    repo.point(f"best/{session}", best["commit"])
    book = book or RecipeBook()
    # the latest scored harness (baseline, then each scored submit): `previous` in a result,
    # and what read_task shows
    latest = {"label": "baseline", "train": base_train}
    message = first_message(render(base_train, book))
    (out_dir / "first_message.md").write_text(message)
    submits: list[dict[str, Any]] = []

    def on_submit(note: str) -> str:
        k = len(submits) + 1
        record: dict[str, Any] = {"submit": k, "note": note, "runs": {},
                                  "at": datetime.now(UTC).isoformat(timespec="seconds"),
                                  "best_before": best["submit"]}
        columns = {"baseline": metrics(base_train["summary"]),
                   "best" if best["submit"] == 0 else f"best (submit {best['submit']})":
                       metrics(best["train"]["summary"])}
        prev = latest["train"]
        if latest["label"] != "baseline":
            columns[f"previous ({latest['label']})"] = metrics(prev["summary"])

        def finish(outcome: str, reasons: Sequence[str] = ()) -> str:
            record.update(outcome=outcome, reasons=list(reasons))
            if record["changed"]:
                record["commit"] = repo.commit_all(f"meta {session} submit {k} ({outcome}): "
                                                   f"{note.splitlines()[0][:60]}\n\n{note}")
            if outcome == "new_best":
                best.update(submit=k, commit=record["commit"], train=cand_train, gate=cand_gate)
                repo.point(f"best/{session}", record["commit"])
            submits.append(record)
            with history_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            log.info("submit %d: %s %s", k, outcome, "; ".join(reasons))
            stop = outcome == "new_best" and is_perfect(record["train"])
            if stop:
                log.info("best is perfect on train (success 1, action_efficiency 1, invalid 0): "
                         "stopping")
            tasks, against = (), latest["label"]
            if outcome in ("new_best", "not_best"):
                tasks = task_lines(cand_train, prev)
                latest.update(label=f"submit {k}", train=cand_train)
            return render_result(record, columns, tasks, against), stop

        record["changed"] = repo.changed()
        if not record["changed"]:
            return finish("no_change")
        (out_dir / f"submit{k}.diff").write_text(repo.diff())
        problems = [f"changed outside harness/: {p}" for p in outside_harness(record["changed"])]
        problems += data_problems(harness_dir) + static_problems(harness_dir)
        if not problems:  # a crash while playing shows up in the train eval as `crashed`
            problems = load_check(repo.root)
        if problems:
            return finish("rejected_check", problems)

        record["harness"] = harness_hash(harness_dir)
        cand_train, cand_gate = both(lambda bucket: evaluate(
            bucket, f"{session}-submit{k}-{bucket}", lf_session, ["candidate", f"submit{k}"]))
        record["runs"] = {"train": cand_train["run_id"], "gate": cand_gate["run_id"]}
        record["train"] = metrics(cand_train["summary"])
        # gate numbers stay in the record for us; render_result never shows them
        record["gate_private"] = metrics(cand_gate["summary"])
        decision = decide_best(cand_train["summary"], cand_gate["summary"],
                               best["train"]["summary"], best["gate"]["summary"])
        return finish("new_best" if decision.passed else "not_best", decision.reasons)

    if is_perfect(metrics(base_train["summary"])):
        log.info("baseline is perfect on train: nothing to gain, the Meta Agent isn't started")
        result: Any = SimpleNamespace(status="perfect_baseline", turns=0, error=None)
    else:
        result = meta(message, lf_session, on_submit,
                      lambda task_id: read_task(latest["train"], task_id, book), max_submits)
    summary = {"session": session, "started": started,
               "finished": datetime.now(UTC).isoformat(timespec="seconds"),
               "meta_status": result.status, "meta_turns": result.turns, "meta_error": result.error,
               "submits": len(submits), "outcomes": [r["outcome"] for r in submits],
               "baseline": {"train": metrics(base_train["summary"]),
                            "gate_private": metrics(base_gate["summary"]),
                            "runs": [base_train["run_id"], base_gate["run_id"]]},
               "best": {"submit": best["submit"], "commit": best["commit"],
                        "train": metrics(best["train"]["summary"]),
                        "gate_private": metrics(best["gate"]["summary"])}}
    (out_dir / "session.json").write_text(json.dumps(summary, indent=2))
    return summary
