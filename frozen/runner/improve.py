"""One improvement session: baseline once → one Meta Agent conversation → each submit scored.

ADR-0010 (revised). Everything here is outside the Meta Agent's reach: which tasks it sees
(train only), how a candidate is checked and scored, and which submit is the best (it is never
told: no verdict, nothing from the gate).

- A session is one conversation. Each `submit(note)` is checked, played on train and gate at
  once, and compared with the session's best so far (`gate.decide_best`, for us); the train result
  goes back to the Meta Agent as `submit`'s tool result. Nothing is reverted: the next change builds on
  the files as they are.
- Git: the session runs in its own worktree (`<repo>-sessions/<session>`, on `meta/<session>`),
  so the main checkout is never switched and stays free to work in. Every submitted change is
  committed on `meta/<session>` with its outcome, so the branch is the full trail.
  `best/<session>` points at the best commit (the base until something beats the baseline).
  Neither is merged anywhere; that's left to us. The worktree is removed at the end; the
  branches stay. The main working tree must be clean when a session starts, and a session name
  can't be reused.
- Baselines (train and gate) are taken once, before the Meta Agent starts, and reused from
  `runs/` when an eval of the same harness content (`harness_hash`) on the same world
  (`world_hash`), model and provider exists.
- Candidate evals run as subprocesses in the worktree, so they play the harness edited there.
  Harness code itself only ever runs in a container (ADR-0022): every episode, the load check
  and `run_tests`. Eval reports still go to the main repo's `runs/`.
- Each submit is appended to `runs/meta/<session>/history.jsonl`, with its diff next to it;
  the first message is saved there too, and `session.json` at the end.
- Langfuse: one session (`meta-<session>`) holding the Meta Agent trace and every eval.
- Long runs: a session stops on its own after `PATIENCE` submits without a new best (submits
  that changed nothing don't count, here or in the budget), and pauses
  (resumable with `resume=True`) when credits drop under `MIN_CREDITS` dollars or an eval lost
  more than `MAX_LOST` of its tasks to infra errors or crashes. The Meta Agent's conversation is
  saved after every turn; when a submit runs out of turns, the files go back to the last submit.
- Fail fast (2026-12-15, after s44–s47 lost a night to a rule false positive): a baseline with
  any `bypassed` or `crashed` run is unusable (the bare harness never does either, so it's our
  bug); a submit whose train and gate runs are together more than `MAX_BYPASSED` bypassed as
  dictated pauses the session with the commonest reasons ("not chosen" bypasses are the Meta
  Agent's own mistake and go back to it); and a session whose first `PROGRESS_SUBMITS`
  counted submits never beat the baseline's train success by `MIN_GAIN` stops.
"""

import json
import logging
from collections import Counter
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from frozen.data.recipes import RecipeBook
from frozen.runner.check import (data_problems, load_problems, outside_harness, run_tests,
                                  static_problems, validate)
from frozen.runner.digest import read_task, render, task_lines
from frozen.runner.episode import DICTATED, TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER
from frozen.runner.eval import ROOT, RUNS, harness_hash, world_hash
from frozen.runner.gate import decide_best

log = logging.getLogger(__name__)

SHOWN = (("success_rate", "success"), ("mean_action_efficiency", "action_efficiency"),
         ("mean_invalid_actions", "invalid"), ("mean_lookup_ratio", "lookup_ratio"),
         ("mean_inventory_checks", "inventory_checks"), ("mean_waste", "waste"),
         ("model_calls", "model_calls"), ("reasoning_per_call", "reasoning_per_call"),
         ("cut_offs", "cut_offs"), ("text_replies", "text_replies"), ("cost", "cost"))

# work root (the session's worktree), bucket, run_id, session, tags -> eval report
PATIENCE = 5  # submits in a row without a new best end the session
MIN_CREDITS = 10.0  # dollars; below this the session pauses before the next eval (one submit: $0.8–3.2 with qwen; one uncached Opus turn ~$1.50)
MAX_LOST = 0.25  # share of an eval's tasks that may end excluded or crash the runner
MAX_BYPASSED = 0.7  # share of a submit's runs (train + gate) that may end bypassed
PROGRESS_SUBMITS, MIN_GAIN = 3, 0.2  # by then some submit must beat baseline train success by this


class Pause(Exception):
    """Stop the session now so it can be resumed later (low credits, an unusable eval)."""


Evaluate = Callable[[Path, str, str, str, Sequence[str]], dict[str, Any]]
LoadCheck = Callable[[Path], list[str]]  # repo root -> why the harness doesn't load
OnSubmit = Callable[[str], tuple[str, bool, bool]]  # note -> (result text, stop, counts as a submit)
ReadTask = Callable[[str], str]  # task id -> its full run in the latest scored harness
# work root, message, session, on_submit, read_task, max_submits -> Session
Meta = Callable[[Path, str, str, OnSubmit, ReadTask, int], Any]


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
`list_files` and `read_file`, make one focused change with `edit_file` or `write_file`, call `validate()`, then \
`submit(note)`."""


def first_message(digest: str) -> str:
    return (f"## Digest of the baseline's training run\n\n{digest}"
            f"\n\n{ROLE_REMINDER}")


def render_result(record: Mapping[str, Any], columns: Mapping[str, Mapping[str, Any]],
                  tasks: Sequence[str] = (), against: str = "") -> str:
    """`submit`'s tool result: the training numbers in `columns` (label -> metrics: baseline
    and previous) next to this submit's, and one line per task against the previous scored
    harness. Never shows whether it became the best, or anything from the gate: the best is
    our selection, not the Meta Agent's feedback, and "not the best" could leak held-back
    results. Pure."""
    k, outcome = record["submit"], record["outcome"]
    if outcome == "no_change":
        return f"Submit {k} · nothing changed since your last submit, so nothing was scored."
    if outcome == "rejected_check":
        return "\n".join([f"Submit {k} · not scored: the harness failed the check before playing",
                          *(f"- {p}" for p in record["reasons"])])
    labels = [*columns, "this"]
    width = max(len(label) for label in labels) + 2
    lines = [f"Submit {k} · scored on the training tasks", "",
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

def find_run(bucket: str, version: str, world: str, runs: Path = RUNS,
             model: str = TASK_RUNNER_MODEL,
             provider: str = TASK_RUNNER_PROVIDER) -> dict[str, Any] | None:
    """The latest eval of this harness content on this bucket, world, model and provider, if
    any. Runs recorded before usage was (no `cut_offs` in the summary) aren't reused, so the
    baseline column shows the Task Runner's thinking; runs from before the world hash was
    recorded never match."""
    for path in sorted(runs.glob(f"*/{bucket}.json"), reverse=True):
        run = json.loads(path.read_text())
        if (run.get("harness_hash"), run.get("world_hash"), run.get("model"),
                run.get("provider")) == (version, world, model, provider) and "cut_offs" in run.get("summary", {}):
            return run
    return None


def eval_subprocess(root: Path, bucket: str, run_id: str, session: str, tags: Sequence[str],
                    runs: Path = RUNS) -> dict[str, Any]:
    """`root`'s `scripts/eval.py` in a fresh interpreter, so it imports the harness as it is on
    disk there; the report goes to `runs` (the main repo's, not the worktree's)."""
    cmd = [sys.executable, str(root / "scripts" / "eval.py"), bucket, "--run-id", run_id,
           "--session", session, "--runs", str(runs), *(a for t in tags for a in ("--tag", t))]
    log.info("eval %s (%s)", bucket, run_id)
    subprocess.run(cmd, cwd=root, check=True)
    return json.loads((runs / run_id / f"{bucket}.json").read_text())


def worktree_dir(root: Path, session: str) -> Path:
    """Where a session's worktree lives: beside the repo, never inside it."""
    return root.parent / f"{root.name}-sessions" / session


def meta_default(root: Path, message: str, session: str, on_submit: OnSubmit,
                 read_task: ReadTask, max_submits: int, client: Any = None, **more: Any) -> Any:
    """The real Meta Agent: frozen client, its own config, file tools on harness/. `client`
    is only for tests; real runs use the OpenRouter client. `more` goes to `run` as it is
    (`on_stuck`, `on_turn`, and `messages` / `edited` to resume)."""
    from langfuse import propagate_attributes

    from frozen.llm.client import OpenRouterChat
    from meta_agent.agent import Config, FileTools, run

    client, config = client or OpenRouterChat(), Config.load()
    client.check_supported(config.params())
    with propagate_attributes(session_id=session, tags=["meta-agent"]):
        return run(message, client, FileTools(root / "harness"), config, on_submit, max_submits,
                   validate=lambda: validate(root), run_tests=lambda: run_tests(root),
                   read_task=read_task, **more)


CONVERSATION = "conversation.json"  # the Meta Agent's messages, saved after every turn
REASONING = "reasoning.jsonl"  # the Meta Agent's reasoning (summary) per model call, appended
BASELINE = "baseline.json"  # the baseline's run ids and commit, so a resumed session finds them

STUCK = ("Your turn budget for this submit ran out: {turns} model calls without a submit. "
         "harness/ is reset to {where}, so the edits you made since then are gone. Start your "
         "change again from there, and run validate() before you submit.")
RESUMED = ("(The session was interrupted and resumes here. harness/ is as you left it; carry "
           "on where you were.)")


def lost(report: Mapping[str, Any], max_lost: float = MAX_LOST) -> str | None:
    """Why an eval can't be scored, or None: more than `max_lost` of its tasks ended excluded
    (infra errors left after the rerun) or crashed the runner (our bug). A harness that crashes
    isn't counted here: those runs are graded as failed (`crashed`). Pure."""
    summary = report["summary"]
    gone = summary["excluded"] + summary["crashed"]
    if summary["tasks"] and gone / summary["tasks"] > max_lost:
        return (f"eval {report['run_id']}: {gone} of {summary['tasks']} tasks lost to infra "
                f"errors or runner crashes ({summary['statuses']})")
    return None


def baseline_problem(report: Mapping[str, Any]) -> str | None:
    """Why a baseline eval can't be trusted, or None: the bare harness ended a run `bypassed` or
    `crashed`, which only our own code can cause (s40's baseline had a bypassed `craft 4`, the
    rule false positive that later cost s44–s47). Pure."""
    statuses = report["summary"]["statuses"]
    bad = {k: statuses[k] for k in ("bypassed", "crashed") if statuses.get(k)}
    return (f"baseline {report['run_id']} has runs the bare harness can't cause: {bad}; "
            "check the runner's rules before running a session") if bad else None


def bypass_problem(reports: Sequence[Mapping[str, Any]],
                   max_bypassed: float = MAX_BYPASSED) -> str | None:
    """Why a submit should pause the session, or None: more than `max_bypassed` of its runs
    (train and gate together) ended `bypassed` as dictated (ADR-0021 rule 2), the rule that has
    had false positives (s41, s44-s47). A "not chosen" bypass (harness code acting or looking up
    without lfm) is the Meta Agent's own mistake and goes back to it as feedback (s48 and s50
    were paused on it). Names the commonest reasons, so a false positive shows at a glance. Pure."""
    total = sum(r["summary"]["tasks"] for r in reports)
    errors = [str(res["report"]["grade"].get("error")) for r in reports
              for res in r.get("results", ())
              if (res.get("report") or {}).get("grade", {}).get("status") == "bypassed"]
    dictated = [e for e in errors if e.startswith(DICTATED)]
    if not total or len(dictated) / total <= max_bypassed:
        return None
    why = Counter("; ".join(e.split("; ")[:2]) for e in dictated)
    common = "; ".join(f"{k} ×{v}" for k, v in why.most_common(3))
    return (f"{len(dictated)} of {total} runs bypassed as dictated (over {max_bypassed:.0%}): "
            f"{common}")


def no_progress(baseline: Mapping[str, Any], submits: Sequence[Mapping[str, Any]],
                after: int = PROGRESS_SUBMITS, gain: float = MIN_GAIN) -> str | None:
    """Why the session should stop, or None: `after` counted submits in, none has beaten the
    baseline's train success by `gain` (s45–s47 never passed 0.33 from 0.17). Pure."""
    counted = [s for s in submits if s["outcome"] != "no_change"]
    if len(counted) < after:
        return None
    base = baseline["success"] or 0.0
    top = max(((s.get("train") or {}).get("success") or 0.0 for s in counted), default=0.0)
    if top >= base + gain - 1e-9:
        return None
    return (f"no progress: {len(counted)} submits, best train success {top} against the "
            f"baseline's {base} (needs +{gain})")


PROGRESS_HEAD = ("| submit | at (UTC) | outcome | train success / eff / invalid | "
                 "held-back success / eff / invalid | note |\n| --- | --- | --- | --- | --- | --- |\n")


def progress_line(record: Mapping[str, Any]) -> str:
    """One row of `progress.md` for a submit record (ours: held-back numbers shown). Pure."""
    def sei(m: Mapping[str, Any] | None) -> str:
        if not m:
            return "–"
        return " / ".join(_num(m[k]) for k in ("success", "action_efficiency", "invalid"))
    note = record["note"].splitlines()[0][:100].replace("|", "/") if record["note"] else ""
    reasons = "; ".join(record.get("reasons") or []).replace("|", "/").replace("\n", " ")[:120]
    outcome = record["outcome"] + (f" ({reasons})" if record["outcome"] == "rejected_check" else "")
    return (f"| {record['submit']} | {record['at'][11:16]} | {outcome} | "
            f"{sei(record.get('train'))} | {sei(record.get('gate_private'))} | {note} |\n")


def openrouter_credits() -> float:
    from frozen.llm.client import OpenRouterChat
    return OpenRouterChat().credits_left()


def load_run(runs: Path, run_id: str, bucket: str) -> dict[str, Any]:
    return json.loads((runs / run_id / f"{bucket}.json").read_text())


# --- one session ----------------------------------------------------------------------

def improve_session(
    session: str,
    max_submits: int,
    *,
    resume: bool = False,
    root: Path = ROOT,
    runs: Path = RUNS,
    evaluate: Evaluate | None = None,
    load_check: LoadCheck = load_problems,
    meta: Meta = meta_default,
    book: RecipeBook | None = None,
    base: str = "main",
    credits: Callable[[], float] = openrouter_credits,
) -> dict[str, Any]:
    """Run one session and return its summary (also saved as `session.json`).

    Works in a worktree on `meta/<session>`, created from `base`; `root` (the main checkout)
    is never switched. Anything the Meta Agent left unsubmitted at the end is committed too,
    then the worktree is removed.

    `resume` picks up a session that ended early (a failed model call, out of credits, a
    crash): same branch, the saved conversation, submits counted on from `history.jsonl`, and
    `max_submits` is the session's total, not what's left.
    """
    evaluate = evaluate or partial(eval_subprocess, runs=runs)
    main = Repo(root)
    if main.changed():
        raise RuntimeError(f"working tree not clean: {main.changed()[:5]}")
    if (left := credits()) < MIN_CREDITS:
        raise RuntimeError(f"only ${left:.2f} of OpenRouter credits left (minimum ${MIN_CREDITS})")
    try:  # every submit is a commit: fail before spending anything (s15–s17 died on this)
        main.git("var", "GIT_COMMITTER_IDENT")
    except subprocess.CalledProcessError as e:
        raise RuntimeError("git can't commit here: set user.name and user.email") from e
    out_dir, work, branch = runs / "meta" / session, worktree_dir(root, session), f"meta/{session}"
    if resume:
        if not main.has_branch(branch) or not (out_dir / CONVERSATION).exists():
            raise RuntimeError(f"session {session} can't be resumed: no branch {branch} or no "
                               f"saved conversation in {out_dir}")
        if not work.exists():  # it is still there only if the last run was killed
            main.git("worktree", "add", "-q", str(work), branch)
    else:
        if main.has_branch(branch) or out_dir.exists() or work.exists():
            raise RuntimeError(f"session {session} exists already; pick a new name or --resume")
        work.parent.mkdir(parents=True, exist_ok=True)
        main.git("worktree", "add", "-q", "-b", branch, str(work), base)
    repo = Repo(work)
    log.info("session %s: worktree %s", session, work)
    if resume and repo.git("log", "-1", "--format=%s").startswith(
            f"meta {session}: unsubmitted edits"):
        repo.git("reset", "-q", "HEAD~1")  # back in the tree, where the Meta Agent left them
    try:
        return _session(session, max_submits, repo, out_dir, runs, evaluate, load_check, meta,
                        book, resume, credits)
    finally:
        if repo.changed():
            repo.commit_all(f"meta {session}: unsubmitted edits at the end")
        main.git("worktree", "remove", str(work))


def _session(session: str, max_submits: int, repo: Repo, out_dir: Path, runs: Path,
             evaluate: Evaluate, load_check: LoadCheck, meta: Meta,
             book: RecipeBook | None, resume: bool,
             credits: Callable[[], float]) -> dict[str, Any]:
    harness_dir = repo.root / "harness"
    history_path, conversation_path = out_dir / "history.jsonl", out_dir / CONVERSATION
    lf_session = f"meta-{session}"
    started = datetime.now(UTC).isoformat(timespec="seconds")
    if resume:
        previous = out_dir / "session.json"
        if previous.exists():
            started = json.loads(previous.read_text())["started"]
    else:
        out_dir.mkdir(parents=True)

    def both(run_one: Callable[[str], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Train and gate at the same time (each eval is its own subprocess)."""
        with ThreadPoolExecutor(2) as pool:
            train, gate = pool.map(run_one, ("train", "gate"))
        return train, gate

    if resume:
        saved = json.loads((out_dir / BASELINE).read_text())
        base_train, base_gate = (load_run(runs, saved[b], b) for b in ("train", "gate"))
        base_commit = saved["commit"]
    else:
        version, world = harness_hash(harness_dir), world_hash(repo.root / "frozen")

        def baseline(bucket: str) -> dict[str, Any]:
            return find_run(bucket, version, world, runs) or evaluate(
                repo.root, bucket, f"{session}-baseline-{bucket}", lf_session, ["baseline"])

        base_train, base_gate = both(baseline)
        for report in (base_train, base_gate):
            if problem := lost(report) or baseline_problem(report):
                raise RuntimeError(f"baseline unusable: {problem}")
        base_commit = repo.head()
        (out_dir / BASELINE).write_text(json.dumps(
            {"train": base_train["run_id"], "gate": base_gate["run_id"], "commit": base_commit}))
        repo.point(f"best/{session}", base_commit)
    best = {"submit": 0, "commit": base_commit, "train": base_train, "gate": base_gate}
    book = book or RecipeBook()
    # the latest scored harness (baseline, then each scored submit): `previous` in a result,
    # and what read_task shows
    latest = {"label": "baseline", "train": base_train}
    submits: list[dict[str, Any]] = []
    ended: dict[str, str] = {}  # why the session stopped itself, if it did
    if resume and history_path.exists():
        for r in map(json.loads, history_path.read_text().splitlines()):
            submits.append(r)
            if r["outcome"] in ("new_best", "not_best"):
                latest.update(label=f"submit {r['submit']}",
                              train=load_run(runs, r["runs"]["train"], "train"))
            if r["outcome"] == "new_best":
                best.update(submit=r["submit"], commit=r["commit"], train=latest["train"],
                            gate=load_run(runs, r["runs"]["gate"], "gate"))
    message = first_message(render(base_train, book))
    progress = out_dir / "progress.md"

    def event(text: str) -> None:
        """A line in progress.md that isn't a submit: a reset, a pause, the end."""
        with progress.open("a") as f:
            f.write(f"| | {datetime.now(UTC).strftime('%H:%M')} | {text} | | | |\n")

    if not resume:
        (out_dir / "first_message.md").write_text(message)
        bt, bg = metrics(base_train["summary"]), metrics(base_gate["summary"])
        progress.write_text(f"# Session {session}\n\n{PROGRESS_HEAD}" + progress_line(
            {"submit": 0, "at": started, "outcome": "baseline", "note": "", "train": bt,
             "gate_private": bg}))
    else:
        event("resumed")

    def on_submit(note: str) -> tuple[str, bool, bool]:
        k = len(submits) + 1
        record: dict[str, Any] = {"submit": k, "note": note, "runs": {},
                                  "at": datetime.now(UTC).isoformat(timespec="seconds"),
                                  "best_before": best["submit"]}
        columns = {"baseline": metrics(base_train["summary"])}
        prev = latest["train"]
        if latest["label"] != "baseline":
            columns[f"previous ({latest['label']})"] = metrics(prev["summary"])

        def finish(outcome: str, reasons: Sequence[str] = ()) -> tuple[str, bool, bool]:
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
            with progress.open("a") as f:
                f.write(progress_line(record))
            log.info("submit %d: %s %s", k, outcome, "; ".join(reasons))
            if outcome == "new_best" and is_perfect(record["train"]):
                ended["reason"] = ("best is perfect on train (success 1, action_efficiency 1, "
                                   "invalid 0)")
            elif sum(s["submit"] > best["submit"] and s["outcome"] != "no_change"
                     for s in submits) >= PATIENCE:
                ended["reason"] = f"no new best in the last {PATIENCE} submits"
            elif stalled := no_progress(metrics(base_train["summary"]), submits):
                ended["reason"] = stalled
            stop = bool(ended)
            if stop:
                log.info("stopping: %s", ended["reason"])
            tasks, against = (), latest["label"]
            if outcome in ("new_best", "not_best"):
                tasks = task_lines(cand_train, prev)
                latest.update(label=f"submit {k}", train=cand_train)
            return render_result(record, columns, tasks, against), stop, outcome != "no_change"

        record["changed"] = repo.changed()
        if not record["changed"]:
            return finish("no_change")
        (out_dir / f"submit{k}.diff").write_text(repo.diff())
        problems = [f"changed outside harness/: {p}" for p in outside_harness(record["changed"])]
        problems += data_problems(harness_dir) + static_problems(harness_dir)
        if not problems:  # a harness crash while playing is graded as `crashed`
            problems = load_check(repo.root)
        if problems:
            return finish("rejected_check", problems)

        if (left := credits()) < MIN_CREDITS:
            raise Pause(f"only ${left:.2f} of OpenRouter credits left (minimum ${MIN_CREDITS})")
        record["harness"] = harness_hash(harness_dir)
        cand_train, cand_gate = both(lambda bucket: evaluate(
            repo.root, bucket, f"{session}-submit{k}-{bucket}", lf_session,
            ["candidate", f"submit{k}"]))
        for report in (cand_train, cand_gate):
            if problem := lost(report):
                raise Pause(problem)
        if problem := bypass_problem((cand_train, cand_gate)):
            raise Pause(problem)
        record["runs"] = {"train": cand_train["run_id"], "gate": cand_gate["run_id"]}
        record["train"] = metrics(cand_train["summary"])
        # gate numbers stay in the record for us; render_result never shows them
        record["gate_private"] = metrics(cand_gate["summary"])
        decision = decide_best(cand_train["summary"], cand_gate["summary"],
                               best["train"]["summary"], best["gate"]["summary"])
        return finish("new_best" if decision.passed else "not_best", decision.reasons)

    stuck: list[int] = []

    def on_stuck() -> str:
        """Out of turns: keep what was abandoned as a diff, reset to the last submit."""
        stuck.append(len(submits))
        if repo.changed():
            (out_dir / f"stuck{len(stuck)}.diff").write_text(repo.diff())
        repo.git("reset", "-q", "--hard", "HEAD")
        repo.git("clean", "-fdq")
        event(f"out of turns: reset to submit {len(submits)}")
        where = (f"the files of your last submit (submit {len(submits)})" if submits
                 else "the harness as the session started")
        from meta_agent.agent import Config  # the turn budget lives in the Meta Agent's config
        return STUCK.format(turns=Config.load().max_turns, where=where)

    def on_turn(messages: list[dict[str, Any]]) -> None:
        tmp = conversation_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(messages))
        tmp.replace(conversation_path)

    def on_reasoning(turn: int, text: str | None, tokens: int | None) -> None:
        with (out_dir / REASONING).open("a") as f:
            f.write(json.dumps({"submit": len(submits) + 1, "turn": turn, "tokens": tokens,
                                "reasoning": text}) + "\n")

    remaining = max_submits - sum(s["outcome"] != "no_change" for s in submits)
    more: dict[str, Any] = {"on_stuck": on_stuck, "on_turn": on_turn, "on_reasoning": on_reasoning}
    if resume:
        conversation = json.loads(conversation_path.read_text())
        more.update(messages=[*conversation, {"role": "user", "content": RESUMED}],
                    edited=bool(repo.changed()))
    if not resume and is_perfect(metrics(base_train["summary"])):
        log.info("baseline is perfect on train: nothing to gain, the Meta Agent isn't started")
        result: Any = SimpleNamespace(status="perfect_baseline", turns=0, error=None)
    elif remaining <= 0:
        log.info("session %s has its %d submits already", session, max_submits)
        result = SimpleNamespace(status="done", turns=0, error=None)
    else:
        try:
            result = meta(repo.root, message, lf_session, on_submit,
                          lambda task_id: read_task(latest["train"], task_id, book), remaining,
                          **more)
        except Pause as e:  # the submit in flight isn't recorded; resuming submits it again
            log.warning("session %s paused: %s", session, e)
            event(f"paused: {e}")
            result = SimpleNamespace(status="paused", turns=None, error=str(e))
    summary = {"session": session, "started": started,
               "finished": datetime.now(UTC).isoformat(timespec="seconds"),
               "meta_status": result.status, "meta_turns": result.turns, "meta_error": result.error,
               "stop_reason": ended.get("reason"), "resets": len(stuck),
               "resumable": result.status in ("error", "out_of_turns", "paused")
               and len(submits) < max_submits,
               "submits": len(submits), "outcomes": [r["outcome"] for r in submits],
               "baseline": {"train": metrics(base_train["summary"]),
                            "gate_private": metrics(base_gate["summary"]),
                            "runs": [base_train["run_id"], base_gate["run_id"]]},
               "best": {"submit": best["submit"], "commit": best["commit"],
                        "train": metrics(best["train"]["summary"]),
                        "gate_private": metrics(best["gate"]["summary"])}}
    (out_dir / "session.json").write_text(json.dumps(summary, indent=2))
    if result.status != "paused":
        event(f"ended: {result.status}" + (f" ({ended['reason']})" if ended else "")
              + (f" ({result.error})" if result.error else "") + f"; best is submit {best['submit']}")
    return summary
