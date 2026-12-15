"""One improvement session in a throwaway git repo, with fake evals and a scripted Meta Agent."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from frozen.data.recipes import RecipeBook
from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER
from frozen.runner.eval import harness_hash, world_hash
from frozen.runner.improve import (PATIENCE, PROGRESS_SUBMITS, Repo, bypass_problem, eval_subprocess,
                                   find_run, improve_session, lost, meta_default, no_progress,
                                   worktree_dir)


def summary(success=0.5, eff=0.70, invalid=6.0):
    return {"tasks": 1, "scored": 1, "excluded": 0, "crashed": 0, "success_rate": success,
            "mean_action_efficiency": eff, "mean_invalid_actions": invalid, "mean_waste": 1.0,
            "mean_lookup_ratio": 1.2, "mean_repeat_lookups": 0.2, "mean_inventory_checks": 4.0,
            "statuses": {"done": 1}, "by_tag": {}}


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "harness").mkdir(parents=True)
    (root / "harness" / "prompt.md").write_text("play")
    (root / ".gitignore").write_text("runs/\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "init")
    return root


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


class Evals:
    """Fake evaluator: scores by what prompt.md says. `scores[text] = (train, gate)`; anything
    not listed scores as the baseline."""

    def __init__(self, scores=None, runs=None):
        """`runs`: also write each report there, as the real eval does."""
        self.scores, self.calls, self.roots, self.runs = scores or {}, [], set(), runs

    def __call__(self, root, bucket, run_id, session, tags):
        self.calls.append((bucket, run_id, tuple(tags)))
        self.roots.add(root)
        text = (root / "harness/prompt.md").read_text()
        train, gate, *results = self.scores.get(text, (summary(), summary()))
        report = {"run_id": run_id, "bucket": bucket, "model": "m", "summary":
                  train if bucket == "train" else gate,
                  "results": results[min(len(results) - 1, bucket != "train")] if results else []}
        if self.runs:
            (self.runs / run_id).mkdir(parents=True, exist_ok=True)
            (self.runs / run_id / f"{bucket}.json").write_text(json.dumps(report))
        return report


class Meta:
    """Scripted Meta Agent: each step writes files (or nothing), then submits. Keeps what
    `submit` returned, as the model would read it."""

    def __init__(self, *steps):
        self.steps, self.results = steps, []

    def __call__(self, root, message, session, on_submit, read_task, max_submits, **more):
        self.root, self.message, self.session, self.read_task = root, message, session, read_task
        self.more = more
        for i, files in enumerate(self.steps[:max_submits]):
            for path, text in files.items():
                (self.root / "harness" / path).parent.mkdir(parents=True, exist_ok=True)
                (self.root / "harness" / path).write_text(text)
            text, stop, _ = on_submit(f"note {i + 1}")
            self.results.append(text)
            if stop:
                return SimpleNamespace(status="stopped", turns=i + 1, error=None)
        return SimpleNamespace(status="done", turns=len(self.steps), error=None)


def loads_ok(root):
    return []


def session(repo, evals, meta, book, n=3, name="s1", load_check=loads_ok, resume=False,
            credits=lambda: 30.0):
    return improve_session(name, n, root=repo, runs=repo / "runs", evaluate=evals,
                           load_check=load_check, meta=meta, book=book, resume=resume,
                           credits=credits)


def test_submits_build_on_each_other_and_best_tracks_the_strongest(repo, book):
    evals = Evals({"v1": (summary(success=0.6, eff=0.5), summary()),
                         "v2": (summary(success=0.5, eff=0.9), summary())})
    meta = Meta({"prompt.md": "v1"}, {"prompt.md": "v2", "lessons.md": "fuel"}, {})
    out = session(repo, evals, meta, book)

    assert out["outcomes"] == ["new_best", "not_best", "no_change"]
    assert out["best"]["submit"] == 1
    # the verdict is ours: both results read the same way to the Meta Agent
    assert [r.splitlines()[0] for r in meta.results[:2]] == [
        "Submit 1 · scored on the training tasks", "Submit 2 · scored on the training tasks"]
    assert not any("best" in r.lower() for r in meta.results)
    assert "nothing changed" in meta.results[2]
    assert meta.session == "meta-s1" and "## Digest" in meta.message

    r = Repo(repo)
    assert r.branch() == "main" and r.changed() == []
    assert (repo / "harness/prompt.md").read_text() == "play"  # main keeps the bare harness
    # everything ran in the session's worktree, which is gone afterwards; main was never switched
    work = worktree_dir(repo, "s1")
    assert evals.roots == {work} and meta.root == work and not work.exists()
    assert "s1" not in r.git("worktree", "list")
    # nothing reverted: the session branch ends with submit 2's files, best points at submit 1
    assert r.git("show", "meta/s1:harness/prompt.md") == "v2"
    assert r.git("show", "meta/s1:harness/lessons.md") == "fuel"
    assert r.git("show", "best/s1:harness/prompt.md") == "v1"
    log = r.git("log", "--format=%s", "main..meta/s1").splitlines()
    assert log == ["meta s1 submit 2 (not_best): note 2", "meta s1 submit 1 (new_best): note 1"]

    kinds = [(c[0], c[2][0]) for c in evals.calls]  # train and gate run together: order varies
    assert sorted(kinds[:2]) == [("gate", "baseline"), ("train", "baseline")]  # baselines once
    assert len(kinds) == 6
    history = [json.loads(line) for line in
               (repo / "runs/meta/s1/history.jsonl").read_text().splitlines()]
    assert [h["best_before"] for h in history] == [0, 1, 1]
    assert "+fuel" in (repo / "runs/meta/s1/submit2.diff").read_text()


def task(success, eff, invalid):
    return [{"id": "torch", "report": {"grade": {"success": success, "action_efficiency": eff,
                                                 "invalid_actions": invalid, "waste": 0,
                                                 "excluded": False}}}]


def test_results_compare_with_baseline_and_previous_and_read_task_follows(repo, book):
    # the baseline has no task results here (the digest of it would need full reports)
    evals = Evals({"v1": (summary(success=0.6), summary(), task(True, 0.5, 2)),
                         "v2": (summary(success=0.55), summary(), task(True, 0.8, 2))})
    meta = Meta({"prompt.md": "v1"}, {"prompt.md": "v2"})
    session(repo, evals, meta, book)
    first, second = ([" ".join(line.split()) for line in r.splitlines()] for r in meta.results)
    assert first[2] == "training baseline this" and "per task, against baseline:" in first
    assert "torch ✓ eff 0.5 invalid 2 waste 0" in first
    assert second[2] == "training baseline previous (submit 1) this"
    assert second[3] == "success 0.5 0.6 0.55"
    assert "per task, against submit 1:" in second
    assert "torch ✓ → ✓ eff 0.5 → 0.8 invalid 2 → 2 waste 0 → 0 ← better" in second
    # read_task looks at the latest scored harness: unknown ids list that run's tasks
    assert "torch" in meta.read_task("nope")


def test_a_failed_check_is_not_scored_but_the_files_stay(repo, book):
    evals = Evals()
    meta = Meta({"tools.py": "import frozen.sim.sim\n"})
    out = session(repo, evals, meta, book, n=1)
    assert out["outcomes"] == ["rejected_check"]
    assert meta.results[0].splitlines() == [
        "Submit 1 · not scored: the harness failed the check before playing",
        "- harness/tools.py:1: imports frozen.sim.sim"]
    assert all("baseline" in c[2] for c in evals.calls)
    assert "frozen.sim" in Repo(repo).git("show", "meta/s1:harness/tools.py")


def test_a_harness_that_does_not_load_fails_the_check(repo, book):
    meta = Meta({"prompt.md": "x"})
    out = session(repo, Evals(), meta, book, n=1,
                  load_check=lambda root: ["the harness does not load: boom"])
    assert out["outcomes"] == ["rejected_check"] and "boom" in meta.results[0]


def test_worse_held_back_blocks_best_and_hides_the_numbers(repo, book):
    evals = Evals({"overfit": (summary(success=0.9), summary(success=0.123))})
    meta = Meta({"prompt.md": "overfit"})
    out = session(repo, evals, meta, book, n=1)
    assert out["outcomes"] == ["not_best"] and out["best"]["submit"] == 0
    # not even a hint that held-back blocked it
    assert "held-back" not in meta.results[0] and "0.123" not in meta.results[0]
    assert Repo(repo).git("rev-parse", "best/s1") == Repo(repo).git("rev-parse", "main")


def test_a_perfect_best_ends_the_session(repo, book):
    perfect = summary(success=1.0, eff=1.0, invalid=0)
    evals = Evals({"v1": (summary(success=1.0, eff=0.9, invalid=0), summary()),
                         "v2": (perfect, summary())})
    meta = Meta({"prompt.md": "v1"}, {"prompt.md": "v2"}, {"prompt.md": "v3"})
    out = session(repo, evals, meta, book)
    assert out["outcomes"] == ["new_best", "new_best"] and out["meta_status"] == "stopped"


def test_a_perfect_baseline_never_starts_the_meta_agent(repo, book):
    perfect = summary(success=1.0, eff=1.0, invalid=0)
    meta = Meta({"prompt.md": "v1"})
    out = session(repo, Evals({"play": (perfect, summary())}), meta, book)
    assert out["meta_status"] == "perfect_baseline" and meta.results == []


def test_cached_baselines_are_reused(repo, book):
    version, world = harness_hash(repo / "harness"), world_hash(repo / "frozen")
    for bucket in ("train", "gate"):
        path = repo / "runs" / f"cached-{bucket}" / f"{bucket}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"run_id": f"cached-{bucket}", "bucket": bucket,
                                    "harness_hash": version, "world_hash": world,
                                    "model": TASK_RUNNER_MODEL, "provider": TASK_RUNNER_PROVIDER,
                                    "summary": {**summary(), "cut_offs": 0},
                                    "results": []}))
    evals = Evals()
    out = session(repo, evals, Meta(), book)
    assert evals.calls == [] and out["baseline"]["runs"] == ["cached-train", "cached-gate"]


def test_unsubmitted_edits_at_the_end_are_committed_on_the_session_branch(repo, book):
    def meta(root, message, session, on_submit, read_task, max_submits, **more):
        (root / "harness/prompt.md").write_text("half done")
        return SimpleNamespace(status="out_of_turns", turns=50, error=None)
    out = session(repo, Evals(), meta, book)
    assert out["submits"] == 0 and out["meta_status"] == "out_of_turns"
    r = Repo(repo)
    assert r.branch() == "main" and r.changed() == []
    assert r.git("show", "meta/s1:harness/prompt.md") == "half done"


def test_dirty_tree_and_reused_session_names_are_refused(repo, book):
    session(repo, Evals(), Meta(), book)
    with pytest.raises(RuntimeError, match="exists already"):
        session(repo, Evals(), Meta(), book)
    (repo / "notes.txt").write_text("wip")
    with pytest.raises(RuntimeError, match="not clean"):
        session(repo, Evals(), Meta(), book, name="s2")


def test_meta_default_wires_the_real_agent(repo):
    """The real Meta Agent loop and config, only the HTTP client faked: catches a call that no
    longer matches `meta_agent.agent.run` (a fake Meta Agent can't)."""
    replies = [[{"id": "c1", "type": "function", "function": {
        "name": "write_file", "arguments": json.dumps({"path": "harness/prompt.md", "content": "v1"})}}],
               [{"id": "c2", "type": "function", "function": {
                   "name": "submit", "arguments": json.dumps({"note": "sharper"})}}]]

    class Client:
        def check_supported(self, params):
            pass

        def __call__(self, messages, **params):
            return SimpleNamespace(error_kind=None, error=None, content=None, finish_reason="tool_calls",
                                   tool_calls=tuple(replies.pop(0)))

    seen = []
    result = meta_default(repo, "digest", "meta-t", lambda note: (seen.append(note) or "scored", False, True),
                          lambda task: "", 1, client=Client())
    assert result.status == "done" and seen == ["sharper"]
    assert (repo / "harness/prompt.md").read_text() == "v1"


def test_find_run_matches_harness_content_world_model_and_provider(tmp_path):
    q = "qwen/qwen3.7-flash"
    for run_id, version, world, model, provider in [
            ("a", "h1", "w1", q, "alibaba"), ("b", "h1", "w1", "other", "alibaba"),
            ("c", "h2", "w1", q, "alibaba"), ("d", "h1", "w1", q, "together"),
            ("e", "h1", "w1", q, None),  # e: from before the pin
            ("f", "h1", "w1", q, "alibaba"),  # f: from before usage
            ("g", "h1", "w2", q, "alibaba"),  # g: same harness, other world
            ("h", "h1", None, q, "alibaba")]:  # h: from before the world hash
        (tmp_path / run_id).mkdir()
        summary = {} if run_id == "f" else {"cut_offs": 0}
        (tmp_path / run_id / "train.json").write_text(json.dumps(
            {"run_id": run_id, "harness_hash": version, "world_hash": world, "model": model,
             "provider": provider, "summary": summary}))
    assert find_run("train", "h1", "w1", tmp_path, q, "alibaba")["run_id"] == "a"
    assert find_run("train", "h1", "w1", tmp_path, q, "together")["run_id"] == "d"
    assert find_run("train", "h1", "w3", tmp_path, q, "alibaba") is None
    assert find_run("train", "h3", "w1", tmp_path) is None


def test_eval_subprocess_runs_the_worktrees_script_and_reports_to_the_main_runs(tmp_path):
    """The real subprocess call, with a stand-in for scripts/eval.py: it must run the work root's
    copy (so it imports that harness) and write where `runs` says, not inside the worktree."""
    work, runs = tmp_path / "work", tmp_path / "main-runs"
    (work / "scripts").mkdir(parents=True)
    (work / "scripts" / "eval.py").write_text(
        "import json, os, pathlib, sys\n"
        "a = sys.argv[1:]\n"
        "out = pathlib.Path(a[a.index('--runs') + 1]) / a[a.index('--run-id') + 1]\n"
        "out.mkdir(parents=True)\n"
        "(out / (a[0] + '.json')).write_text(json.dumps({'cwd': os.getcwd(), 'args': a}))\n")
    report = eval_subprocess(work, "train", "s1-submit1-train", "meta-s1", ["candidate"], runs=runs)
    assert report["cwd"] == str(work)
    assert report["args"][:3] == ["train", "--run-id", "s1-submit1-train"]
    assert ["--tag", "candidate"] == report["args"][-2:]
    assert not (work / "runs").exists()


def test_out_of_turns_resets_to_the_last_submit_and_keeps_the_abandoned_diff(repo, book):
    told = []

    def meta(root, message, session, on_submit, read_task, max_submits, on_stuck, **more):
        (root / "harness/prompt.md").write_text("v1")
        on_submit("note 1")
        (root / "harness/prompt.md").write_text("broken")
        (root / "harness/gen.py").write_text("scratch")
        told.append(on_stuck())  # the turn budget ran out
        told.append((root / "harness/prompt.md").read_text())
        told.append((root / "harness/gen.py").exists())
        return SimpleNamespace(status="out_of_turns", turns=100, error=None)

    out = session(repo, Evals(), meta, book)
    assert "reset to the files of your last submit (submit 1)" in told[0]
    assert told[1:] == ["v1", False]
    assert out["resets"] == 1 and out["resumable"]
    stuck = (repo / "runs/meta/s1/stuck1.diff").read_text()
    assert "+broken" in stuck and "+scratch" in stuck


class Crashing(Meta):
    """Submits like Meta, saving the conversation each turn, then the run dies."""

    def __call__(self, root, message, session, on_submit, read_task, max_submits, **more):
        for i, files in enumerate(self.steps):
            for path, text in files.items():
                (root / "harness" / path).write_text(text)
            more["on_reasoning"](i + 1, f"thought {i + 1}", 7)
            on_submit(f"note {i + 1}")
            more["on_reasoning"](i + 2, None, None)
            more["on_turn"]([{"role": "user", "content": message}, {"role": "tool", "content": f"result {i + 1}"}])
        (root / "harness/prompt.md").write_text("half done")
        raise RuntimeError("HTTP 402: out of credits")


def test_a_crashed_session_resumes_where_it_stopped(repo, book):
    evals = Evals({"v1": (summary(success=0.6), summary())}, runs=repo / "runs")
    with pytest.raises(RuntimeError, match="402"):
        session(repo, evals, Crashing({"prompt.md": "v1"}), book)
    assert not worktree_dir(repo, "s1").exists()  # cleaned up even though it crashed
    reasoning = [json.loads(line) for line in
                 (repo / "runs/meta/s1/reasoning.jsonl").read_text().splitlines()]
    assert reasoning == [{"submit": 1, "turn": 1, "tokens": 7, "reasoning": "thought 1"},
                         {"submit": 2, "turn": 2, "tokens": None, "reasoning": None}]

    meta = Meta({"prompt.md": "v2"})
    out = session(repo, evals, meta, book, n=3, resume=True)
    # the conversation continues: saved messages + a note, the unsubmitted edit is back in the tree
    assert meta.more["messages"][-2]["content"] == "result 1"
    assert "resumes here" in meta.more["messages"][-1]["content"]
    assert meta.more["edited"] is True
    assert out["submits"] == 2 and out["outcomes"] == ["new_best", "not_best"]
    assert out["best"]["submit"] == 1  # best found before the crash still counts
    assert [c[1] for c in evals.calls][-2:] in (["s1-submit2-train", "s1-submit2-gate"],
                                                ["s1-submit2-gate", "s1-submit2-train"])
    assert [c[2][0] for c in evals.calls].count("baseline") == 2  # no new baseline on resume
    log = Repo(repo).git("log", "--format=%s", "main..meta/s1").splitlines()
    assert log[0].startswith("meta s1 submit 2") and not any("unsubmitted" in m for m in log)


def test_resume_needs_a_saved_session(repo, book):
    with pytest.raises(RuntimeError, match="can't be resumed"):
        session(repo, Evals(), Meta(), book, resume=True)


def test_lost_names_an_eval_with_too_many_tasks_gone():
    def report(excluded, crashed, tasks=30):
        return {"run_id": "r", "summary": {"tasks": tasks, "excluded": excluded,
                                           "crashed": crashed, "statuses": {}}}
    assert lost(report(5, 2)) is None  # 7/30 is under a quarter
    assert "8 of 30" in lost(report(6, 2))
    assert lost(report(0, 0, tasks=0)) is None


def test_no_new_best_in_patience_submits_ends_the_session(repo, book):
    evals = Evals({"v1": (summary(success=0.8), summary())})
    steps = [{"prompt.md": "v1"}] + [{"prompt.md": f"meh{i}"} for i in range(PATIENCE + 2)]
    out = session(repo, evals, Meta(*steps), book, n=len(steps))
    assert out["submits"] == 1 + PATIENCE and out["meta_status"] == "stopped"
    assert out["stop_reason"] == f"no new best in the last {PATIENCE} submits"
    assert not out["resumable"]


def test_a_submit_that_changed_nothing_does_not_count_toward_patience(repo, book):
    evals = Evals({"v1": (summary(success=0.8), summary())})
    steps = [{"prompt.md": "v1"}, {"prompt.md": "meh0"}, {}] + [
        {"prompt.md": f"meh{i}"} for i in range(1, PATIENCE + 1)]
    out = session(repo, evals, Meta(*steps), book, n=len(steps))
    assert out["outcomes"][2] == "no_change"
    assert out["submits"] == 2 + PATIENCE and out["meta_status"] == "stopped"


def test_low_credits_pause_before_the_eval_and_the_session_resumes(repo, book):
    left = iter([30.0, 30.0, 1.5])  # start, submit 1, submit 2
    evals = Evals({"v1": (summary(success=0.6), summary())}, runs=repo / "runs")

    class Saving(Meta):
        def __call__(self, root, message, session, on_submit, read_task, max_submits, **more):
            more["on_turn"]([{"role": "user", "content": message}])
            return super().__call__(root, message, session, on_submit, read_task, max_submits, **more)

    out = session(repo, evals, Saving({"prompt.md": "v1"}, {"prompt.md": "v2"}), book,
                  credits=lambda: next(left))
    assert out["meta_status"] == "paused" and "$1.50" in out["meta_error"] and out["resumable"]
    assert out["submits"] == 1 and len(evals.calls) == 4  # submit 2 was never played

    meta = Meta({})  # nothing new to write: submit 2's files come back from the pause
    out = session(repo, evals, meta, book, resume=True)
    assert meta.more["edited"] is True
    with pytest.raises(RuntimeError, match="credits"):
        session(repo, evals, Meta(), book, name="s2", credits=lambda: 1.99)


def test_an_eval_that_lost_most_tasks_pauses_the_session(repo, book):
    broken = dict(summary(), tasks=30, excluded=20, statuses={"infra_error": 20})
    evals = Evals({"v1": (broken, summary())})
    out = session(repo, evals, Meta({"prompt.md": "v1"}), book)
    assert out["meta_status"] == "paused" and "20 of 30" in out["meta_error"]
    assert out["submits"] == 0


def bypassed_eval(n, tasks, why="sim action dictated by the harness: get_recipe table"):
    results = [{"id": f"t{i}", "report": {"grade": {
        "status": "bypassed" if i < n else "done",
        "error": f'{why}; "table" appears in message 0 (system); the harness may not ...'
        if i < n else None}}} for i in range(tasks)]
    statuses = {"bypassed": n, "done": tasks - n} if n < tasks else {"bypassed": n}
    return dict(summary(success=0.1), tasks=tasks, statuses=statuses), results


def test_a_mostly_bypassed_submit_pauses_the_session_and_names_the_reason(repo, book):
    """s44 submit 1: 44 of 49 runs bypassed on `table`/`log`, a rule false positive."""
    (train, results), (gate, gate_results) = bypassed_eval(25, 30), bypassed_eval(19, 19)
    evals = Evals({"v1": (train, gate, results, gate_results)})
    out = session(repo, evals, Meta({"prompt.md": "v1"}), book)
    assert out["meta_status"] == "paused" and out["resumable"] and out["submits"] == 0
    assert out["meta_error"].startswith("44 of 49 runs bypassed")
    assert 'get_recipe table; "table" appears in message 0 (system) ×44' in out["meta_error"]


def test_bypass_problem_counts_train_and_gate_together():
    """s41 submit 1: 36 of 49 is over 70% though neither eval alone decides it."""
    reports = [{"summary": s, "results": r} for s, r in (bypassed_eval(22, 30), bypassed_eval(14, 19))]
    assert bypass_problem(reports).startswith("36 of 49")
    assert bypass_problem([{"summary": bypassed_eval(21, 30)[0], "results": []}]) is None  # exactly 70%


def test_the_meta_agents_own_not_chosen_bypasses_go_back_to_it_and_dont_pause():
    """s48, s50: qwen's code called get_recipe itself; every run "not chosen". Its mistake to fix."""
    why = "sim action not chosen by the Task Runner: get_recipe glowstone"
    reports = [{"summary": s, "results": r}
               for s, r in (bypassed_eval(30, 30, why), bypassed_eval(19, 19, why))]
    assert bypass_problem(reports) is None


def test_a_baseline_with_a_bypassed_run_stops_the_session_before_the_meta_agent(repo, book):
    """s40's baseline had one bypassed run (`craft 4`): the bare harness can't, so it's our bug."""
    base = dict(summary(), tasks=30, statuses={"done": 29, "bypassed": 1})
    evals = Evals({"play": (base, summary())})
    meta = Meta({"prompt.md": "v1"})
    with pytest.raises(RuntimeError, match="baseline unusable.*bypassed"):
        session(repo, evals, meta, book)
    assert not hasattr(meta, "root")  # the Meta Agent never started


def test_no_progress_after_three_submits_ends_the_session(repo, book):
    """s45–s47: train success stayed 0.1–0.33 against a 0.17 baseline, submit after submit."""
    evals = Evals({f"v{i}": (summary(success=0.6), summary()) for i in range(1, 6)})
    out = session(repo, evals, Meta(*[{"prompt.md": f"v{i}"} for i in range(1, 6)]), book, n=5)
    assert out["submits"] == PROGRESS_SUBMITS and out["meta_status"] == "stopped"
    assert out["stop_reason"].startswith("no progress") and not out["resumable"]


def test_no_progress_ignores_unchanged_submits_and_clears_once_a_submit_gains_enough():
    base = {"success": 0.17}
    sub = lambda s, outcome="not_best": {"outcome": outcome, "train": {"success": s}}  # noqa: E731
    assert no_progress(base, [sub(0.3), sub(0.2), sub(None, "no_change")]) is None
    assert no_progress(base, [sub(0.3), sub(0.2), sub(None, "rejected_check")])
    assert no_progress(base, [sub(0.13), sub(0.6), sub(0.33)]) is None  # s44: 0.6 at submit 2
    assert no_progress({"success": None}, [sub(0.0)] * 3)


def test_progress_has_one_line_per_submit_with_held_back_numbers(repo, book):
    evals = Evals({"v1": (summary(success=0.6, eff=0.5, invalid=3), summary(success=0.55))})
    session(repo, evals, Meta({"prompt.md": "v1"}, {}), book)
    lines = (repo / "runs/meta/s1/progress.md").read_text().splitlines()
    rows = [line for line in lines if line.startswith("| ") and not line.startswith(("| submit", "| ---"))]
    assert rows[0].startswith("| 0 |") and "baseline" in rows[0]
    assert rows[1].startswith("| 1 |") and "| new_best | 0.6 / 0.5 / 3 | 0.55 / 0.7 / 6.0 |" in rows[1]
    assert "| note 1 |" in rows[1]
    assert rows[2].startswith("| 2 |") and "no_change" in rows[2]
    assert "ended: done" in rows[-1] and "best is submit 1" in rows[-1]
