"""One improvement iteration in a throwaway git repo, with fake evals and a fake Meta Agent."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from frozen.data.recipes import RecipeBook
from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER
from frozen.runner.eval import harness_hash
from frozen.runner.improve import Repo, find_run, improve_once, is_perfect, render_history


def summary(success=1.0, eff=0.70, invalid=6.0):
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
    """Fake evaluator: baseline numbers until the harness changes, then the candidate's."""

    def __init__(self, root, cand_train, cand_gate=None):
        self.root, self.cand = root, {"train": cand_train, "gate": cand_gate or summary()}
        self.base = harness_hash(root / "harness")
        self.calls = []

    def __call__(self, bucket, run_id, session, tags):
        self.calls.append((bucket, run_id, tuple(tags)))
        changed = harness_hash(self.root / "harness") != self.base
        return {"run_id": run_id, "bucket": bucket, "model": "qwen/qwen3.7-flash",
                "provider": "alibaba", "summary": self.cand[bucket] if changed else summary(), "results": []}


def meta_writes(root, files, note="Fewer inventory checks; torch, lantern; invalid down."):
    def meta(message, session):
        meta.message, meta.session = message, session
        for path, text in files.items():
            (root / "harness" / path).parent.mkdir(parents=True, exist_ok=True)
            (root / "harness" / path).write_text(text)
        return SimpleNamespace(status="submitted", note=note, turns=3, error=None)
    return meta


def loads_ok(root):
    return []


def run_once(repo, evals, meta, book, load_check=loads_ok):
    return improve_once("s1", root=repo, runs=repo / "runs", evaluate=evals, load_check=load_check,
                        meta=meta, book=book)


def test_accepted_change_is_committed_on_the_session_branch(repo, book):
    evals = Evals(repo, summary(eff=0.80))
    meta = meta_writes(repo, {"prompt.md": "play better", "lessons.md": "fuel first"})
    rec = run_once(repo, evals, meta, book)
    assert rec["outcome"] == "accepted" and rec["commit"]
    r = Repo(repo)
    assert r.branch() == "main" and r.changed() == []  # back where it started
    assert "meta s1 it1: Fewer inventory checks" in r.git("log", "-1", "--format=%B", "meta/s1")
    assert (repo / "harness/prompt.md").read_text() == "play"  # main keeps the bare harness
    kinds = [(c[0], c[2][0]) for c in evals.calls]  # train and gate run together: order varies
    assert sorted(kinds[:2]) == [("gate", "baseline"), ("train", "baseline")]  # baselines first
    assert sorted(kinds[2:]) == [("gate", "candidate"), ("train", "candidate")]
    assert meta.session == "meta-s1-it1"
    assert "No earlier attempts" in meta.message and "## Digest" in meta.message
    history = (repo / "runs/meta/s1/history.jsonl").read_text().splitlines()
    assert json.loads(history[0])["outcome"] == "accepted"
    assert "+fuel first" in (repo / "runs/meta/s1/it1.diff").read_text()


def test_not_better_on_train_is_reverted_including_new_files(repo, book):
    rec = run_once(repo, Evals(repo, summary(eff=0.72)),
                   meta_writes(repo, {"prompt.md": "meh", "new.md": "x"}), book)
    assert rec["outcome"] == "rejected_train"
    assert rec["reasons"] == ["no metric improved by more than its margin"]
    assert (repo / "harness/prompt.md").read_text() == "play"
    assert not (repo / "harness/new.md").exists()
    assert "gate" not in rec["runs"]  # the candidate never reached the gate


def test_worse_on_gate_is_reverted_and_the_history_hides_why(repo, book):
    evals = Evals(repo, summary(eff=0.80), cand_gate=summary(eff=0.60))
    rec = run_once(repo, evals, meta_writes(repo, {"prompt.md": "overfit"}), book)
    assert rec["outcome"] == "rejected_gate" and rec["gate_reasons_private"]
    assert (repo / "harness/prompt.md").read_text() == "play"
    text = render_history([rec])
    assert "held-back" in text and "0.6" not in text and "gate" not in text.lower().replace(
        "held-back", "")


def test_static_problem_fails_the_check_before_any_candidate_eval(repo, book):
    evals = Evals(repo, summary(eff=0.80))
    rec = run_once(repo, evals, meta_writes(repo, {"tools.py": "import frozen.sim.sim\n"}), book)
    assert rec["outcome"] == "rejected_check"
    assert rec["reasons"] == ["harness/tools.py:1: imports frozen.sim.sim"]
    assert all("baseline" in c[2] for c in evals.calls)
    assert not (repo / "harness/tools.py").exists()


def test_a_harness_that_does_not_load_fails_the_check(repo, book):
    evals = Evals(repo, summary(eff=0.80))
    rec = run_once(repo, evals, meta_writes(repo, {"prompt.md": "x"}), book,
                   load_check=lambda root: ["the harness does not load: boom"])
    assert rec["outcome"] == "rejected_check"
    assert rec["reasons"] == ["the harness does not load: boom"]
    assert all("baseline" in c[2] for c in evals.calls)


def test_unparseable_data_file_fails_the_check(repo, book):
    rec = run_once(repo, Evals(repo, summary(eff=0.80)),
                   meta_writes(repo, {"tools.json": "[1,"}), book)
    assert rec["outcome"] == "rejected_check"
    assert rec["reasons"][0].startswith("harness/tools.json: does not parse")


def test_no_submit_discards_the_edits(repo, book):
    def meta(message, session):
        (repo / "harness/prompt.md").write_text("half done")
        return SimpleNamespace(status="no_submit", note=None, turns=50, error=None)
    rec = run_once(repo, Evals(repo, summary()), meta, book)
    assert rec["outcome"] == "no_submit" and (repo / "harness/prompt.md").read_text() == "play"


def test_second_iteration_sees_the_first_and_reuses_cached_baselines(repo, book):
    meta1 = meta_writes(repo, {"prompt.md": "nope"}, note="first idea")
    run_once(repo, Evals(repo, summary(eff=0.70)), meta1, book)
    # cache the current harness's runs, as eval.py would write them
    version = harness_hash(repo / "harness")
    for bucket in ("train", "gate"):
        path = repo / "runs" / f"cached-{bucket}" / f"{bucket}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"run_id": f"cached-{bucket}", "bucket": bucket, "harness_hash": version,
                                    "model": TASK_RUNNER_MODEL, "provider": TASK_RUNNER_PROVIDER,
                                    "summary": summary(),
                                    "results": []}))
    evals = Evals(repo, summary(eff=0.70))
    meta2 = meta_writes(repo, {"prompt.md": "nope again"}, note="second idea")
    rec = run_once(repo, evals, meta2, book)
    assert rec["iteration"] == 2 and rec["runs"]["baseline_train"] == "cached-train"
    assert sorted(c[0] for c in evals.calls) == ["gate", "train"]  # only the candidate's evals
    assert "### Attempt 1 · reverted: not better on the training tasks" in meta2.message
    assert "note: first idea" in meta2.message


def test_new_session_starts_from_base_not_the_current_branch(repo, book):
    run_once(repo, Evals(repo, summary(eff=0.80)), meta_writes(repo, {"prompt.md": "v1"}), book)
    git(repo, "checkout", "-q", "meta/s1")  # sitting on the first session's branch
    rec = improve_once("s2", root=repo, runs=repo / "runs", evaluate=Evals(repo, summary()),
                       load_check=loads_ok, meta=meta_writes(repo, {}), book=book)
    assert rec["outcome"] == "no_change"
    assert Repo(repo).branch() == "meta/s1"
    assert Repo(repo).git("rev-parse", "meta/s2") == Repo(repo).git("rev-parse", "main")


def test_dirty_working_tree_is_refused(repo, book):
    (repo / "notes.txt").write_text("wip")
    with pytest.raises(RuntimeError, match="not clean"):
        run_once(repo, Evals(repo, summary()), meta_writes(repo, {}), book)


def test_find_run_matches_harness_content_model_and_provider(tmp_path):
    q = "qwen/qwen3.7-flash"
    for run_id, version, model, provider in [("a", "h1", q, "alibaba"), ("b", "h1", "other", "alibaba"),
                                             ("c", "h2", q, "alibaba"), ("d", "h1", q, "together"),
                                             ("e", "h1", q, None)]:  # e: from before the pin
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / "train.json").write_text(json.dumps(
            {"run_id": run_id, "harness_hash": version, "model": model, "provider": provider}))
    assert find_run("train", "h1", tmp_path, q, "alibaba")["run_id"] == "a"
    assert find_run("train", "h1", tmp_path, q, "together")["run_id"] == "d"
    assert find_run("train", "h3", tmp_path) is None


def test_history_shows_reasons_for_check_and_train_only():
    recs = [{"iteration": 1, "outcome": "rejected_check", "note": "n1", "changed": ["harness/a.py"],
             "reasons": ["harness/a.py:1: imports frozen"]},
            {"iteration": 2, "outcome": "accepted", "note": "n2", "changed": ["harness/prompt.md"],
             "reasons": ["action_efficiency better: 0.8 vs 0.7"],
             "train_before": {"success": 1.0}, "train_after": {"success": 1.0}}]
    text = render_history(recs)
    assert "why: harness/a.py:1: imports frozen" in text
    assert "### Attempt 2 · KEPT" in text and "training: success 1.0 → 1.0" in text
    assert "why: action_efficiency" not in text


def test_is_perfect_looks_at_the_harness_the_iteration_leaves_behind():
    perfect = {"success": 1.0, "action_efficiency": 1.0, "invalid": 0}
    flawed = {"success": 1.0, "action_efficiency": 0.95, "invalid": 0}
    assert is_perfect({"outcome": "accepted", "train_before": flawed, "train_after": perfect})
    # a reverted candidate's numbers don't count: the harness is still the old one
    assert not is_perfect({"outcome": "rejected_gate", "train_before": flawed, "train_after": perfect})
    assert is_perfect({"outcome": "no_change", "train_before": perfect})
    assert not is_perfect({"outcome": "accepted", "train_before": perfect,
                           "train_after": {**perfect, "invalid": 0.03}})
    assert not is_perfect({"outcome": "runner_error"})  # crashed before any baseline
    assert not is_perfect({"outcome": "no_change", "train_before": {**perfect, "action_efficiency": None}})
