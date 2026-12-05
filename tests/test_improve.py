"""One improvement session in a throwaway git repo, with fake evals and a scripted Meta Agent."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from frozen.data.recipes import RecipeBook
from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER
from frozen.runner.eval import harness_hash
from frozen.runner.improve import Repo, find_run, improve_session, meta_default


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

    def __init__(self, root, scores=None):
        self.root, self.scores, self.calls = root, scores or {}, []

    def __call__(self, bucket, run_id, session, tags):
        self.calls.append((bucket, run_id, tuple(tags)))
        text = (self.root / "harness/prompt.md").read_text()
        train, gate, *results = self.scores.get(text, (summary(), summary()))
        return {"run_id": run_id, "bucket": bucket, "model": "m", "summary":
                train if bucket == "train" else gate, "results": results[0] if results else []}


class Meta:
    """Scripted Meta Agent: each step writes files (or nothing), then submits. Keeps what
    `submit` returned, as the model would read it."""

    def __init__(self, root, *steps):
        self.root, self.steps, self.results = root, steps, []

    def __call__(self, message, session, on_submit, read_task, max_submits):
        self.message, self.session, self.read_task = message, session, read_task
        for i, files in enumerate(self.steps[:max_submits]):
            for path, text in files.items():
                (self.root / "harness" / path).parent.mkdir(parents=True, exist_ok=True)
                (self.root / "harness" / path).write_text(text)
            text, stop = on_submit(f"note {i + 1}")
            self.results.append(text)
            if stop:
                return SimpleNamespace(status="stopped", turns=i + 1, error=None)
        return SimpleNamespace(status="done", turns=len(self.steps), error=None)


def loads_ok(root):
    return []


def session(repo, evals, meta, book, n=3, name="s1", load_check=loads_ok):
    return improve_session(name, n, root=repo, runs=repo / "runs", evaluate=evals,
                           load_check=load_check, meta=meta, book=book)


def test_submits_build_on_each_other_and_best_tracks_the_strongest(repo, book):
    evals = Evals(repo, {"v1": (summary(success=0.6, eff=0.5), summary()),
                         "v2": (summary(success=0.5, eff=0.9), summary())})
    meta = Meta(repo, {"prompt.md": "v1"}, {"prompt.md": "v2", "lessons.md": "fuel"}, {})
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
                                                 "invalid_actions": invalid, "excluded": False}}}]


def test_results_compare_with_baseline_and_previous_and_read_task_follows(repo, book):
    # the baseline has no task results here (the digest of it would need full reports)
    evals = Evals(repo, {"v1": (summary(success=0.6), summary(), task(True, 0.5, 2)),
                         "v2": (summary(success=0.55), summary(), task(True, 0.8, 2))})
    meta = Meta(repo, {"prompt.md": "v1"}, {"prompt.md": "v2"})
    session(repo, evals, meta, book)
    first, second = ([" ".join(line.split()) for line in r.splitlines()] for r in meta.results)
    assert first[2] == "training baseline this" and "per task, against baseline:" in first
    assert "torch ✓ eff 0.5 invalid 2" in first
    assert second[2] == "training baseline previous (submit 1) this"
    assert second[3] == "success 0.5 0.6 0.55"
    assert "per task, against submit 1:" in second
    assert "torch ✓ → ✓ eff 0.5 → 0.8 invalid 2 → 2 ← better" in second
    # read_task looks at the latest scored harness: unknown ids list that run's tasks
    assert "torch" in meta.read_task("nope")


def test_a_failed_check_is_not_scored_but_the_files_stay(repo, book):
    evals = Evals(repo)
    meta = Meta(repo, {"tools.py": "import frozen.sim.sim\n"})
    out = session(repo, evals, meta, book, n=1)
    assert out["outcomes"] == ["rejected_check"]
    assert meta.results[0].splitlines() == [
        "Submit 1 · not scored: the harness failed the check before playing",
        "- harness/tools.py:1: imports frozen.sim.sim"]
    assert all("baseline" in c[2] for c in evals.calls)
    assert "frozen.sim" in Repo(repo).git("show", "meta/s1:harness/tools.py")


def test_a_harness_that_does_not_load_fails_the_check(repo, book):
    meta = Meta(repo, {"prompt.md": "x"})
    out = session(repo, Evals(repo), meta, book, n=1,
                  load_check=lambda root: ["the harness does not load: boom"])
    assert out["outcomes"] == ["rejected_check"] and "boom" in meta.results[0]


def test_worse_held_back_blocks_best_and_hides_the_numbers(repo, book):
    evals = Evals(repo, {"overfit": (summary(success=0.9), summary(success=0.123))})
    meta = Meta(repo, {"prompt.md": "overfit"})
    out = session(repo, evals, meta, book, n=1)
    assert out["outcomes"] == ["not_best"] and out["best"]["submit"] == 0
    # not even a hint that held-back blocked it
    assert "held-back" not in meta.results[0] and "0.123" not in meta.results[0]
    assert Repo(repo).git("rev-parse", "best/s1") == Repo(repo).git("rev-parse", "main")


def test_a_perfect_best_ends_the_session(repo, book):
    perfect = summary(success=1.0, eff=1.0, invalid=0)
    evals = Evals(repo, {"v1": (summary(success=1.0, eff=0.9, invalid=0), summary()),
                         "v2": (perfect, summary())})
    meta = Meta(repo, {"prompt.md": "v1"}, {"prompt.md": "v2"}, {"prompt.md": "v3"})
    out = session(repo, evals, meta, book)
    assert out["outcomes"] == ["new_best", "new_best"] and out["meta_status"] == "stopped"


def test_a_perfect_baseline_never_starts_the_meta_agent(repo, book):
    perfect = summary(success=1.0, eff=1.0, invalid=0)
    meta = Meta(repo, {"prompt.md": "v1"})
    out = session(repo, Evals(repo, {"play": (perfect, summary())}), meta, book)
    assert out["meta_status"] == "perfect_baseline" and meta.results == []


def test_cached_baselines_are_reused(repo, book):
    version = harness_hash(repo / "harness")
    for bucket in ("train", "gate"):
        path = repo / "runs" / f"cached-{bucket}" / f"{bucket}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"run_id": f"cached-{bucket}", "bucket": bucket,
                                    "harness_hash": version,
                                    "model": TASK_RUNNER_MODEL, "provider": TASK_RUNNER_PROVIDER,
                                    "summary": summary(), "results": []}))
    evals = Evals(repo)
    out = session(repo, evals, Meta(repo), book)
    assert evals.calls == [] and out["baseline"]["runs"] == ["cached-train", "cached-gate"]


def test_unsubmitted_edits_at_the_end_are_committed_on_the_session_branch(repo, book):
    def meta(message, session, on_submit, read_task, max_submits):
        (repo / "harness/prompt.md").write_text("half done")
        return SimpleNamespace(status="out_of_turns", turns=50, error=None)
    out = session(repo, Evals(repo), meta, book)
    assert out["submits"] == 0 and out["meta_status"] == "out_of_turns"
    r = Repo(repo)
    assert r.branch() == "main" and r.changed() == []
    assert r.git("show", "meta/s1:harness/prompt.md") == "half done"


def test_dirty_tree_and_reused_session_names_are_refused(repo, book):
    session(repo, Evals(repo), Meta(repo), book)
    with pytest.raises(RuntimeError, match="exists already"):
        session(repo, Evals(repo), Meta(repo), book)
    (repo / "notes.txt").write_text("wip")
    with pytest.raises(RuntimeError, match="not clean"):
        session(repo, Evals(repo), Meta(repo), book, name="s2")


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
    result = meta_default("digest", "meta-t", lambda note: (seen.append(note) or "scored", False), lambda task: "", 1,
                          root=repo, client=Client())
    assert result.status == "done" and seen == ["sharper"]
    assert (repo / "harness/prompt.md").read_text() == "v1"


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
