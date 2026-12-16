"""Final pick from repeated evals: the pure ranking, then one session through a real git repo."""

import json
import subprocess

from frozen.runner.finalize import finalize_session, mean, pick, shortlist


def m(success, eff=0.7, invalid=5.0):
    return {"success": success, "action_efficiency": eff, "invalid": invalid}


def submit(k, train, gate, commit="c"):
    return {"submit": k, "commit": commit, "train": train, "gate_private": gate}


def test_shortlist_orders_by_train_then_held_back_then_efficiency_and_skips_unscored():
    history = [
        submit(1, m(0.833, eff=0.654), m(0.684)),
        {"submit": 2, "train": None, "gate_private": None},  # rejected_check
        submit(3, m(0.4), m(0.316)),
        submit(5, m(0.833, eff=0.705), m(0.684)),
        submit(6, m(0.833, eff=0.695), m(0.842)),
        submit(8, m(0.767), m(0.842)),
    ]
    assert [h["submit"] for h in shortlist(history, 3)] == [6, 5, 1]


def test_no_success_counts_as_zero_efficiency_in_the_ranking():
    history = [submit(1, m(0.0, eff=None), m(0.0)), submit(2, m(0.0, eff=0.1), m(0.0))]
    assert [h["submit"] for h in shortlist(history)] == [2, 1]


def test_mean_skips_runs_without_efficiency():
    assert mean([m(1.0, eff=0.8), m(0.0, eff=None), m(0.5, eff=0.6)]) == \
        {"success": 0.5, "action_efficiency": 0.7, "invalid": 5.0}
    assert mean([m(0.0, eff=None)])["action_efficiency"] is None


def test_pick_uses_means_and_keeps_the_shortlist_order_on_a_tie():
    a = {"submit": 6, "train_mean": m(0.8), "gate_mean": m(0.8)}
    b = {"submit": 5, "train_mean": m(0.8), "gate_mean": m(0.8)}
    c = {"submit": 1, "train_mean": m(0.9), "gate_mean": m(0.5)}
    assert pick([a, b, c])["submit"] == 1
    assert pick([a, b])["submit"] == 6


# --- one session through a real repo -----------------------------------------------------

def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()


def summary(success):
    return {"tasks": 1, "excluded": 0, "crashed": 0, "success_rate": success,
            "mean_action_efficiency": 0.7, "mean_invalid_actions": 5.0, "statuses": {"done": 1}}


def test_a_session_replays_its_shortlist_on_each_submits_harness_and_scores_the_pick(tmp_path):
    root = tmp_path / "repo"
    (root / "harness").mkdir(parents=True)
    (root / ".gitignore").write_text("runs/\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    commits = {}
    for name, files in [("lucky", {"prompt.md": "lucky", "extra.py": "x"}),
                        ("steady", {"prompt.md": "steady"}),
                        ("weak", {"prompt.md": "weak"})]:
        for f in (root / "harness").iterdir():
            f.unlink()
        for f, text in files.items():
            (root / "harness" / f).write_text(text)
        git(root, "add", "-A")
        git(root, "commit", "-qm", name)
        commits[name] = git(root, "rev-parse", "--short", "HEAD")

    runs = root / "runs"
    (runs / "meta" / "s1").mkdir(parents=True)
    history = [submit(1, m(0.9), m(0.9), commits["lucky"]),   # top on its one run
               submit(2, m(0.8), m(0.8), commits["steady"]),
               submit(3, m(0.1), m(0.1), commits["weak"])]
    (runs / "meta" / "s1" / "history.jsonl").write_text(
        "\n".join(json.dumps(h) for h in history))

    played = []
    true_success = {"lucky": 0.6, "steady": 0.8}  # replays show lucky was luck

    def evaluate(work, bucket, run_id, session, tags):
        harness = tuple(sorted(p.name for p in (work / "harness").iterdir()))
        prompt = (work / "harness" / "prompt.md").read_text()
        played.append((run_id, prompt, harness))
        report = {"run_id": run_id, "summary": summary(true_success[prompt])}
        (runs / run_id).mkdir(parents=True)
        (runs / run_id / f"{bucket}.json").write_text(json.dumps(report))
        return report

    final = finalize_session("s1", root, runs, k=2, reps=2, evaluate=evaluate)

    assert final["pick"] == 2 and final["pick_commit"] == commits["steady"]
    assert [c["submit"] for c in final["candidates"]] == [1, 2]
    assert final["candidates"][0]["train_mean"]["success"] == 0.6
    assert final["held_out_mean"]["success"] == 0.8
    assert len(played) == 2 * 2 * 2 + 2  # 2 candidates × 2 reps × (train, gate) + 2 held_out
    # each candidate played exactly its own harness: lucky's extra.py is gone for steady
    assert {h for _, p, h in played if p == "steady"} == {("prompt.md",)}
    assert {h for _, p, h in played if p == "lucky"} == {("extra.py", "prompt.md")}
    assert json.loads((runs / "meta" / "s1" / "final.json").read_text())["pick"] == 2
    assert not (tmp_path / "repo-sessions" / "s1-final").exists()

    played.clear()  # a second finalize reuses every report already in runs/
    assert finalize_session("s1", root, runs, k=2, reps=2, evaluate=evaluate)["pick"] == 2
    assert played == []
