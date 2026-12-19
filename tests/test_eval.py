import json
import threading

from frozen.llm.client import Completion
from frozen.runner.eval import harness_hash, infra_ids, run_eval, summarize, world_hash
from inprocess import InProcess
from frozen.tasks.tasks import load, load_pool


def result(id_, tags, success=True, status="done", efficiency=0.5, invalid=0, waste=0,
           excluded=False, ratio=1.0, repeats=0, checks=0):
    grade = {"success": success, "status": status,
             "action_efficiency": efficiency if success else None,
             "lookup_ratio": ratio if success else None, "repeat_lookups": repeats,
             "inventory_checks": checks,
             "invalid_actions": invalid, "waste": waste, "excluded": excluded}
    return {"id": id_, "tags": tags, "report": {"grade": grade, "log": []}}


def test_summary_scores_only_graded_non_excluded_tasks():
    s = summarize([
        result("a", ["band:5-9", "smelt"], efficiency=1.0, invalid=2, waste=1, ratio=1.5,
               repeats=1, checks=2),
        result("b", ["band:5-9"], success=False, status="step_cap", invalid=4, waste=3,
               repeats=3, checks=4),
        result("c", ["smelt"], success=False, status="infra_error", excluded=True),
        {"id": "d", "tags": ["smelt"], "crash": "SolverError: stuck"},
    ])
    assert (s["tasks"], s["scored"], s["excluded"], s["crashed"]) == (4, 2, 1, 1)
    assert s["success_rate"] == 0.5
    assert s["mean_action_efficiency"] == 1.0   # successes only
    assert s["mean_lookup_ratio"] == 1.5        # successes only
    assert s["mean_repeat_lookups"] == 2.0 and s["mean_inventory_checks"] == 3.0
    assert s["mean_invalid_actions"] == 3.0     # excluded infra run doesn't count
    assert s["mean_waste"] == 2.0
    assert s["statuses"] == {"done": 1, "step_cap": 1, "infra_error": 1}
    assert s["by_tag"] == {"band:5-9": {"n": 2, "success_rate": 0.5},
                           "smelt": {"n": 1, "success_rate": 1.0}}


def with_usage(r, calls, tokens, cuts, cost, texts=0):
    r["report"]["usage"] = {"model_calls": calls, "reasoning_tokens": tokens, "cut_offs": cuts,
                            "text_replies": texts, "cost": cost}
    return r


def test_summary_thinking_numbers_count_scored_runs_but_cost_counts_every_run():
    s = summarize([with_usage(result("a", []), 10, 15000, 0, 0.01),
                   with_usage(result("b", [], success=False, status="unparseable"), 30, 85000, 2, 0.03, 1),
                   with_usage(result("c", [], success=False, status="infra_error", excluded=True),
                              5, 9000, 0, 0.005)])
    assert (s["model_calls"], s["reasoning_per_call"], s["cut_offs"], s["text_replies"]) == (40, 2500, 2, 1)
    assert s["cost"] == 0.045


def test_summary_of_runs_recorded_before_usage_has_no_thinking_numbers():
    s = summarize([result("a", [])])
    assert s["model_calls"] is s["reasoning_per_call"] is s["cut_offs"] is s["cost"] is None


def test_summary_with_nothing_scored_has_no_rates():
    s = summarize([result("c", [], success=False, status="infra_error", excluded=True)])
    assert s["scored"] == 0
    assert s["success_rate"] is s["mean_action_efficiency"] is s["mean_invalid_actions"] is None
    assert s["mean_lookup_ratio"] is None


def test_infra_ids_are_the_tasks_that_ended_as_infra_errors():
    def r(task_id, status):
        return {"id": task_id, "report": {"grade": {"status": status}}}
    results = [r("a", "done"), r("b", "infra_error"), {"id": "c", "crash": "boom"},
               r("d", "infra_error")]
    assert infra_ids(results) == ["b", "d"]


def test_infra_errors_are_played_once_more_and_the_second_result_counts(tmp_path, monkeypatch):
    """The real eval runner (three train tasks, to keep it quick), only the HTTP client faked:
    every first call fails as infra, every later one says done."""
    specs = load("train")[:3]
    monkeypatch.setattr("frozen.runner.eval.load", lambda bucket: specs)
    class Client:
        def __init__(self):
            self.calls, self.lock = 0, threading.Lock()

        def check_supported(self, params):
            pass

        def __call__(self, messages, **params):
            with self.lock:
                self.calls += 1
                first_pass = self.calls <= n
            if first_pass:
                return Completion(error="HTTP 502: busy", error_kind="infra")
            done = {"id": "d", "type": "function", "function": {"name": "done", "arguments": "{}"}}
            return Completion(tool_calls=(done,), finish_reason="tool_calls")

    n = len(specs)
    out = run_eval("train", InProcess(), client=Client(), out_dir=tmp_path, run_id="r")
    assert sorted(out["rerun"]) == sorted(s.id for s in specs)
    assert out["summary"]["excluded"] == 0 and out["summary"]["statuses"] == {"done": n}
    assert json.loads((tmp_path / "r" / "train.json").read_text())["rerun"] == out["rerun"]


def test_pool_tasks_played_by_a_harness_elsewhere_are_recorded_as_such(tmp_path):
    """Generating training data (ADR-0023): the pool's tasks, and the hash of the harness that
    played them, not of the repo's own `harness/`."""
    pool = load_pool()[:2]
    harness = tmp_path / "gen" / "harness"
    harness.mkdir(parents=True)
    (harness / "prompt.md").write_text("source harness")

    class Client:
        def check_supported(self, params):
            pass

        def __call__(self, messages, **params):
            done = {"id": "d", "type": "function", "function": {"name": "done", "arguments": "{}"}}
            return Completion(tool_calls=(done,), finish_reason="tool_calls")

    out = run_eval("pool", InProcess(), client=Client(), out_dir=tmp_path, run_id="g",
                   specs=pool, harness_dir=harness)
    assert [r["id"] for r in out["results"]] == [s.id for s in pool]
    assert out["bucket"] == "pool" and out["harness_hash"] == harness_hash(harness)
    assert out["harness_hash"] != harness_hash()
    assert (tmp_path / "g" / "pool.json").exists()


def test_world_hash_follows_what_scores_a_run_and_ignores_the_rest_of_the_runner(tmp_path):
    for d in ("sim", "runner"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "x.py").write_text("v1")
    (tmp_path / "sim" / "__pycache__").mkdir()
    before = world_hash(tmp_path)
    (tmp_path / "runner" / "x.py").write_text("v2")
    (tmp_path / "sim" / "__pycache__" / "x.pyc").write_text("junk")
    assert world_hash(tmp_path) == before
    (tmp_path / "sim" / "x.py").write_text("v2")
    assert world_hash(tmp_path) != before
    before = world_hash(tmp_path)  # the bypass rules live in the episode runner: s44 reused a
    (tmp_path / "runner" / "episode.py").write_text("v2")  # baseline from before its rule
    assert world_hash(tmp_path) != before


def test_a_variant_world_plays_its_own_names_and_drops_tasks_it_breaks(tmp_path, monkeypatch):
    """ADR-0018: the real eval runner in a changed world, only the HTTP client faked. In
    `renamed` the sim answers in the world's names; a task out of the step band is dropped, not
    played; and each run keeps its own world hash."""
    from frozen.data.worlds import world

    from frozen.tasks.tasks import TaskSpec

    glowstone = next(s for s in load() if s.id == "glowstone")
    specs = [glowstone, TaskSpec("short", "stick", "train")]  # 3 steps from nothing: dropped
    monkeypatch.setattr("frozen.runner.eval.load", lambda bucket: specs)
    log_word = world("renamed").translate("oak_log")

    class Client:
        def check_supported(self, params):
            pass

        def __call__(self, messages, **params):
            first = not any(m["role"] == "tool" for m in messages)
            call = ({"name": "gather", "arguments": json.dumps({"resource": log_word})} if first
                    else {"name": "done", "arguments": "{}"})
            return Completion(tool_calls=({"id": "c", "type": "function", "function": call},),
                              finish_reason="tool_calls")

    ren = run_eval("train", InProcess(), client=Client(), out_dir=tmp_path, run_id="r",
                   world="renamed")
    assert ren["world"] == "renamed" and list(ren["dropped"]) == ["short"]
    assert ren["world_hash"] == world_hash(name="renamed") != world_hash()
    first = ren["results"][0]["report"]["log"][0]
    assert first["ok"] and log_word in first["message"]

    chg = run_eval("train", InProcess(), client=Client(), out_dir=tmp_path, run_id="c",
                   world="changed")
    assert [r["id"] for r in chg["results"]] == ["glowstone"]
    assert list(chg["dropped"]) == ["short"]
    assert json.loads((tmp_path / "c" / "train.json").read_text())["world"] == "changed"
