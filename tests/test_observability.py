from observability.collect import (cleanup_reasons, episode_detail, parse_log, parse_progress,
                                   pod_id, session_state, session_summary, _bytes)

PROGRESS = """# Session s52

| submit | at (UTC) | outcome | train success / eff / invalid | held-back success / eff / invalid | note |
| --- | --- | --- | --- | --- | --- |
| 0 | 21:51 | baseline | 0.267 / 0.736 / 12.867 | 0.158 / 0.429 / 15.526 |  |
| 1 | 21:52 | new_best | 0.967 / 0.671 / 5.2 | – | Rewrote prompt.md |
| 2 | 22:21 | not_best | 0.9 / 0.692 / 6.6 | 0.947 / 0.742 / 9.789 | Shortened |
| 3 | 22:45 | new_best | 0.967 / 0.69 / 8.067 | 0.947 / 0.656 / 10.368 | Restored |
| | 23:45 | paused: 43 of 49 runs bypassed | | | |
"""


def test_progress_rows_events_and_missing_metrics():
    p = parse_progress(PROGRESS)
    assert [r["submit"] for r in p["rows"]] == [0, 1, 2, 3]
    assert p["rows"][1]["held_back"] is None          # "–": gate skipped
    assert p["rows"][3]["train"] == {"success": 0.967, "action_efficiency": 0.69, "invalid": 8.067}
    assert p["events"] == [{"at": "23:45", "text": "paused: 43 of 49 runs bypassed"}]


def test_summary_best_is_the_last_new_best():
    s = session_summary("s52", parse_progress(PROGRESS), running=False)
    assert s["best"]["submit"] == 3 and s["submits"] == 3 and s["state"] == "paused"
    assert s["baseline"]["train"]["success"] == 0.267


def test_state_running_wins_and_no_closing_event_is_died():
    p = parse_progress(PROGRESS)
    assert session_state(p, running=True) == "running"
    assert session_state({"rows": [], "events": []}, running=False) == "died"
    # resumed after a pause, then the process vanished: died, not paused
    resumed = {"rows": [], "events": [{"at": "1", "text": "paused: x"}, {"at": "2", "text": "resumed"}]}
    assert session_state(resumed, running=False) == "died"
    # "out of turns" doesn't close a session
    reset = {"rows": [], "events": [{"at": "1", "text": "out of turns: reset to submit 2"},
                                    {"at": "2", "text": "ended: done; best is submit 6"}]}
    assert session_state(reset, running=False) == "ended"


LOG = """session s55: worktree /x
meta agent write_file(prompt.md) -> wrote
meta agent submit 1 after 5 turns
eval train (s55-submit1-train)
eval gate (s55-submit1-gate)
eval s55-submit1-gate: 19 gate tasks, model m on self, 19 workers
eval s55-submit1-train: 30 train tasks, model m on self, 30 workers
episode a: status=done success=True steps=8/5
episode b: status=unparseable success=False steps=3/9
meta agent read_file(prompt.md) -> x
meta agent submit 2 after 3 turns
eval train (s55-submit2-train)
eval s55-submit2-train: 30 train tasks, model m on self, 30 workers
episode c: status=done success=True steps=8/5
""".splitlines()


def test_log_counts_only_the_current_round():
    s = parse_log(LOG)
    assert s["session"] == "s55" and s["submit"] == 2 and s["phase"] == "eval"
    assert s["evals"] == ["s55-submit2-train"]
    assert (s["episodes_done"], s["episodes_expected"], s["successes"]) == (1, 30, 1)


def test_log_after_eval_back_to_meta_agent():
    s = parse_log(LOG[:10])
    assert s["phase"] == "meta" and s["submit"] == 1 and s["episodes_done"] == 0
    assert s["last_meta"] == "read_file(prompt.md) -> x"
    first = parse_log(LOG[:9])
    assert (first["episodes_done"], first["episodes_expected"]) == (2, 49)
    assert first["statuses"] == {"done": 1, "unparseable": 1}


def test_pod_id_from_endpoint():
    assert pod_id("https://amvxhvnxdqclc3-8000.proxy.runpod.net/v1") == "amvxhvnxdqclc3"
    assert pod_id("https://openrouter.ai/api/v1") is None
    assert pod_id(None) is None


def test_cleanup_reasons():
    healthy = {"disk": {"total": 100, "used": 12}, "docker": {"reclaimable": 9e7},
               "worktrees": [{"name": "s55", "finished": False}]}
    assert cleanup_reasons(healthy) == []
    full = {"disk": {"total": 100, "used": 80}, "docker": {"reclaimable": 2e9},
            "worktrees": [{"name": "s53", "finished": True}]}
    assert len(cleanup_reasons(full)) == 3


def test_docker_sizes():
    assert _bytes("90.81MB") == 90.81e6 and _bytes("1.2GB") == 1.2e9 and _bytes("0B") == 0


def test_episode_calls_interleave_with_actions():
    result = {"id": "t", "report": {
        "log": [{"step": 1, "action": "get_recipe"}, {"step": 2, "action": "gather"}],
        "model_calls": [{"actions_before": 0}, {"actions_before": 0},   # a critic pass: 2 calls, 1 action
                        {"actions_before": 1}, {"actions_before": 2}]}}
    kinds = [(t["kind"], t.get("index", t.get("step"))) for t in episode_detail(result)["timeline"]]
    assert kinds == [("call", 0), ("call", 1), ("action", 1), ("call", 2), ("action", 2), ("call", 3)]
