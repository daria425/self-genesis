from frozen.runner.eval import summarize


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


def test_summary_with_nothing_scored_has_no_rates():
    s = summarize([result("c", [], success=False, status="infra_error", excluded=True)])
    assert s["scored"] == 0
    assert s["success_rate"] is s["mean_action_efficiency"] is s["mean_invalid_actions"] is None
    assert s["mean_lookup_ratio"] is None
