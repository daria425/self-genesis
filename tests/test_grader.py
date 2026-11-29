"""Grader on hand-built logs: no sim or solver needed, so each case is explicit."""

import json

import pytest

from frozen.grader.grader import grade, to_dict
from frozen.sim.sim import ActionResult
from frozen.solver.solver import Plan

TARGET = "stick"
# optimum: gather 1 log, craft planks, craft sticks -> 3 steps, 1 raw
PLAN = Plan(TARGET, (("gather", "oak_log"), ("craft", "oak_planks"), ("craft", "stick")), 1, 3)


def ok(step, action, *args):
    return ActionResult(step, action, args, True, f"{action} ok", {"used": {}, "made": {}})


def fail(step, action, *args, reason="missing"):
    return ActionResult(step, action, args, False, f"{action} {' '.join(args)} failed: {reason}",
                        {"reasons": [reason]})


def refused(action, *args):
    return ActionResult(0, action, args, False, f"{action} refused: step cap of 5 reached",
                        {"reasons": ["step_cap"], "step_cap": 5})


OPTIMAL_LOG = [ok(1, "gather", "oak_log"), ok(2, "craft", "oak_planks"), ok(3, "craft", "stick")]


def test_optimal_run_scores_full_efficiency_and_no_waste():
    g = grade(TARGET, OPTIMAL_LOG, {"stick": 4, "oak_planks": 2}, PLAN, "done")
    assert g.success and g.efficiency == 1.0
    assert g.waste == 0 and g.invalid_actions == 0 and g.failures == ()
    assert not g.excluded


def test_extra_gathers_and_failures_lower_efficiency_and_count_as_waste():
    log = [
        fail(1, "craft", "stick"),
        ok(2, "get_recipe", "stick"),
        ok(3, "gather", "oak_log"),
        ok(4, "gather", "oak_log"),  # one log too many
        fail(5, "gather", "diamond_ore", reason="needs_tool"),
        ok(6, "craft", "oak_planks"),
        ok(7, "craft", "stick"),
    ]
    g = grade(TARGET, log, {"stick": 4, "oak_log": 1}, PLAN, "done")
    assert g.success and g.steps == 7 and g.efficiency == pytest.approx(3 / 7)
    assert g.raw_gathered == 2 and g.waste == 1  # the failed gather isn't counted
    assert g.invalid_actions == 2
    assert g.failures == ("craft stick failed: missing", "gather diamond_ore failed: needs_tool")


def test_success_comes_from_the_inventory_not_the_log_or_status():
    # every action succeeded and the agent said done, but the sticks aren't there
    g = grade(TARGET, OPTIMAL_LOG, {"oak_planks": 2}, PLAN, "done")
    assert not g.success and g.efficiency is None


def test_failed_run_that_gathered_less_than_optimal_has_zero_waste():
    g = grade(TARGET, [fail(1, "craft", "stick")], {}, PLAN, "done")
    assert not g.success and g.raw_gathered == 0 and g.waste == 0


def test_step_cap_refusals_are_failures_but_not_invalid_actions_or_steps():
    log = [ok(i, "inventory") for i in range(1, 6)] + [refused("craft", "stick")] * 2
    g = grade(TARGET, log, {}, PLAN, "step_cap", "craft refused: step cap of 5 reached")
    assert g.steps == 5 and g.invalid_actions == 0
    assert len(g.failures) == 2 and g.status == "step_cap"
    assert g.error == "craft refused: step cap of 5 reached"


def test_unparseable_run_is_still_graded_from_what_happened():
    g = grade(TARGET, OPTIMAL_LOG[:1], {"oak_log": 1}, PLAN, "unparseable", "content was null")
    assert not g.success and g.steps == 1 and g.raw_gathered == 1
    assert g.status == "unparseable" and not g.excluded


def test_infra_error_is_graded_but_excluded():
    g = grade(TARGET, OPTIMAL_LOG[:2], {"oak_planks": 4}, PLAN, "infra_error", "502")
    assert g.excluded and not g.success


def test_to_dict_is_json_and_keeps_every_log_entry():
    log = OPTIMAL_LOG + [refused("inventory")]
    g = grade(TARGET, log, {"stick": 4}, PLAN, "done")
    out = to_dict(g, log)
    assert json.loads(json.dumps(out)) == out
    assert out["grade"]["efficiency"] == 1.0
    assert [e["step"] for e in out["log"]] == [1, 2, 3, 0]
    assert out["log"][-1]["data"]["reasons"] == ["step_cap"]
