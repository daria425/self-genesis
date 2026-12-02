"""Digest: the text the Meta Agent reads, built from a hand-made run."""

import pytest

from frozen.data.recipes import RecipeBook
from frozen.runner.digest import REASONING_CHARS, render, run_lines


def entry(step, action, *args, ok=True, message=None):
    return {"step": step, "action": action, "args": list(args), "ok": ok,
            "message": message or f"{action} ok", "data": {}}


def call(before, reasoning=None, content=None):
    return {"actions_before": before, "reasoning": reasoning, "content": content}


LOG = [entry(1, "gather", "oak_log"),
       entry(2, "craft", "stick", ok=False, message="craft stick failed: missing 2 planks"),
       entry(3, "craft", "oak_planks"),
       entry(4, "craft", "stick")]

GRADE = {"target": "stick", "success": True, "steps": 4, "action_steps": 4, "optimal_steps": 3,
         "action_efficiency": 0.75, "recipe_lookups": 0, "reference_lookups": 2,
         "lookup_ratio": 0.0, "repeat_lookups": 0, "inventory_checks": 0, "raw_gathered": 1,
         "optimal_raw": 1, "waste": 0, "invalid_actions": 1,
         "failures": ["craft stick failed: missing 2 planks"], "status": "done", "error": None,
         "excluded": False}


def result(id_="stick", grade=GRADE, log=LOG, calls=()):
    return {"id": id_, "tags": ["band:5-9"], "report": {
        "task": {"target": grade["target"], "start": {}},
        "plan": {"actions": [["gather", "oak_log"], ["craft", "oak_planks"], ["craft", "stick"]],
                 "lookups": ["oak_planks", "stick"]},
        "grade": grade, "log": log, "harness_status": grade["status"], "model_calls": list(calls)}}


RUN = {"run_id": "r1", "bucket": "train", "model": "m",
       "summary": {"tasks": 3, "success_rate": 0.5, "by_tag": {"band:5-9": {"n": 2, "success_rate": 0.5}}},
       "results": [
           result(calls=[call(0, "need wood\nfirst"), call(1, "try sticks"), call(4, "got it")]),
           result("stick_infra", {**GRADE, "success": False, "action_efficiency": None,
                                  "status": "infra_error", "error": "502 bad gateway",
                                  "excluded": True}, LOG[:1]),
           {"id": "torch", "tags": [], "crash": "SolverError: stuck"}]}


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_reasoning_sits_before_the_action_it_led_to_and_trailing_calls_come_last():
    calls = [call(0, "first"), call(2, "critic says no"), call(2, None, "plan: planks"),
             call(4, "done now")]
    lines = run_lines(LOG, calls)
    assert [line.strip()[:12] for line in lines] == [
        "» first", "1 ✓ gather o", "2 ✗ craft st", "» critic say", "said: plan: ",
        "3 ✓ craft oa", "4 ✓ craft st", "» done now"]


def test_failed_action_shows_its_reason_and_refused_actions_have_no_step():
    refused = entry(0, "craft", "stick", ok=False, message="craft refused: step cap of 5 reached")
    lines = run_lines([LOG[1], refused], [])
    assert lines[0] == "    2 ✗ craft stick → craft stick failed: missing 2 planks"
    assert lines[1] == "    - ✗ craft stick → craft refused: step cap of 5 reached"


def test_multiline_reasoning_becomes_one_line():
    assert run_lines([], [call(0, "need wood\n\n  first")]) == ["      » need wood first"]


def test_long_reasoning_keeps_only_its_end():
    long = "x" * 600 + " so craft planks"
    [line] = run_lines([], [call(0, long)])
    assert line.endswith("so craft planks") and line.startswith("      » …")
    assert len(line) == len("      » …") + REASONING_CHARS


def test_render_shows_every_task_with_plan_metrics_and_run(book):
    text = render(RUN, book)
    assert text.startswith("# Eval run r1 · train · model m")
    assert "- success_rate: 0.5" in text and "band:5-9 0.5 (n=2)" in text
    assert "world actions 4 vs optimal 3 (action_efficiency 0.75)" in text
    assert "   ? get_recipe stick" in text  # the optimal plan, replayed
    assert "      » need wood first" in text
    assert "### stick · FAILED · infra_error (excluded from scores)" in text
    assert "error: 502 bad gateway" in text
    assert "### torch · runner crashed, not scored" in text and "SolverError: stuck" in text
