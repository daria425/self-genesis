"""Episode runner: routing is forced strict, the run is graded, and scores match the Grade."""

import json
from types import SimpleNamespace

import pytest

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import Grade
from frozen.runner.episode import StrictRouting, run_episode, scores
from harness.agent import Harness, Task

HARNESS = Harness(prompt="SYSTEM", schema={"name": "turn"}, config={"model": "m", "temperature": 0})


class Recorder:
    """OpenAI-style client that replays turns and records the kwargs of each call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps(self.replies.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop")])


def turn(action, arg=""):
    return {"thought": "", "action": action, "arg": arg}


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_strict_routing_forces_require_parameters_and_keeps_other_provider_options():
    inner = Recorder([turn("done")])
    StrictRouting(inner).chat.completions.create(
        model="m", extra_body={"provider": {"sort": "price", "require_parameters": False}, "x": 1})
    assert inner.calls[0]["extra_body"] == {
        "provider": {"sort": "price", "require_parameters": True}, "x": 1}


def test_episode_grades_what_happened_in_the_sim(book):
    replies = [turn("gather", "oak_log"), turn("craft", "oak_planks"), turn("craft", "stick"),
               turn("done")]
    inner = Recorder(replies)
    ep = run_episode(Task("stick"), HARNESS, StrictRouting(inner), book)
    assert ep.run.status == "done"
    assert ep.grade.success and ep.grade.efficiency == 1.0
    assert ep.report["grade"]["steps"] == 3 and len(ep.report["log"]) == 3
    assert all(c["extra_body"]["provider"]["require_parameters"] for c in inner.calls)


def _grade(**over):
    base = dict(target="stick", success=True, steps=4, optimal_steps=3, efficiency=0.75,
                raw_gathered=1, optimal_raw=1, waste=0, invalid_actions=1,
                failures=("craft stick failed: missing",), status="done", error=None,
                excluded=False)
    return Grade(**{**base, **over})


def test_scores_for_a_success_include_efficiency_and_failures_in_the_comment():
    by_name = {s["name"]: s for s in scores(_grade())}
    assert set(by_name) == {"status", "success", "invalid_actions", "waste", "efficiency"}
    assert by_name["success"]["comment"] == "craft stick failed: missing"
    assert by_name["efficiency"]["value"] == 0.75


def test_failed_run_has_no_efficiency_score():
    names = {s["name"] for s in scores(_grade(success=False, efficiency=None))}
    assert "efficiency" not in names and "success" in names


def test_infra_error_only_reports_status():
    out = scores(_grade(status="infra_error", error="502", excluded=True, success=False,
                        efficiency=None))
    assert out == [{"name": "status", "value": "infra_error", "data_type": "CATEGORICAL",
                    "comment": "502"}]
