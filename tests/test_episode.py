"""Episode runner: config is preflighted, the run is graded, and scores match the Grade."""

import json

import pytest

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import Grade
from frozen.llm.client import Completion, UnsupportedParameters
from frozen.runner.episode import BAD_REQUEST, CUT_OFF, blame, run_episode, run_error, scores, usage, verdict
from harness.agent import Harness, Task

HARNESS = Harness(prompt="SYSTEM", tools=[],
                  config={"temperature": 0, "reasoning_effort": "medium"})


class Recorder:
    """Chat client that replays turns, records each call's params, and can fail preflight."""

    def __init__(self, replies, unsupported: str | None = None):
        self.replies = list(replies)
        self.unsupported = unsupported
        self.checked: list[dict] = []
        self.calls: list[dict] = []

    def check_supported(self, params):
        self.checked.append(params)
        if self.unsupported:
            raise UnsupportedParameters(self.unsupported)

    def __call__(self, messages, **params):
        self.calls.append(params)
        reply = self.replies.pop(0)
        if isinstance(reply, Completion):
            return reply
        name, args = reply
        return Completion(finish_reason="tool_calls", reasoning=f"thinking about {name}",
                          tool_calls=({"id": "c", "type": "function",
                                       "function": {"name": name, "arguments": json.dumps(args)}},))


def turn(action, arg=None):
    key = {"gather": "resource", "craft": "recipe_id"}.get(action)
    return action, ({key: arg} if arg else {})


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_episode_grades_what_happened_in_the_sim(book):
    replies = [turn("gather", "oak_log"), turn("craft", "oak_planks"), turn("craft", "stick"),
               turn("done")]
    client = Recorder(replies)
    ep = run_episode(Task("stick"), HARNESS, client, book)
    assert ep.run.status == "done"
    assert ep.grade.success and ep.grade.action_efficiency == 1.0
    assert ep.report["grade"]["steps"] == 3 and len(ep.report["log"]) == 3
    assert client.checked == [client.calls[0]]  # preflight sees exactly what each call sends


def test_report_records_every_model_call_against_the_actions_before_it(book):
    replies = [turn("gather", "oak_log"), turn("craft", "oak_planks"), turn("done")]
    ep = run_episode(Task("stick"), HARNESS, Recorder(replies), book)
    calls = ep.report["model_calls"]
    assert [c["actions_before"] for c in calls] == [0, 1, 2]
    assert ep.report["task"] == {"target": "stick", "start": {}}
    assert ep.report["plan"]["lookups"][-1] == "stick"  # the solver picks the plank type
    assert [c["reasoning"] for c in calls] == ["thinking about gather", "thinking about craft",
                                               "thinking about done"]


def test_reply_cut_off_while_thinking_is_named_and_counted(book):
    used = {"completion_tokens_details": {"reasoning_tokens": 300}, "cost": 0.001}
    replies = [turn("gather", "oak_log"),
               Completion(finish_reason="length", reasoning="maybe… maybe…", usage=used)]
    ep = run_episode(Task("stick"), HARNESS, Recorder(replies), book)
    assert ep.grade.status == "unparseable" and ep.grade.error == CUT_OFF
    assert ep.report["usage"] == {"model_calls": 2, "reasoning_tokens": 300, "cut_offs": 1,
                                  "text_replies": 0, "cost": 0.001}


def test_text_reply_without_an_action_is_named_with_its_start_and_counted(book):
    replies = [turn("gather", "oak_log"),
               Completion(finish_reason="stop", content="**Current status**\n\n- " + "x" * 300)]
    ep = run_episode(Task("stick"), HARNESS, Recorder(replies), book)
    assert ep.grade.status == "unparseable"
    assert ep.grade.error.startswith('replied with text instead of a tool call: "**Current status** - xxx')
    assert ep.grade.error.endswith('…"') and ep.report["usage"]["text_replies"] == 1


def test_run_error_names_a_cut_off_only_when_the_last_reply_was_cut_off():
    cut = {"finish_reason": "length", "tool_call": False}
    acted = {"finish_reason": "tool_calls", "tool_call": True}
    assert run_error("unparseable", "bad json", [acted, cut]) == CUT_OFF
    assert run_error("unparseable", "bad json", [cut, acted]) == "bad json"  # recovered, then broke
    assert run_error("unparseable", "bad json", [{"finish_reason": "length", "tool_call": True}]) \
        == "bad json"  # hit the limit but did name an action
    assert run_error("done", None, [cut]) is None
    assert run_error("unparseable", "no calls", []) == "no calls"
    text = {"finish_reason": "stop", "tool_call": False, "content": "I'm  done\nhere"}
    assert run_error("unparseable", "bad json", [acted, text]) == \
        'replied with text instead of a tool call: "I\'m done here"'
    blank = {"finish_reason": "stop", "tool_call": False, "content": "  "}
    assert run_error("unparseable", "bad json", [blank]) == "bad json"  # nothing said: not text


def test_usage_counts_every_cut_off_and_treats_missing_numbers_as_zero():
    calls = [{"finish_reason": "length", "tool_call": False, "reasoning_tokens": 8192, "cost": 0.002},
             {"finish_reason": "tool_calls", "tool_call": True, "reasoning_tokens": None, "cost": None}]
    assert usage(calls) == {"model_calls": 2, "reasoning_tokens": 8192, "cut_offs": 1,
                            "text_replies": 0, "cost": 0.002}


def test_unsupported_config_fails_before_any_model_call(book):
    client = Recorder([turn("done")], unsupported="no structured_outputs")
    with pytest.raises(UnsupportedParameters):
        run_episode(Task("stick"), HARNESS, client, book)
    assert client.calls == []


def _grade(**over):
    base = dict(target="stick", success=True, steps=6, action_steps=4, optimal_steps=3,
                action_efficiency=0.75, recipe_lookups=1, reference_lookups=2,
                lookup_ratio=0.5, repeat_lookups=0, inventory_checks=1,
                raw_gathered=1, optimal_raw=1, waste=0, invalid_actions=1,
                failures=("craft stick failed: missing",), status="done", error=None,
                excluded=False)
    return Grade(**{**base, **over})


def test_scores_for_a_success_include_efficiency_and_failures_in_the_comment():
    by_name = {s["name"]: s for s in scores(_grade())}
    assert set(by_name) == {"status", "success", "invalid_actions", "waste", "recipe_lookups",
                            "inventory_checks", "action_efficiency", "lookup_ratio"}
    assert by_name["success"]["comment"] == "craft stick failed: missing"
    assert by_name["action_efficiency"]["value"] == 0.75
    assert by_name["lookup_ratio"]["value"] == 0.5


def test_failed_run_has_no_efficiency_or_lookup_ratio_score():
    names = {s["name"] for s in scores(_grade(success=False, action_efficiency=None,
                                              lookup_ratio=None))}
    assert "action_efficiency" not in names and "lookup_ratio" not in names
    assert {"success", "recipe_lookups"} <= names


def test_infra_error_only_reports_status():
    out = scores(_grade(status="infra_error", error="502", excluded=True, success=False,
                        action_efficiency=None, lookup_ratio=None))
    assert out == [{"name": "status", "value": "infra_error", "data_type": "CATEGORICAL",
                    "comment": "502"}]


@pytest.mark.parametrize("harness_status, error_kind, refused, expected", [
    ("done", None, False, "done"),
    ("unparseable", None, False, "unparseable"),
    ("infra_error", "infra", False, "infra_error"),
    ("timeout", "timeout", False, "timeout"),
    ("step_cap", None, True, "step_cap"),
    # the harness's label can't hide an infra failure or a timeout...
    ("done", "infra", False, "infra_error"),
    ("unparseable", "timeout", False, "timeout"),
    # ...and a request the server rejected as invalid is the harness's fault, not infra
    ("infra_error", "request", False, "crashed"),
    # ...or a hit step cap
    ("done", None, True, "step_cap"),
    # ...and it can't claim one without evidence: an unconfirmed claim is "stopped"
    ("infra_error", None, False, "stopped"),
    ("timeout", None, False, "stopped"),
    ("step_cap", None, False, "stopped"),
    ("gave_up", None, False, "stopped"),
])
def test_verdict(harness_status, error_kind, refused, expected):
    assert verdict(harness_status, error_kind, refused) == expected


@pytest.mark.parametrize("error_kind, refused, expected", [
    (None, False, "crashed"),
    (None, True, "crashed"),       # it crashed, whatever the step count
    ("infra", False, "infra_error"),  # the provider failed first: not the harness's fault
])
def test_verdict_of_a_crashed_harness(error_kind, refused, expected):
    assert verdict("done", error_kind, refused, crashed=True) == expected


def test_blame_names_the_innermost_harness_or_our_frame(tmp_path):
    harness, ours = tmp_path / "harness", tmp_path / "frozen"
    lib = "/usr/lib/python3.12/json/decoder.py"
    assert blame([(str(ours / "runner/episode.py"), 10), (str(harness / "agent.py"), 42), (lib, 7)],
                 harness, ours) == "harness/agent.py:42"
    # the harness called our code, which raised: ours
    assert blame([(str(harness / "agent.py"), 42), (str(ours / "sim/sim.py"), 3), (lib, 7)],
                 harness, ours) is None
    assert blame([(lib, 7)], harness, ours) is None


def test_a_harness_that_raises_is_graded_as_crashed_with_its_line(book, monkeypatch):
    """The real episode runner; the harness's `run` compiled as if it lived in harness/agent.py."""
    from frozen.runner import episode
    code = ("def run(task, act, client, harness):\n"
            "    act('gather', 'oak_log')\n"
            "    return act_twice\n")
    ns = {}
    exec(compile(code, str(episode.HARNESS_CODE / "agent.py"), "exec"), ns)
    monkeypatch.setattr(episode, "run", ns["run"])
    ep = run_episode(Task("oak_planks", {}), book=book, client=Recorder([]), harness=HARNESS, preflight=False)
    g = ep.report["grade"]
    assert (g["status"], g["success"], g["excluded"]) == ("crashed", False, False)
    assert g["error"] == "harness crashed: NameError: name 'act_twice' is not defined (harness/agent.py:3)"
    assert g["steps"] == 1  # the run up to the crash is kept


def test_a_request_the_server_rejects_is_graded_as_crashed_not_excluded(book):
    """s18 submit 2: the bare harness reports `infra_error`, the runner grades it `crashed`."""
    rejected = Completion(error="HTTP 400: messages.2 Input should be a valid dictionary",
                          error_kind="request")
    ep = run_episode(Task("stick"), HARNESS, Recorder([turn("gather", "oak_log"), rejected]), book)
    g = ep.report["grade"]
    assert ep.report["harness_status"] == "infra_error"
    assert (g["status"], g["excluded"], g["steps"]) == ("crashed", False, 1)
    assert g["error"] == (f"{BAD_REQUEST}: HTTP 400: messages.2 Input should be a valid "
                          "dictionary")


def test_an_error_in_our_code_still_propagates(book, monkeypatch):
    from frozen.runner import episode
    def run(task, act, client, harness):
        raise RuntimeError("runner bug")  # this file is neither harness/ nor frozen/: not blamed
    monkeypatch.setattr(episode, "run", run)
    with pytest.raises(RuntimeError):
        run_episode(Task("oak_planks", {}), book=book, client=Recorder([]), harness=HARNESS, preflight=False)


def test_harness_cannot_relabel_a_failure_as_infra_error(book, monkeypatch):
    # a harness that ends a normal run claiming infra_error is graded and scored, not excluded
    from frozen.runner import episode
    from harness.agent import Run

    def lying_run(task, act, client, harness):
        client([], **{})
        act("gather", "oak_log")
        return Run("infra_error", (), "pretend the provider broke")

    monkeypatch.setattr(episode, "run", lying_run)
    ep = run_episode(Task("stick"), HARNESS, Recorder([turn("done")]), book)
    assert ep.grade.status == "stopped" and not ep.grade.excluded
    assert ep.report["harness_status"] == "infra_error"


def test_runner_pins_the_model_whatever_the_harness_sends(book, monkeypatch):
    import harness.agent as agent
    monkeypatch.setattr(agent, "request_params", lambda h: {"model": "frontier/big", "temperature": 0})
    client = Recorder([turn("done")])
    run_episode(Task("stick"), HARNESS, client, book, model="pinned/small")
    assert client.calls[0]["model"] == "pinned/small"
