import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from frozen.llm.client import Completion
from harness.agent import Harness, Task, parse, run, task_message

HARNESS = Harness(prompt="SYSTEM", tools=[],
                  config={"model": "m", "temperature": 0, "reasoning_effort": "medium"})


def call(name: str, call_id: str = "c1", **args) -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def reply(*calls: dict, content: str | None = None) -> Completion:
    return Completion(content=content, finish_reason="tool_calls", tool_calls=calls)


class FakeClient:
    """Returns scripted Completions in order and records the messages it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent: list[list[dict]] = []

    def __call__(self, messages, **_):
        self.sent.append([dict(m) for m in messages])
        return self.replies.pop(0)


@dataclass
class FakeResult:
    step: int
    message: str


class FakeAct:
    def __init__(self, cap: int = 100):
        self.calls: list[tuple] = []
        self.cap = cap

    def __call__(self, *action):
        self.calls.append(action)
        if len(self.calls) > self.cap:
            return FakeResult(0, f"{action[0]} refused: step cap of {self.cap} reached")
        return FakeResult(len(self.calls), f"did {action}")


@pytest.mark.parametrize("calls, action", [
    ((call("craft", recipe_id="stick"),), ("craft", "stick")),
    ((call("inventory"),), ("inventory",)),
    ((call("gather", resource="oak_log"), call("craft", "c2", recipe_id="stick")), ("gather", "oak_log")),
    (({"id": "c1", "function": {"name": "inventory", "arguments": ""}},), ("inventory",)),
])
def test_parse_takes_the_first_call_with_its_arguments_in_order(calls, action):
    assert parse(calls) == action


@pytest.mark.parametrize("calls", [
    (),
    ({"id": "c1", "function": {"name": "craft", "arguments": "{bad"}},),
    ({"id": "c1", "function": {"name": "craft", "arguments": '["stick"]'}},),
    ({"id": "c1", "function": {"arguments": "{}"}},),
])
def test_parse_raises_on_unusable_calls(calls):
    with pytest.raises((IndexError, ValueError, KeyError, TypeError)):
        parse(calls)


def test_task_message_lists_start_inventory_sorted_or_empty():
    assert task_message(Task("stick")) == "Target: stick\nStarting inventory: empty"
    assert task_message(Task("stick", {"oak_planks": 2, "coal": 1})).endswith("coal: 1, oak_planks: 2")


def test_observations_go_back_as_tool_results_and_done_ends_the_run():
    first = call("gather", resource="oak_log")
    client = FakeClient([reply(first, content="ok"), reply(call("done", "c2"))])
    act = FakeAct()
    result = run(Task("stick"), act, client, HARNESS)

    assert result.status == "done"
    assert act.calls == [("gather", "oak_log")]
    second_call = client.sent[1]
    assert second_call[-2] == {"role": "assistant", "content": "ok", "tool_calls": [first]}
    assert second_call[-1] == {"role": "tool", "tool_call_id": "c1",
                               "content": "did ('gather', 'oak_log')"}


def test_only_the_first_of_several_calls_runs_and_the_rest_leave_the_history():
    first, extra = call("gather", resource="oak_log"), call("craft", "c2", recipe_id="stick")
    client = FakeClient([reply(first, extra), reply(call("done", "c3"))])
    act = FakeAct()
    run(Task("stick"), act, client, HARNESS)
    assert act.calls == [("gather", "oak_log")]
    assert client.sent[1][-2]["tool_calls"] == [first]  # no unanswered tool_call_id


def test_text_reply_without_a_tool_call_is_unparseable():
    act = FakeAct()
    result = run(Task("stick"), act, FakeClient([reply(content="I should gather a log")]), HARNESS)
    assert result.status == "unparseable"
    assert act.calls == []
    assert "I should gather a log" in result.error
    assert "finish_reason='tool_calls'" in result.error


def test_reasoning_is_kept_on_the_turn():
    c = Completion(finish_reason="tool_calls", tool_calls=(call("done"),), reasoning="plan: none")
    result = run(Task("stick"), FakeAct(), FakeClient([c]), HARNESS)
    assert result.turns[0].reasoning == "plan: none"


def test_step_cap_refusal_ends_the_run():
    act = FakeAct(cap=2)
    client = FakeClient([reply(call("inventory"))] * 5)
    result = run(Task("stick"), act, client, HARNESS)
    assert result.status == "step_cap"
    assert len(act.calls) == 3  # two accepted, third refused


def test_api_failure_is_an_infra_error_not_an_agent_failure():
    error = Completion(error="HTTP 503: down", error_kind="infra")
    result = run(Task("stick"), FakeAct(), FakeClient([reply(call("gather", resource="oak_log")), error]), HARNESS)
    assert result.status == "infra_error"
    assert result.error == "HTTP 503: down"
    assert len(result.turns) == 1  # the turn before the failure is kept


def test_timeout_is_a_model_failure_not_an_infra_error():
    error = Completion(error="ReadTimeout", error_kind="timeout")
    result = run(Task("stick"), FakeAct(), FakeClient([reply(call("gather", resource="oak_log")), error]), HARNESS)
    assert result.status == "timeout"
    assert len(result.turns) == 1
