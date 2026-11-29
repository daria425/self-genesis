import json
from dataclasses import dataclass
from types import SimpleNamespace

import httpx
import openai
import pytest

from harness.agent import Harness, Task, parse, run, task_message

HARNESS = Harness(prompt="SYSTEM", schema={"name": "turn"}, config={"model": "m", "temperature": 0})


def reply(action: str, arg: str = "") -> str:
    return json.dumps({"thought": "", "action": action, "arg": arg})


class FakeClient:
    """Returns scripted replies in order and records the messages it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent: list[list[dict]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, messages, **_):
        self.sent.append([dict(m) for m in messages])
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item), finish_reason="stop")]
        )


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


@pytest.mark.parametrize(
    "text, action",
    [(reply("craft", "stick"), ("craft", "stick")), (reply("inventory"), ("inventory",))],
)
def test_parse_drops_empty_arg_so_no_arg_actions_get_no_argument(text, action):
    assert parse(text) == action


@pytest.mark.parametrize(
    "text", ["not json", None, '{"action": "craft"}', '["craft", "stick"]']
)
def test_parse_raises_on_unusable_replies(text):
    with pytest.raises((ValueError, KeyError, TypeError)):
        parse(text)


def test_task_message_lists_start_inventory_sorted_or_empty():
    assert task_message(Task("stick")) == "Target: stick\nStarting inventory: empty"
    assert task_message(Task("stick", {"oak_planks": 2, "coal": 1})).endswith("coal: 1, oak_planks: 2")


def test_observations_are_fed_back_and_done_ends_the_run():
    client = FakeClient([reply("gather", "oak_log"), reply("done")])
    act = FakeAct()
    result = run(Task("stick"), act, client, HARNESS)

    assert result.status == "done"
    assert act.calls == [("gather", "oak_log")]
    second_call = client.sent[1]
    assert second_call[-2] == {"role": "assistant", "content": reply("gather", "oak_log")}
    assert second_call[-1] == {"role": "user", "content": "did ('gather', 'oak_log')"}


def test_unparseable_reply_ends_the_run_without_touching_the_sim():
    act = FakeAct()
    result = run(Task("stick"), act, FakeClient(["I think I should gather a log"]), HARNESS)
    assert result.status == "unparseable"
    assert act.calls == []
    assert "I think I should gather a log" in result.error
    assert "finish_reason='stop'" in result.error  # tells a token-cap cut-off apart from bad JSON


def test_step_cap_refusal_ends_the_run():
    act = FakeAct(cap=2)
    client = FakeClient([reply("inventory")] * 5)
    result = run(Task("stick"), act, client, HARNESS)
    assert result.status == "step_cap"
    assert len(act.calls) == 3  # two accepted, third refused


def test_api_failure_is_an_infra_error_not_an_agent_failure():
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://openrouter.ai"))
    result = run(Task("stick"), FakeAct(), FakeClient([reply("gather", "oak_log"), error]), HARNESS)
    assert result.status == "infra_error"
    assert len(result.turns) == 1  # the turn before the failure is kept


def test_timeout_is_a_model_failure_not_an_infra_error():
    error = openai.APITimeoutError(request=httpx.Request("POST", "https://openrouter.ai"))
    result = run(Task("stick"), FakeAct(), FakeClient([reply("gather", "oak_log"), error]), HARNESS)
    assert result.status == "timeout"
    assert len(result.turns) == 1
