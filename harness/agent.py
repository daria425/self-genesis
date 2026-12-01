"""v0 Task Runner: a bare ReAct loop over native tool calls.

Each turn the model calls one tool (one per sim action). The first tool call runs in the
sim and the sim's message goes back as its tool result; any further calls in the same
reply are dropped from the history, so every tool_call_id in it has an answer. The
model's thoughts are its reasoning tokens (`reasoning.effort` in config.yaml).

This is deliberately not robust: a reply without a usable tool call ends the run.
Making it robust is the Meta Agent's job.

The sim and the model are only reached through the injected `act` and `client`
callables, so `harness/` never imports `frozen/`.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from langfuse import observe

HARNESS_DIR = Path(__file__).parent

log = logging.getLogger(__name__)


class Result(Protocol):
    """What `act` returns (the sim's ActionResult), read by attribute only."""

    step: int  # 0 when the sim refused the action because the step cap was reached
    message: str


Act = Callable[..., Result]  # act("craft", "stick"), act("inventory")


class Completion(Protocol):
    """What `client` returns (frozen.llm.client.Completion), read by attribute only."""

    content: str | None
    finish_reason: str | None
    tool_calls: tuple[dict[str, Any], ...]  # OpenAI format: {"id", "type", "function": {"name", "arguments"}}
    reasoning: str | None
    error: str | None
    error_kind: Literal["timeout", "infra"] | None  # set when the call failed


class Chat(Protocol):
    """The model client: chat(messages, model=..., temperature=..., ...) -> Completion."""

    def __call__(self, messages: list[dict], **params: Any) -> Completion: ...


@dataclass(frozen=True)
class Task:
    """Make 1 `target`, starting from `start`."""

    target: str
    start: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Harness:
    """The editable parts of the agent, loaded from `harness/`."""

    prompt: str
    tools: list[dict[str, Any]]
    config: dict[str, Any]

    @classmethod
    def load(cls, root: Path = HARNESS_DIR) -> "Harness":
        """Read prompt.md, tools.json and config.yaml from `root`."""
        return cls(
            prompt=(root / "prompt.md").read_text(),
            tools=json.loads((root / "tools.json").read_text()),
            config=yaml.safe_load((root / "config.yaml").read_text()),
        )


@dataclass(frozen=True)
class Turn:
    """One model reply and what came of it."""

    reply: str | None  # raw model output: JSON of {"content", "tool_calls"}
    action: tuple | None  # what was sent to the sim; None for done or unparseable
    observation: str | None  # the sim's message
    reasoning: str | None = None  # the model's reasoning tokens, if any


Status = Literal["done", "step_cap", "unparseable", "timeout", "infra_error"]


@dataclass(frozen=True)
class Run:
    """How a run ended, every turn, and the reason if it broke."""

    status: Status
    turns: tuple[Turn, ...]
    error: str | None = None


def task_message(task: Task) -> str:
    """The first user message: what to make and what we start with."""
    inv = ", ".join(f"{k}: {v}" for k, v in sorted(task.start.items())) or "empty"
    return f"Target: {task.target}\nStarting inventory: {inv}"


def request_params(harness: Harness) -> dict[str, Any]:
    """Everything sent with each call besides the messages and the model (the runner sets
    the model). The runner preflights these."""
    cfg = harness.config
    return {
        "temperature": cfg["temperature"],
        "tools": harness.tools,
        "reasoning": {"effort": cfg["reasoning_effort"]},
    }


def parse(tool_calls: tuple[dict[str, Any], ...]) -> tuple:
    """First tool call -> action tuple, e.g. ("craft", "stick") or ("inventory",).

    The arguments are passed in the order the model wrote them. Raises IndexError if
    there is no tool call, and ValueError, KeyError or TypeError if the call can't be
    read. Nothing else is checked; the sim rejects bad actions itself.
    """
    fn = tool_calls[0]["function"]
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
        raise TypeError(f"arguments are not an object: {args!r}")
    return (fn["name"], *args.values())


@observe(name="task-agent", as_type="agent")
def run(task: Task, act: Act, client: Chat, harness: Harness | None = None) -> Run:
    """Play one task until the model says done, the step cap is hit, or something breaks."""
    harness = harness or Harness.load()
    params = request_params(harness)
    messages = [
        {"role": "system", "content": harness.prompt},
        {"role": "user", "content": task_message(task)},
    ]
    turns: list[Turn] = []

    while True:
        completion = client(messages, **params)
        if completion.error_kind == "timeout":  # a stall is the model's failure, not infra
            return Run("timeout", tuple(turns), completion.error)
        if completion.error_kind is not None:  # the client has already retried transient errors
            return Run("infra_error", tuple(turns), completion.error)

        reply = json.dumps({"content": completion.content, "tool_calls": list(completion.tool_calls)})
        try:
            action = parse(completion.tool_calls)
        except (IndexError, ValueError, KeyError, TypeError) as e:
            turns.append(Turn(reply, None, None, completion.reasoning))
            return Run(
                "unparseable",
                tuple(turns),
                f"unparseable model output (finish_reason={completion.finish_reason!r}, {e!r}): {reply}",
            )

        if action[0] == "done":
            turns.append(Turn(reply, None, None, completion.reasoning))
            return Run("done", tuple(turns))

        result = act(*action)
        turns.append(Turn(reply, action, result.message, completion.reasoning))
        if result.step == 0:
            return Run("step_cap", tuple(turns), result.message)
        call = completion.tool_calls[0]
        messages.append({"role": "assistant", "content": completion.content, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result.message})

if __name__ == "__main__":  # dev entrypoint: uv run python -m harness.agent iron_pickaxe
    import sys

    from dotenv import load_dotenv
    from langfuse import get_client

    # Dev only: the real runner lives outside harness/, and these imports go with it.
    from frozen.data.recipes import RecipeBook
    from frozen.llm.client import OpenRouterChat
    from frozen.sim.sim import Sim

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sim = Sim(RecipeBook())
    llm = OpenRouterChat()
    target = sys.argv[1] if len(sys.argv) > 1 else "stick"

    outcome = run(Task(target), sim.do, llm)
    for n, turn in enumerate(outcome.turns, 1):
        log.info("%3d. %s", n, turn.reply)
        if turn.observation is not None:
            log.info("     -> %s", turn.observation.replace("\n", "\n        "))
    log.info("\nstatus=%s steps=%d has_target=%s", outcome.status, sim.steps,
             sim.state.inv.get(target, 0) >= 1)
    if outcome.error:
        log.info("error: %s", outcome.error)
    get_client().flush()
