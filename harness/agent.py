"""v0 task agent: a bare ReAct loop.

Each turn the model replies with one JSON action. The action runs in the sim, and the
sim's message goes back as the next user message. This is deliberately not robust: a
reply that can't be read as an action ends the run. Making it robust is the
meta-agent's job.

The sim is only reached through the injected `act` callable, so `harness/` never
imports `frozen/`.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import openai
import yaml
from langfuse import observe

HARNESS_DIR = Path(__file__).parent

log = logging.getLogger(__name__)


class Result(Protocol):
    """What `act` returns (the sim's ActionResult), read by attribute only."""

    step: int  # 0 when the sim refused the action because the step cap was reached
    message: str


Act = Callable[..., Result]  # act("craft", "stick"), act("inventory")


@dataclass(frozen=True)
class Task:
    """Make 1 `target`, starting from `start`."""

    target: str
    start: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Harness:
    """The editable parts of the agent, loaded from `harness/`."""

    prompt: str
    schema: dict[str, Any]
    config: dict[str, Any]

    @classmethod
    def load(cls, root: Path = HARNESS_DIR) -> "Harness":
        """Read prompt.md, schema.json and config.yaml from `root`."""
        return cls(
            prompt=(root / "prompt.md").read_text(),
            schema=json.loads((root / "schema.json").read_text()),
            config=yaml.safe_load((root / "config.yaml").read_text()),
        )


@dataclass(frozen=True)
class Turn:
    """One model reply and what came of it."""

    reply: str | None  # raw model output
    action: tuple | None  # what was sent to the sim; None for done or unparseable
    observation: str | None  # the sim's message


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


def parse(reply: str | None) -> tuple:
    """Model reply -> action tuple, e.g. ("craft", "stick") or ("inventory",).

    Raises ValueError, KeyError or TypeError if the reply isn't a JSON object with
    `action` and `arg`. Nothing else is checked; the sim rejects bad actions itself.
    """
    data = json.loads(reply)  # TypeError on None
    action, arg = data["action"], data["arg"]
    return (action,) if arg == "" else (action, arg)


@observe(name="task-agent", as_type="agent")
def run(task: Task, act: Act, client: openai.OpenAI, harness: Harness | None = None) -> Run:
    """Play one task until the model says done, the step cap is hit, or something breaks."""
    harness = harness or Harness.load()
    cfg = harness.config
    messages = [
        {"role": "system", "content": harness.prompt},
        {"role": "user", "content": task_message(task)},
    ]
    turns: list[Turn] = []

    while True:
        try:
            response = client.chat.completions.create(
                model=cfg["model"],
                temperature=cfg["temperature"],
                messages=messages,
                response_format={"type": "json_schema", "json_schema": harness.schema},
            )
        except openai.APITimeoutError as e:  # a stall is the model's failure, not infra
            return Run("timeout", tuple(turns), f"{type(e).__name__}: {e}")
        except openai.APIError as e:  # the SDK has already retried transient errors
            return Run("infra_error", tuple(turns), f"{type(e).__name__}: {e}")

        choice = response.choices[0]
        reply = choice.message.content
        try:
            action = parse(reply)
        except (ValueError, KeyError, TypeError) as e:
            turns.append(Turn(reply, None, None))
            return Run(
                "unparseable",
                tuple(turns),
                f"unparseable model output (finish_reason={choice.finish_reason!r}, {e!r}): {reply!r}",
            )

        if action[0] == "done":
            turns.append(Turn(reply, None, None))
            return Run("done", tuple(turns))

        result = act(*action)
        turns.append(Turn(reply, action, result.message))
        if result.step == 0:
            return Run("step_cap", tuple(turns), result.message)
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content": result.message})


if __name__ == "__main__":  # dev entrypoint: uv run python -m harness.agent iron_pickaxe
    import os
    import sys

    from dotenv import load_dotenv
    from langfuse import get_client
    from langfuse.openai import OpenAI

    # Dev only: the real runner lives outside harness/, and these imports go with it.
    from frozen.data.recipes import RecipeBook
    from frozen.sim.sim import Sim

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sim = Sim(RecipeBook())
    llm = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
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
