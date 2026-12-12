"""Run one task end to end: Task Runner in the sim, then grade and score the trace.

Everything here sits outside `harness/`, so the Meta Agent can't change how a run is
timed, routed, graded or scored:
- the model client (`frozen.llm.client`): timeout, retries, forced `require_parameters`,
  and a preflight that the model supports the harness's request parameters
- which model and provider the Task Runner uses (`TASK_RUNNER_MODEL`, `TASK_RUNNER_PROVIDER`,
  set on every call)
- the Langfuse `episode` span that wraps the run, and the scores pushed to it
- the solver and grader
- the run's `status`: decided here from what the client and sim saw (`verdict`), not taken
  from the harness, because `infra_error` runs are left out of scoring and a harness that
  could label its own failures `infra_error` would be editing what scores it
- a harness that raises while playing: the run is graded as it stands, status `crashed`, with
  the error and the harness line it came from (`blame`). An error raised in our own code
  still propagates, and the eval runner counts it as a runner crash.
- a harness whose last model call the server rejected as invalid (client error kind
  `request`: HTTP 400, 413, 422) is graded `crashed` too, with the server's message: it built
  that request. It isn't `infra_error`, which would leave it out of scoring.
- the Task Runner chooses every world action (ADR-0020): the harness gets `act` through a guard
  that lets a `gather` / `craft` / `smelt` through only if it matches, exactly, an unused tool
  call the model returned from a request that offered all three and forced no tool. Anything
  else isn't run, and the run ends `bypassed`. Lookups (`get_recipe`, `inventory`) are free.

The eval runner (Phase 7) loops this over a task set.
"""

import inspect
import json
import logging
import traceback
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langfuse import get_client

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import WORLD_ACTIONS, Grade, grade, to_dict
from frozen.llm.client import OpenRouterChat, chat_for
from frozen.sim.sim import Sim
from frozen.solver.solver import solve
from harness.agent import Harness, Run, Task, request_params, run

log = logging.getLogger(__name__)


# The Task Runner's model and provider, pinned here: the harness picks its own parameters but
# not its model, or the Meta Agent could swap in a stronger one. The provider is pinned too, so
# speed and behaviour don't change with OpenRouter's routing. Scripts may override both for dev.
TASK_RUNNER_MODEL = "liquid/lfm-3-1.7b"
TASK_RUNNER_PROVIDER = "self"  # our own vLLM server (ADR-0016); "liquid" = Liquid via OpenRouter

# Statuses the harness may report that need no evidence: they don't change scoring.
SELF_REPORTED = frozenset({"done", "unparseable"})

# The error of a run whose last reply was cut off at the output limit while the model was still
# thinking, so it named no action. Most of lfm's failed runs end this way (s12: 55 of them).
CUT_OFF = "output limit reached during reasoning; no action returned"

# The error of a run whose last reply ended normally but as text, with no tool call (s13: 11 of
# 12 unparseable runs, mostly "**Current status** ..." summaries). The reply's start follows.
TEXT_REPLY = "replied with text instead of a tool call"
TEXT_SHOWN = 200  # characters of the reply shown in the error

# The error of a run whose last model call the server rejected as invalid (s18 submit 2: a
# history-trimming helper put tuples in `messages`, and vLLM answered HTTP 400 from step 5 on).
# The server's message follows.
BAD_REQUEST = "harness sent a request the model server rejected"

# The error of a run whose harness sent a world action the model didn't choose (ADR-0020: s32-s35,
# GPT-6.2-sol wrote a planner that played every task itself with 0 model calls). The action follows.
BYPASSED = "world action not chosen by the Task Runner"
CHOICE_RULE = ("every gather/craft/smelt must match, exactly, an unused tool call the model "
               "returned, from a request that offered all three tools and forced none")

HARNESS_CODE = Path(inspect.getfile(Harness)).resolve().parent  # the harness/ that is playing
OUR_CODE = Path(__file__).resolve().parents[1]               # frozen/


def blame(frames: Iterable[tuple[str, int]], harness_dir: Path = HARNESS_CODE,
          ours: Path = OUR_CODE) -> str | None:
    """Where in the harness an exception came from (`harness/agent.py:123`), or None when it came
    from our code. `frames` are (filename, line) outermost first, as in a traceback; the innermost
    frame that is in `harness_dir` or `ours` decides (library frames are skipped). Pure."""
    for filename, line in reversed(list(frames)):
        path = Path(filename).resolve()
        if path.is_relative_to(harness_dir):
            return f"{path.relative_to(harness_dir.parent)}:{line}"
        if path.is_relative_to(ours):
            return None
    return None


def verdict(harness_status: str, last_error_kind: str | None, refused: bool,
            crashed: bool = False, bypassed: bool = False) -> str:
    """The run's status from evidence, not from the harness's label.

    `last_error_kind` is the frozen client's `error_kind` on the run's last model call;
    `refused` is whether the sim refused an action at the step cap; `bypassed` is whether the
    harness sent a world action the model didn't choose. Pure.
    - a world action the model didn't choose: `bypassed`, whatever else happened, so a broken
      rule can't hide behind an `infra_error` that would leave the run out of scoring
    - the last call failed: `infra_error` or `timeout`, whatever the harness says; the
      server rejected it as invalid (`request`): `crashed`, since the harness built it
    - the harness raised: `crashed`
    - the sim refused an action at the cap: `step_cap`
    - otherwise the harness's own `done` / `unparseable` is kept; any other label it claims
      (`infra_error`, `timeout`, `step_cap` without evidence, or something unknown) becomes
      `stopped`: the harness ended the run for a reason the runner can't confirm
    """
    if bypassed:
        return "bypassed"
    if last_error_kind == "infra":
        return "infra_error"
    if last_error_kind == "timeout":
        return "timeout"
    if crashed or last_error_kind == "request":
        return "crashed"
    if refused:
        return "step_cap"
    return harness_status if harness_status in SELF_REPORTED else "stopped"


def cut_off(call: Mapping[str, Any]) -> bool:
    """Whether a recorded model call hit the output limit without naming an action. Pure."""
    return call.get("finish_reason") == "length" and not call.get("tool_call")


def text_reply(call: Mapping[str, Any]) -> bool:
    """Whether a recorded model call ended normally with text and no action. Pure."""
    return (call.get("finish_reason") == "stop" and not call.get("tool_call")
            and bool((call.get("content") or "").strip()))


def run_error(status: str, harness_error: str | None,
              calls: list[Mapping[str, Any]]) -> str | None:
    """The run's error as the report shows it, when it ended unparseable on its last reply:
    `CUT_OFF` if that reply was cut off, `TEXT_REPLY` and the reply's start if it was text;
    otherwise what the harness said. Pure."""
    if status == "unparseable" and calls and cut_off(calls[-1]):
        return CUT_OFF
    if status == "unparseable" and calls and text_reply(calls[-1]):
        text = " ".join(calls[-1]["content"].split())
        return f'{TEXT_REPLY}: "{text[:TEXT_SHOWN]}{"…" if len(text) > TEXT_SHOWN else ""}"'
    return harness_error


def usage(calls: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Model calls, reasoning tokens, cut-off and text-only replies, and dollars of one run.
    Pure."""
    return {"model_calls": len(calls),
            "reasoning_tokens": sum(c.get("reasoning_tokens") or 0 for c in calls),
            "cut_offs": sum(cut_off(c) for c in calls),
            "text_replies": sum(text_reply(c) for c in calls),
            "cost": round(sum(c.get("cost") or 0 for c in calls), 6)}


def offers_choice(params: Mapping[str, Any]) -> bool:
    """Whether a request let the model choose its world action: `tools` offers `gather`, `craft`
    and `smelt`, and `tool_choice` doesn't name one function. Pure."""
    offered = {(t.get("function") or {}).get("name") for t in params.get("tools") or ()
               if isinstance(t, Mapping)}
    return WORLD_ACTIONS <= offered and not isinstance(params.get("tool_choice"), Mapping)


def chosen(tool_calls: Iterable[Mapping[str, Any]]) -> list[tuple]:
    """The world actions in a reply's tool calls, as the harness would send them to `act`:
    (name, *argument values in the order written). Calls that can't be read are skipped. Pure."""
    out = []
    for call in tool_calls:
        try:
            fn = call["function"]
            args = json.loads(fn.get("arguments") or "{}")
        except (KeyError, TypeError, ValueError):
            continue
        if fn.get("name") in WORLD_ACTIONS and isinstance(args, dict):
            out.append((fn["name"], *args.values()))
    return out


class Bypassed(BaseException):
    """Raised into the harness when it sends a world action the model didn't choose. A
    BaseException, so a harness's `except Exception` doesn't swallow it; if it's caught anyway,
    the run is still `bypassed` and no later world action runs."""


class _Choices:
    """The world actions the model has chosen and the harness hasn't used yet (ADR-0020)."""

    def __init__(self, sim: Sim):
        self.sim = sim
        self.unused: Counter[tuple] = Counter()
        self.bypass: str | None = None  # the first offending action, as the error shows it

    def offer(self, params: Mapping[str, Any], completion: Any) -> None:
        if offers_choice(params):
            self.unused.update(chosen(getattr(completion, "tool_calls", None) or ()))

    def act(self, *action: Any) -> Any:
        if action and action[0] in WORLD_ACTIONS:
            if self.bypass is None and self.unused[action] > 0:
                self.unused[action] -= 1
            else:
                self.bypass = self.bypass or " ".join(map(str, action))
                raise Bypassed(f"{BYPASSED}: {self.bypass}; {CHOICE_RULE}")
        return self.sim.do(*action)


def snapshot(value: Any) -> Any:
    """A JSON copy of what the harness sent, taken at call time so later edits to its lists
    don't change the record. Anything JSON can't hold is kept as its `str`. Pure."""
    return json.loads(json.dumps(value, default=str))


def compact(previous: list[Any], messages: list[Any]) -> dict[str, Any]:
    """One call's messages, stored against the call before: how many leading messages are the
    same as last time, and the rest. A ReAct history is then stored once, not once per call.
    Pure."""
    same = 0
    for old, new in zip(previous, messages):
        if old != new:
            break
        same += 1
    return {"same_as_previous": same, "messages": messages[same:]}


def expand(requests: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The exact messages and tools of every call, rebuilt from the compact `request`s in a
    report's `model_calls`. Pure."""
    out: list[dict[str, Any]] = []
    messages: list[Any] = []
    tools: Any = None
    for r in requests:
        messages = messages[:r["same_as_previous"]] + list(r["messages"])
        if "tools" in r:
            tools = r["tools"]
        out.append({"messages": messages, "tools": tools, "tool_choice": r.get("tool_choice")})
    return out


class _Watched:
    """Passes calls through to the frozen client with the pinned model and provider, keeps the last
    Completion, and records
    what the model said on every call, how the reply ended, its reasoning tokens and its cost,
    and what it was sent (`request`: messages via `compact`, `tools` only when they changed,
    `tool_choice`; rebuild with `expand`). Langfuse was the only other record of the requests.

    Recorded here rather than taken from the harness's `Run.turns`, so the Meta Agent can't
    change what the report shows, and so it still lines up when a harness makes several
    calls per action (a critic pass, a planner). `actions_before` is how many sim actions
    had been logged when the call was made.
    """

    def __init__(self, client: OpenRouterChat, sim: Sim, model: str, provider: str,
                 choices: _Choices | None = None):
        self.client = client
        self.sim = sim
        self.choices = choices
        self.model = model
        self.provider = provider
        self.last: Any = None
        self.calls: list[dict[str, Any]] = []
        self._sent: list[Any] = []
        self._tools: Any = None

    def _request(self, messages: list[dict], params: Mapping[str, Any]) -> dict[str, Any]:
        sent, tools = snapshot(messages), snapshot(params.get("tools"))
        request = compact(self._sent, sent)
        if not self.calls or tools != self._tools:
            request["tools"] = tools
        request["tool_choice"] = snapshot(params.get("tool_choice"))
        self._sent, self._tools = sent, tools
        return request

    def __call__(self, messages: list[dict], **params: Any) -> Any:
        actions_before = len(self.sim.log)
        request = self._request(messages, params)
        self.last = self.client(messages,
                                **{**params, "model": self.model, "provider": self.provider})
        if self.choices is not None:
            self.choices.offer(params, self.last)
        used = getattr(self.last, "usage", None) or {}
        self.calls.append({"actions_before": actions_before,
                           "reasoning": getattr(self.last, "reasoning", None),
                           "content": getattr(self.last, "content", None),
                           "finish_reason": getattr(self.last, "finish_reason", None),
                           "tool_call": bool(getattr(self.last, "tool_calls", None)),
                           "reasoning_tokens": (used.get("completion_tokens_details") or {})
                           .get("reasoning_tokens"),
                           "cost": used.get("cost"),
                           "request": request})
        return self.last


@dataclass(frozen=True)
class Episode:
    """What came of one task: the Task Runner's own Run, the Grade, and the JSON report.

    `grade.status` is the runner's verdict; `run.status` is what the harness claimed.
    """

    run: Run
    grade: Grade
    report: dict[str, Any] = field(repr=False)


def scores(g: Grade) -> list[dict[str, Any]]:
    """Langfuse trace scores for a Grade. Infra errors get only `status`."""
    out: list[dict[str, Any]] = [
        {"name": "status", "value": g.status, "data_type": "CATEGORICAL", "comment": g.error}]
    if g.excluded:
        return out
    out += [
        {"name": "success", "value": float(g.success), "data_type": "BOOLEAN",
         "comment": "\n".join(g.failures) or None},
        {"name": "invalid_actions", "value": float(g.invalid_actions), "data_type": "NUMERIC"},
        {"name": "waste", "value": float(g.waste), "data_type": "NUMERIC"},
        {"name": "recipe_lookups", "value": float(g.recipe_lookups), "data_type": "NUMERIC"},
        {"name": "inventory_checks", "value": float(g.inventory_checks), "data_type": "NUMERIC"},
    ]
    if g.action_efficiency is not None:
        out.append({"name": "action_efficiency", "value": g.action_efficiency,
                    "data_type": "NUMERIC"})
    if g.lookup_ratio is not None:
        out.append({"name": "lookup_ratio", "value": g.lookup_ratio, "data_type": "NUMERIC"})
    return out


def run_episode(
    task: Task,
    harness: Harness | None = None,
    client: OpenRouterChat | None = None,
    book: RecipeBook | None = None,
    preflight: bool = True,
    model: str = TASK_RUNNER_MODEL,
    provider: str = TASK_RUNNER_PROVIDER,
) -> Episode:
    """Preflight, solve, play, grade, score.

    Preflight and solver run first, so a bad config or an unsolvable task costs nothing.
    `client.check_supported` raises UnsupportedParameters; that's a config error, not an
    episode result. The eval runner preflights once per task set and passes
    `preflight=False`.
    """
    book = book or RecipeBook()
    harness = harness or Harness.load()
    client = client or chat_for(provider)
    if preflight:
        client.check_supported({**request_params(harness), "model": model, "provider": provider})
    plan = solve(task.target, task.start, book)

    langfuse = get_client()
    with langfuse.start_as_current_observation(
        name="episode", input={"target": task.target, "start": dict(task.start),
                               "model": model, "provider": provider},
    ) as span:
        sim = Sim(book, task.start)
        choices = _Choices(sim)
        watched = _Watched(client, sim, model, provider, choices)
        crashed = False
        try:
            outcome = run(task, choices.act, watched, harness)
        except Bypassed as e:
            outcome = Run("bypassed", (), str(e))
        except Exception as e:
            where = blame((f.filename, f.lineno or 0) for f in traceback.extract_tb(e.__traceback__))
            if where is None:
                raise
            log.warning("episode %s: harness crashed at %s: %r", task.target, where, e)
            crashed = True
            outcome = Run("crashed", (), f"harness crashed: {type(e).__name__}: {e} ({where})")
        last = watched.last
        last_kind = getattr(last, "error_kind", None)
        status = verdict(outcome.status, last_kind, any(r.step == 0 for r in sim.log), crashed,
                         choices.bypass is not None)
        if status == "bypassed":
            log.warning("episode %s: bypassed: %s", task.target, choices.bypass)
            error = f"{BYPASSED}: {choices.bypass}; {CHOICE_RULE}"
        elif status in ("infra_error", "timeout"):
            error = last.error
        elif last_kind == "request" and not crashed:
            error = f"{BAD_REQUEST}: {last.error}"
        else:
            error = run_error(status, outcome.error, watched.calls)
        if status != outcome.status:
            log.warning("episode %s: harness said %s, runner says %s",
                        task.target, outcome.status, status)
        g = grade(task.target, sim.log, sim.state.inv, plan, status, error)
        report = {"task": {"target": task.target, "start": dict(task.start)},
                  "plan": {"actions": [list(a) for a in plan.actions],
                           "lookups": list(plan.lookups)},
                  **to_dict(g, sim.log), "harness_status": outcome.status,
                  "usage": usage(watched.calls), "model_calls": watched.calls}
        span.update(output=report)
        for s in scores(g):
            langfuse.score_current_trace(**s)
    log.info("episode %s: status=%s success=%s steps=%d/%d",
             task.target, g.status, g.success, g.steps, g.optimal_steps)
    return Episode(outcome, g, report)
