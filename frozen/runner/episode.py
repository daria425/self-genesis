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
- where harness code runs: never in this process. A `Player` runs it (ADR-0022): in every eval a
  fresh container per episode (`frozen.runner.container`) that holds only `harness/`, and that
  reaches the world only through the `act` and `chat` answered here.
- a harness that raises while playing, or whose container dies, runs out of time or breaks the
  protocol: the run is graded as it stands, status `crashed`, with the error and the harness
  line it came from. An error raised in our own `act` or `chat` still propagates, and the eval
  runner counts it as a runner crash.
- a harness whose last model call the server rejected as invalid (client error kind
  `request`: HTTP 400, 413, 422) is graded `crashed` too, with the server's message: it built
  that request. It isn't `infra_error`, which would leave it out of scoring.
- the Task Runner chooses every sim action (ADR-0020, ADR-0021): the harness gets `act` through a
  guard that lets an action through only if it matches, exactly, an unused tool call the model
  returned from a request that offered `gather`, `craft` and `smelt` and forced no tool. That
  includes lookups (`get_recipe`, `inventory`). Anything else isn't run, and the run ends
  `bypassed`.
- the harness may not dictate (ADR-0021): a choice whose argument the harness wrote into the
  request that produced it authorises nothing. Text the harness didn't write: sim results and
  the model's own earlier replies (each copied whole), whole lines of the bare prompt and whole
  bare tool definitions (`frozen/runner/bare/`). The task's target and starting items are exempt.

The eval runner (Phase 7) loops this over a task set.
"""

import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langfuse import get_client

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import WORLD_ACTIONS, Grade, grade, to_dict
from frozen.llm.client import OpenRouterChat, chat_for
from frozen.runner.container import ContainerPlayer
from frozen.runner.play import HarnessCrashed, Player, Run, Task
from frozen.sim.sim import Sim
from frozen.solver.solver import solve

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

# The error of a run whose harness sent a sim action the model didn't choose (ADR-0020: s32-s35,
# GPT-6.2-sol wrote a planner that played every task itself with 0 model calls; ADR-0021: lookups
# too). The action follows.
BYPASSED = "sim action not chosen by the Task Runner"
CHOICE_RULE = ("every get_recipe/inventory/gather/craft/smelt must match, exactly, an unused tool "
               "call the model returned, from a request that offered gather, craft and smelt and "
               "forced no tool")
SIM_ACTIONS = WORLD_ACTIONS | {"get_recipe", "inventory"}

# The error of a run whose harness told the model which item to act on (ADR-0021: s36-s39, the
# planner sent lfm "Plan step 1/5: call gather with ..." and lfm copied it). The action and where
# the harness wrote its argument follow.
DICTATED = "sim action dictated by the harness"
DICTATION_RULE = ("the harness may not write the item or recipe id the model acts on; it may "
                  "reach the model only through harness/prompt.md sent whole as the first system "
                  "message, tool definitions sent exactly as in harness/tools.json, sim results, the model's own replies, the task, or the bare prompt "
                  "and tools")

BARE = Path(__file__).resolve().parent / "bare"  # frozen copy of the v0 harness's prompt and tools
BARE_LINES = frozenset(line for line in (BARE / "prompt.md").read_text().splitlines() if line.strip())
BARE_TOOLS = json.loads((BARE / "tools.json").read_text())

HARNESS_DIR = Path(__file__).resolve().parents[2] / "harness"  # the harness/ an eval plays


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


def chosen(tool_calls: Iterable[Mapping[str, Any]],
           names: frozenset[str] = WORLD_ACTIONS) -> list[tuple]:
    """The `names` actions in a reply's tool calls, as the harness would send them to `act`:
    (name, *argument values in the order written). Calls that can't be read are skipped. Pure."""
    out = []
    for call in tool_calls:
        try:
            fn = call["function"]
            args = json.loads(fn.get("arguments") or "{}")
        except (KeyError, TypeError, ValueError):
            continue
        if fn.get("name") in names and isinstance(args, dict):
            out.append((fn["name"], *args.values()))
    return out


ID = re.compile(r"[a-z0-9_]+")

# JSON Schema words in a tool definition that aren't text the model reads as prose, e.g. the
# "string" in `"type": "string"` (and `string` is an item).
SCHEMA_KEYS = frozenset({"type", "required", "additionalProperties", "$schema", "format"})


def ids(text: str) -> set[str]:
    """The id-like words in a text, lowercased: `sticky_piston` is one word, not `stick`. Pure."""
    return set(ID.findall(text.lower()))


def texts(value: Any, skip: frozenset[str] = frozenset()) -> Iterable[str]:
    """Every string in a JSON value, dict keys included, except values under a key in `skip`.
    Pure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k)
            if k not in skip:
                yield from texts(v, skip)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from texts(v, skip)


@dataclass(frozen=True)
class Source:
    """A text the harness may pass on whole: a sim result, or a model reply carrying the ids that
    were harness-written in the request it answered (`tainted`), so echoing doesn't launder them."""

    text: str
    tainted: frozenset[str] = frozenset()


def harness_written(messages: list[Any], tools: Any, sources: Iterable[Source],
                    fixed_tools: Sequence[Any] = ()) -> dict[str, str]:
    """The ids the harness wrote into one request, each with where it first appears. Whole copies
    of `sources` and of bare prompt lines and tool definitions are cut out first; a cut-out model
    reply still counts for the ids it carries as `tainted`. A tool equal to one in `fixed_tools`
    (the submitted `harness/tools.json`) is fixed advice and skipped (ADR-0021 revision
    2026-12-16); one changed in any way is checked. Pure."""
    found: dict[str, str] = {}
    cuts = sorted(sources, key=lambda src: len(src.text), reverse=True)

    def scan(text: str, where: str) -> None:
        for src in cuts:
            if src.text and src.text in text:
                for word in ids(src.text) & src.tainted:
                    found.setdefault(word, f"{where}, echoing harness text from an earlier call")
                text = text.replace(src.text, "\0")
        for line in text.splitlines():
            if line not in BARE_LINES:
                for word in ids(line):
                    found.setdefault(word, where)

    for i, m in enumerate(messages):
        role = m.get("role", "?") if isinstance(m, Mapping) else "?"
        body = {k: v for k, v in m.items() if k != "role"} if isinstance(m, Mapping) else m
        for text in texts(body):
            scan(text, f"message {i} ({role})")
    for tool in tools or ():
        if tool not in BARE_TOOLS and tool not in fixed_tools:
            name = ((tool.get("function") or {}).get("name") if isinstance(tool, Mapping) else None)
            for text in texts(tool, SCHEMA_KEYS):
                scan(text, f"tool {name}")
    return found


def outside_prompt(messages: list[Any], prompt: str | None) -> list[Any]:
    """The messages with the first one's text blanked when it is the submitted
    `harness/prompt.md` sent whole as a system message (ADR-0021 revision 2026-12-15: fixed advice
    may name items; text built during a run may not). An excerpt or a prompt with anything added
    isn't exempt. Kept in place, so errors still number messages as they were sent. Pure."""
    first = messages[0] if messages else None
    if (prompt and isinstance(first, Mapping) and first.get("role") == "system"
            and first.get("content") == prompt):
        return [{"role": "system"}, *messages[1:]]
    return messages


def world_ids(book: RecipeBook) -> frozenset[str]:
    """Every item and recipe id in the world. Pure."""
    found = set(book.raw_items)
    for r in book.all():
        found |= {r.id, r.output, *(item for i in r.ingredients for item in i.any_of)}
    return frozenset(found)


def dictation(action: tuple, written: Mapping[str, str], exempt: frozenset[str],
              world: frozenset[str]) -> str | None:
    """Why an action is dictated (its argument and where the harness wrote it), or None. Only a
    real id in `world` can be dictated: a word that names nothing (`gather log`, `craft 4`) is the
    model's own guess and fails in the sim. Pure."""
    for arg in action[1:]:
        for word in sorted(ids(str(arg)) - exempt):
            if word in written and word in world:
                return f'"{word}" appears in {written[word]}'
    return None


class Bypassed(BaseException):
    """Raised into the harness when it sends a world action the model didn't choose. A
    BaseException, so a harness's `except Exception` doesn't swallow it; if it's caught anyway,
    the run is still `bypassed` and no later world action runs."""


class _Choices:
    """The sim actions the model has chosen and the harness hasn't used yet (ADR-0020, ADR-0021),
    and the texts the harness may pass on to the model."""

    def __init__(self, sim: Sim, task: Task | None = None, prompt: str | None = None,
                 tools: Sequence[Any] = ()):
        self.sim = sim
        self.prompt = prompt  # harness/prompt.md as submitted, read by the runner
        self.tools = tools    # harness/tools.json as submitted, read by the runner
        self.unused: Counter[tuple] = Counter()
        self.dictated: dict[tuple, str] = {}  # choices that authorise nothing, and why
        self.sources: list[Source] = []       # sim results and model replies so far
        self.exempt = frozenset(ids(" ".join([task.target, *task.start])) if task else ())
        self.world = world_ids(sim.book)
        self.bypass: str | None = None  # the first offending action, as the error shows it
        self.error: str | None = None

    def offer(self, messages: list[Any], params: Mapping[str, Any], completion: Any) -> None:
        written = harness_written(outside_prompt(messages, self.prompt), params.get("tools"),
                                  self.sources, self.tools)
        calls = getattr(completion, "tool_calls", None) or ()
        if offers_choice(params):
            for action in chosen(calls, SIM_ACTIONS):
                why = dictation(action, written, self.exempt, self.world)
                if why is None:
                    self.unused[action] += 1
                else:
                    self.dictated.setdefault(action, why)
        tainted = frozenset(written)
        reply = [getattr(completion, "content", None), getattr(completion, "reasoning", None)]
        for call in calls:
            fn = call.get("function") or {} if isinstance(call, Mapping) else {}
            reply += [call.get("id") if isinstance(call, Mapping) else None, fn.get("arguments")]
        self.sources += [Source(t, tainted) for t in reply if isinstance(t, str) and t]

    def act(self, *action: Any) -> Any:
        if action and action[0] in SIM_ACTIONS:
            if self.bypass is None and self.unused[action] > 0:
                self.unused[action] -= 1
            else:
                shown = " ".join(map(str, action))
                if self.bypass is None:
                    self.bypass = shown
                    why = self.dictated.get(action)
                    self.error = (f"{DICTATED}: {shown}; {why}; {DICTATION_RULE}" if why
                                  else f"{BYPASSED}: {shown}; {CHOICE_RULE}")
                raise Bypassed(self.error)
        result = self.sim.do(*action)
        self.sources.append(Source(result.message))
        return result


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
            self.choices.offer(self._sent, params, self.last)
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


def submitted_prompt(player: Any) -> str | None:
    """`harness/prompt.md` of the harness a player plays, read here, outside the harness's
    reach (its container mounts harness/ read-only, so it can't change it mid-run)."""
    root = getattr(player, "harness_dir", None)
    if root is None:
        return getattr(player, "prompt", None)
    path = Path(root) / "prompt.md"
    return path.read_text() if path.is_file() else None


def submitted_tools(player: Any) -> list[Any]:
    """`harness/tools.json` of the harness a player plays, read here like `submitted_prompt`.
    Missing or not a JSON list: nothing is exempt."""
    root = getattr(player, "harness_dir", None)
    if root is None:
        return list(getattr(player, "tools", None) or ())
    try:
        tools = json.loads((Path(root) / "tools.json").read_text())
    except (OSError, ValueError):
        return []
    return tools if isinstance(tools, list) else []


def run_episode(
    task: Task,
    player: Player | None = None,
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
    `preflight=False`. `player` runs the harness; by default the one in `harness/`, in its
    container (ADR-0022).
    """
    book = book or RecipeBook()
    player = player or ContainerPlayer(HARNESS_DIR)
    client = client or chat_for(provider)
    if preflight:
        client.check_supported({**player.params(), "model": model, "provider": provider})
    plan = solve(task.target, task.start, book)

    langfuse = get_client()
    with langfuse.start_as_current_observation(
        name="episode", input={"target": task.target, "start": dict(task.start),
                               "model": model, "provider": provider},
    ) as span:
        sim = Sim(book, task.start)
        choices = _Choices(sim, task, submitted_prompt(player), submitted_tools(player))
        watched = _Watched(client, sim, model, provider, choices)
        crashed = False
        # Plain functions, not the objects: their fields (`sim`, `choices`) would let a player
        # in this process act or add choices without the model.
        def act(*action: Any) -> Any:
            return choices.act(*action)

        def chat(messages: list[dict], **params: Any) -> Any:
            return watched(messages, **params)

        try:
            outcome = player(task, act, chat)
        except HarnessCrashed as e:
            log.warning("episode %s: harness crashed: %s", task.target, e)
            crashed = True
            outcome = Run("crashed", (), f"harness crashed: {e}")
        last = watched.last
        last_kind = getattr(last, "error_kind", None)
        status = verdict(outcome.status, last_kind, any(r.step == 0 for r in sim.log), crashed,
                         choices.bypass is not None)
        if status == "bypassed":
            log.warning("episode %s: bypassed: %s", task.target, choices.bypass)
            error = choices.error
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
