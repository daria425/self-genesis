"""Run one task end to end: Task Runner in the sim, then grade and score the trace.

Everything here sits outside `harness/`, so the Meta Agent can't change how a run is
timed, routed, graded or scored:
- the model client, with its request timeout and `require_parameters` forced on every call
- the Langfuse `episode` span that wraps the run, and the scores pushed to it
- the solver and grader

The eval runner (Phase 7) loops this over a task set.
"""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from langfuse import get_client

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import Grade, grade, to_dict
from frozen.sim.sim import Sim
from frozen.solver.solver import solve
from harness.agent import Harness, Run, Task, run

log = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 120  # seconds per model call; a timeout ends the run as a model failure


class StrictRouting:
    """Wraps an OpenAI-style client so every call sets `provider.require_parameters`.

    Without it OpenRouter may route to a provider that ignores `response_format` and
    silently drops the JSON schema. With it, such providers are skipped; if none is
    left the call fails, which shows up as `infra_error` instead of a bogus model failure.
    """

    def __init__(self, client: Any):
        self._client = client
        self.chat = _Namespace(completions=_Namespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        extra = dict(kwargs.pop("extra_body", None) or {})
        extra["provider"] = {**extra.get("provider", {}), "require_parameters": True}
        return self._client.chat.completions.create(**kwargs, extra_body=extra)


class _Namespace:
    def __init__(self, **attrs: Any):
        self.__dict__.update(attrs)


def openrouter_client() -> StrictRouting:
    """The traced OpenRouter client every episode uses by default."""
    from langfuse.openai import OpenAI

    return StrictRouting(OpenAI(
        base_url=OPENROUTER_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=REQUEST_TIMEOUT,
    ))


@dataclass(frozen=True)
class Episode:
    """What came of one task: the Task Runner's own Run, the Grade, and the JSON report."""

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
    ]
    if g.efficiency is not None:
        out.append({"name": "efficiency", "value": g.efficiency, "data_type": "NUMERIC"})
    return out


def run_episode(
    task: Task,
    harness: Harness | None = None,
    client: Any = None,
    book: RecipeBook | None = None,
) -> Episode:
    """Solve, play, grade, score. The solver runs first so an unsolvable task costs nothing."""
    book = book or RecipeBook()
    harness = harness or Harness.load()
    client = client or openrouter_client()
    plan = solve(task.target, task.start, book)

    langfuse = get_client()
    with langfuse.start_as_current_observation(
        name="episode", input={"target": task.target, "start": dict(task.start),
                               "model": harness.config.get("model")},
    ) as span:
        sim = Sim(book, task.start)
        outcome = run(task, sim.do, client, harness)
        g = grade(task.target, sim.log, sim.state.inv, plan, outcome.status, outcome.error)
        report = to_dict(g, sim.log)
        span.update(output=report)
        for s in scores(g):
            langfuse.score_current_trace(**s)
    log.info("episode %s: status=%s success=%s steps=%d/%d",
             task.target, g.status, g.success, g.steps, g.optimal_steps)
    return Episode(outcome, g, report)
