"""Run one task end to end: Task Runner in the sim, then grade and score the trace.

Everything here sits outside `harness/`, so the Meta Agent can't change how a run is
timed, routed, graded or scored:
- the model client (`frozen.llm.client`): timeout, retries, forced `require_parameters`,
  and a preflight that the model supports the harness's request parameters
- the Langfuse `episode` span that wraps the run, and the scores pushed to it
- the solver and grader

The eval runner (Phase 7) loops this over a task set.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from langfuse import get_client

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import Grade, grade, to_dict
from frozen.llm.client import OpenRouterChat
from frozen.sim.sim import Sim
from frozen.solver.solver import solve
from harness.agent import Harness, Run, Task, request_params, run

log = logging.getLogger(__name__)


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
    client: OpenRouterChat | None = None,
    book: RecipeBook | None = None,
) -> Episode:
    """Preflight, solve, play, grade, score.

    Preflight and solver run first, so a bad config or an unsolvable task costs nothing.
    `client.check_supported` raises UnsupportedParameters; that's a config error, not an
    episode result. (The eval runner will preflight once per task set instead.)
    """
    book = book or RecipeBook()
    harness = harness or Harness.load()
    client = client or OpenRouterChat()
    client.check_supported(request_params(harness))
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
