"""Code-based grader: scores a run from the action log and the final inventory.

It never reads the agent's text. Inputs:
- `log`: `Sim.log`, every `ActionResult` in order (failed and step-cap-refused ones too).
- `final_inv`: `Sim.state.inv` after the run.
- `plan`: the solver's optimal `Plan` for the same target and start.
- `status` / `error`: how the run ended (`done | step_cap | unparseable | timeout | infra_error | stopped`), as decided by the runner (`frozen.runner.episode.verdict`), not the harness.

`infra_error` runs are graded but marked `excluded`, so they never count for or against
a harness.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from frozen.sim.sim import ActionResult
from frozen.solver.solver import Plan

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Grade:
    """Every metric for one run."""

    target: str
    success: bool  # target is in the final inventory
    steps: int  # steps used (refused actions cost none)
    optimal_steps: int
    efficiency: float | None  # optimal_steps / steps; None if the run failed
    raw_gathered: int
    optimal_raw: int
    waste: int  # raw gathered beyond the optimum, never below 0
    invalid_actions: int  # failed actions that cost a step
    failures: tuple[str, ...]  # message of every failed action, refusals included
    status: str
    error: str | None
    excluded: bool  # True for infra_error: not the model's fault, left out of scoring


def grade(
    target: str,
    log: Sequence[ActionResult],
    final_inv: Mapping[str, int],
    plan: Plan,
    status: str,
    error: str | None = None,
) -> Grade:
    """Score one run. Pure: same inputs, same Grade."""
    success = final_inv.get(target, 0) >= 1
    steps = sum(1 for r in log if r.step > 0)
    raw_gathered = sum(1 for r in log if r.action == "gather" and r.ok)
    efficiency = plan.steps / steps if success else None  # tasks never start with the target
    return Grade(
        target=target,
        success=success,
        steps=steps,
        optimal_steps=plan.steps,
        efficiency=efficiency,
        raw_gathered=raw_gathered,
        optimal_raw=plan.raw_cost,
        waste=max(0, raw_gathered - plan.raw_cost),
        invalid_actions=sum(1 for r in log if not r.ok and r.step > 0),
        failures=tuple(r.message for r in log if not r.ok),
        status=status,
        error=error,
        excluded=status == "infra_error",
    )


def to_dict(g: Grade, log: Sequence[ActionResult]) -> dict[str, Any]:
    """The Grade and the full log as plain JSON-ready data, for saving and for the Meta Agent."""
    return {
        "grade": {**asdict(g), "failures": list(g.failures)},
        "log": [
            {
                "step": r.step,
                "action": r.action,
                "args": list(r.args),
                "ok": r.ok,
                "message": r.message,
                "data": r.data,
            }
            for r in log
        ],
    }


if __name__ == "__main__":  # uv run python -m frozen.grader.grader iron_pickaxe
    import json
    import sys

    from frozen.data.recipes import RecipeBook
    from frozen.sim.sim import Sim
    from frozen.solver.solver import solve

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _target = sys.argv[1] if len(sys.argv) > 1 else "wooden_pickaxe"
    _book = RecipeBook()
    _plan = solve(_target, {}, _book)

    # Scripted episode, no LLM: a few deliberate mistakes, then the optimal plan.
    _sim = Sim(_book)
    _sim.do("craft", _target)  # fails: nothing to craft with
    _sim.do("gather", "diamond_ore")  # fails: needs iron_pickaxe
    _sim.do("get_recipe", _target)  # ok, but costs a step
    for _action in _plan.actions:
        _sim.do(*_action)

    _args = {
        "target": _target,
        "log": _sim.log,
        "final_inv": _sim.state.inv,
        "plan": _plan,
        "status": "done",
        "error": None,
    }
    for _name, _value in _args.items():
        if _name == "log":
            log.info("log: %s of %d ActionResult (from Sim.log)", type(_value).__name__, len(_value))
            for _r in _value:
                log.info("    %r", _r)
        else:
            log.info("%s: %s = %r", _name, type(_value).__name__, _value)

    _grade = grade(**_args)
    log.info("\nGrade: %r", _grade)
    log.info("\nto_dict:\n%s", json.dumps(to_dict(_grade, _sim.log), indent=2))
