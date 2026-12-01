"""Accept/reject rules for a candidate harness (ADR-0010).

Compares eval summaries (`frozen.runner.eval.summarize`) of a candidate and the current
harness. Pure. Margins are the run-to-run noise of an unchanged harness (three train runs on
2026-12-01: action efficiency 0.718–0.756, invalid actions 5.7–7.0), so a change has to
move a metric by more than the noise to count.

- train: success must not drop; then action efficiency or invalid actions must improve by
  more than its margin, and neither may get worse by more than its margin
- gate: nothing may get worse by more than its margin (improving there is not required)
- either: a runner crash (the harness raised) on more tasks than the baseline is a fail
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MARGINS: dict[str, float] = {
    "success_rate": 0.0,  # any drop fails
    "action_efficiency": 0.04,  # higher is better
    "invalid_actions": 1.3,  # lower is better
}


@dataclass(frozen=True)
class Decision:
    passed: bool
    reasons: tuple[str, ...]  # why it failed, or what improved


def _metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """The compared numbers. A run with no successes has no efficiency: count it as 0."""
    return {"success_rate": summary["success_rate"] or 0.0,
            "action_efficiency": summary["mean_action_efficiency"] or 0.0,
            "invalid_actions": summary["mean_invalid_actions"] or 0.0,
            "crashed": summary["crashed"]}


def _gain(name: str, cand: float, base: float) -> float:
    """How much better the candidate is; negative if worse."""
    return base - cand if name == "invalid_actions" else cand - base


def _worse(cand: dict, base: dict, margins: Mapping[str, float]) -> list[str]:
    out = []
    if cand["crashed"] > base["crashed"]:
        out.append(f"runner crashed on {cand['crashed']} tasks (baseline {base['crashed']})")
    for name, margin in margins.items():
        if _gain(name, cand[name], base[name]) < -margin:
            out.append(f"{name} worse: {round(cand[name], 3)} vs {round(base[name], 3)} "
                       f"(margin {margin})")
    return out


def decide_train(candidate: Mapping[str, Any], baseline: Mapping[str, Any],
                 margins: Mapping[str, float] = MARGINS) -> Decision:
    cand, base = _metrics(candidate), _metrics(baseline)
    worse = _worse(cand, base, margins)
    if worse:
        return Decision(False, tuple(worse))
    better = [f"{name} better: {round(cand[name], 3)} vs {round(base[name], 3)}"
              for name in ("success_rate", "action_efficiency", "invalid_actions")
              if _gain(name, cand[name], base[name]) > margins[name]]
    if not better:
        return Decision(False, ("no metric improved by more than its margin",))
    return Decision(True, tuple(better))


def decide_gate(candidate: Mapping[str, Any], baseline: Mapping[str, Any],
                margins: Mapping[str, float] = MARGINS) -> Decision:
    worse = _worse(_metrics(candidate), _metrics(baseline), margins)
    return Decision(not worse, tuple(worse))
