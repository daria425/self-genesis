"""Which harness of a session counts as its best (ADR-0010). Pure.

A candidate becomes the new best when, against the best so far:

- gate (held-back): success doesn't drop;
- train: success is higher; on a tie, held-back success is higher; on a tie there too, train
  action efficiency is higher (revision 2026-12-16: efficiency alone broke train ties before, and
  crowned s57's weakest held-back submit).

No margins: a lucky run can be crowned now and then. Nothing is reverted either way, so the
verdict steers the patience stop and points us at a commit; the Meta Agent never sees it. The
session's final best is picked later by `scripts/finalize.py` from repeated evals.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Decision:
    passed: bool
    reasons: tuple[str, ...]  # what improved, or why not; never gate numbers


def _success(summary: Mapping[str, Any]) -> float:
    return summary["success_rate"] or 0.0


def _efficiency(summary: Mapping[str, Any]) -> float:
    """Averaged over successful tasks only; a run with none has no efficiency: count it as 0."""
    return summary["mean_action_efficiency"] or 0.0


def decide_best(cand_train: Mapping[str, Any], cand_gate: Mapping[str, Any],
                best_train: Mapping[str, Any], best_gate: Mapping[str, Any]) -> Decision:
    cs, bs = _success(cand_train), _success(best_train)
    cg, bg = _success(cand_gate), _success(best_gate)
    ce, be = _efficiency(cand_train), _efficiency(best_train)
    if cs < bs:
        return Decision(False, (f"success lower than best: {bs} → {cs}",))
    if cg < bg:
        return Decision(False, ("worse on the held-back tasks (details withheld)",))
    if cs > bs:
        return Decision(True, (f"success {bs} → {cs}",))
    if cg > bg:
        return Decision(True, (f"success level at {cs}, higher on the held-back tasks",))
    if ce > be:
        return Decision(True, (f"success level at {cs}, action_efficiency {be} → {ce}",))
    return Decision(False, (f"success level at {cs}, action_efficiency not higher: {be} → {ce}",))
