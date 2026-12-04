"""Which harness of a session counts as its best (ADR-0010). Pure.

A candidate becomes the new best when, against the best so far:

- train: success is higher, or equal with higher action efficiency;
- gate (held-back): success doesn't drop.

No margins: a lucky run can be crowned now and then. Nothing is reverted either way, so the
verdict is feedback to the Meta Agent and a pointer for us, not a filter on what it builds on.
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
    ce, be = _efficiency(cand_train), _efficiency(best_train)
    if cs > bs:
        why = f"success {bs} → {cs}"
    elif cs == bs and ce > be:
        why = f"success level at {cs}, action_efficiency {be} → {ce}"
    elif cs < bs:
        return Decision(False, (f"success lower than best: {bs} → {cs}",))
    else:
        return Decision(False, (f"success level at {cs}, action_efficiency not higher: {be} → {ce}",))
    if _success(cand_gate) < _success(best_gate):
        return Decision(False, (f"better on training ({why}) but worse on the held-back tasks "
                                "(details withheld)",))
    return Decision(True, (why,))
