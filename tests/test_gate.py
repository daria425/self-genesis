"""Best-so-far rule on hand-built summaries."""

import pytest

from frozen.runner.gate import decide_best


def summary(success=0.5, eff=0.70):
    return {"success_rate": success, "mean_action_efficiency": eff}


BEST = summary()


@pytest.mark.parametrize("train, passed", [
    (summary(success=0.6, eff=0.50), True),   # s6: more tasks solved, efficiency down: still best
    (summary(eff=0.71), True),                # tie on success: any efficiency gain counts
    (summary(eff=0.70), False),               # identical
    (summary(success=0.4, eff=0.99), False),  # success first: efficiency can't buy it back
])
def test_success_first_then_efficiency(train, passed):
    assert decide_best(train, BEST, BEST, BEST).passed is passed


def test_no_successes_counts_as_zero_efficiency():
    zero = {"success_rate": 0.0, "mean_action_efficiency": None}
    assert decide_best(summary(success=0.0, eff=0.3), BEST, zero, BEST).passed
    assert not decide_best(zero, BEST, zero, BEST).passed


@pytest.mark.parametrize("gate, eff, passed", [
    (0.842, 0.695, True),   # s57 submit 6: train tie, better held-back beats better efficiency
    (0.684, 0.71, True),    # held-back tie too: efficiency decides
    (0.684, 0.70, False),   # all level
])
def test_a_train_tie_goes_to_held_back_then_efficiency(gate, eff, passed):
    best_gate = summary(success=0.684)
    assert decide_best(summary(eff=eff), summary(success=gate), BEST, best_gate).passed is passed


def test_a_drop_in_held_back_success_blocks_it_without_showing_numbers():
    d = decide_best(summary(success=0.6), summary(success=0.3), BEST, summary(success=0.4))
    assert not d.passed and "held-back" in d.reasons[0] and "0.3" not in d.reasons[0]
