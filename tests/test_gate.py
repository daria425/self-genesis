"""Gate rules on hand-built summaries."""

import pytest

from frozen.runner.gate import decide_gate, decide_train


def summary(success=1.0, eff=0.70, invalid=6.0, crashed=0):
    return {"success_rate": success, "mean_action_efficiency": eff,
            "mean_invalid_actions": invalid, "crashed": crashed}


BASE = summary()


@pytest.mark.parametrize("cand, passed", [
    (summary(eff=0.75), True),                   # efficiency up by more than 0.04
    (summary(invalid=4.5), True),                # invalid down by more than 1.3
    (summary(eff=0.73, invalid=5.0), False),     # both within the noise
    (summary(eff=0.80, invalid=7.5), False),     # better efficiency, but invalid worse beyond margin
    (summary(eff=0.80, success=0.967), False),   # any success drop fails
    (summary(eff=0.80, crashed=1), False),       # the harness crashed on a task
])
def test_train_needs_a_real_gain_and_no_real_loss(cand, passed):
    assert decide_train(cand, BASE).passed is passed


def test_train_success_gain_alone_is_an_improvement():
    d = decide_train(summary(success=1.0), summary(success=0.967))
    assert d.passed and d.reasons == ("success_rate better: 1.0 vs 0.967",)


def test_train_no_successes_counts_efficiency_as_zero():
    d = decide_train(summary(success=0.0, eff=None), BASE)
    assert not d.passed and any("action_efficiency worse" in r for r in d.reasons)


def test_train_rejection_says_why():
    assert decide_train(summary(eff=0.71), BASE).reasons == (
        "no metric improved by more than its margin",)


@pytest.mark.parametrize("cand, passed", [
    (summary(eff=0.67, invalid=7.0), True),      # worse but within the noise
    (summary(eff=0.65), False),
    (summary(invalid=7.5), False),
    (summary(success=0.947), False),
])
def test_gate_only_needs_no_real_loss(cand, passed):
    assert decide_gate(cand, BASE).passed is passed
