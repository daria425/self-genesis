"""The pure reducer: states are never mutated, and failures don't change the inventory."""

import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import State, apply


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_apply_returns_new_state_and_leaves_old_one_untouched(book):
    s0 = State.start({"oak_log": 1})
    s1, r = apply(s0, ("craft", "oak_planks"), book)
    assert r.ok
    assert dict(s0.inv) == {"oak_log": 1} and s0.steps == 0
    assert dict(s1.inv) == {"oak_planks": 4} and s1.steps == 1


def test_states_are_read_only(book):
    s = State.start({"stick": 1})
    with pytest.raises(TypeError):
        s.inv["stick"] = 99


def test_branching_from_the_same_state_gives_independent_results(book):
    # a dry run is just applying to an old state and throwing the result away
    s0 = State.start({"oak_planks": 2})
    real, _ = apply(s0, ("craft", "stick"), book)
    dry, _ = apply(s0, ("gather", "oak_log"), book)
    assert dict(real.inv) == {"stick": 4}
    assert dict(dry.inv) == {"oak_planks": 2, "oak_log": 1}


def test_failed_action_costs_a_step_but_keeps_the_inventory(book):
    s0 = State.start({"oak_planks": 1})
    s1, r = apply(s0, ("craft", "stick"), book)
    assert not r.ok and s1.steps == 1 and s1.inv == s0.inv


def test_replaying_a_plan_is_a_fold(book):
    plan = [("gather", "oak_log"), ("craft", "oak_planks"), ("craft", "stick")]
    state = State.start()
    for action in plan:
        state, _ = apply(state, action, book)
    assert dict(state.inv) == {"oak_planks": 2, "stick": 4} and state.steps == 3


@pytest.mark.parametrize(
    "action, expected",
    [
        (("teleport", "home"), "unknown action 'teleport'"),
        (("craft",), "craft failed: wrong arguments ()"),
        (("gather", "oak_log", "extra"), "gather failed: wrong arguments ('oak_log', 'extra')"),
    ],
)
def test_malformed_actions_fail_cleanly_and_cost_a_step(book, action, expected):
    s1, r = apply(State.start(), action, book)
    assert not r.ok and r.message == expected and s1.steps == 1


def test_step_cap_returns_the_same_state(book):
    s0 = State.start()
    s1, r = apply(s0, ("gather", "oak_log"), book, step_cap=0)
    assert s1 is s0 and r.step == 0
