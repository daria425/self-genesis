"""The pure reducer the solver replays plans with: failures cost a step and keep the inventory."""

import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import State, apply


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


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


def test_malformed_actions_fail_cleanly_and_cost_a_step(book):
    action, expected = ("gather", "oak_log", "extra"), "gather failed: wrong arguments ('oak_log', 'extra')"
    s1, r = apply(State.start(), action, book)
    assert not r.ok and r.message == expected and s1.steps == 1


def test_step_cap_returns_the_same_state(book):
    s0 = State.start()
    s1, r = apply(s0, ("gather", "oak_log"), book, step_cap=0)
    assert s1 is s0 and r.step == 0
