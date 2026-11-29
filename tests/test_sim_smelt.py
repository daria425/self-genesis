import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import Sim


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_smelting_burns_one_coal_and_keeps_the_rest_as_credit(book):
    sim = Sim(book, {"iron_ore": 1, "coal": 2})
    r = sim.smelt("iron_ore")
    assert r.ok and r.data["burned"] == "coal" and r.data["fuel_credit"] == 7
    assert sim.inventory().data["inv"] == {"coal": 1, "iron_ingot": 1}


def test_one_coal_covers_eight_smelts_then_fuel_runs_out(book):
    sim = Sim(book, {"iron_ore": 9, "coal": 1})
    results = [sim.smelt("iron_ore") for _ in range(9)]
    assert all(r.ok for r in results[:8])
    assert [r.data["burned"] for r in results[:8]] == ["coal"] + [None] * 7
    assert results[8].message == "smelt iron_ore failed: no fuel (coal, charcoal or any planks)"
    assert sim.inventory().data["inv"] == {"iron_ingot": 8, "iron_ore": 1}


def test_credit_carries_over_across_other_actions(book):
    sim = Sim(book, {"iron_ore": 2, "coal": 1})
    sim.smelt("iron_ore")
    sim.gather("oak_log")
    r = sim.smelt("iron_ore")
    assert r.ok and r.data["burned"] is None and r.data["fuel_credit"] == 6


def test_coal_is_burned_before_planks(book):
    sim = Sim(book, {"iron_ore": 1, "oak_planks": 4, "coal": 1})
    assert sim.smelt("iron_ore").data["burned"] == "coal"
    assert sim.inventory().data["inv"]["oak_planks"] == 4


def test_each_plank_is_one_smelt(book):
    sim = Sim(book, {"iron_ore": 2, "birch_planks": 2})
    assert [sim.smelt("iron_ore").data["burned"] for _ in range(2)] == ["birch_planks"] * 2
    assert sim.inventory().data["inv"] == {"iron_ingot": 2}


def test_logs_smelt_into_charcoal_which_is_then_fuel(book):
    # the fuel bootstrap: burn a plank to make charcoal, then charcoal fuels 8 more
    sim = Sim(book, {"oak_log": 1, "oak_planks": 1, "iron_ore": 1})
    assert sim.smelt("oak_log").data["made"] == {"charcoal": 1}
    assert sim.smelt("iron_ore").data["burned"] == "charcoal"


def test_no_fuel_leaves_inventory_and_credit_unchanged(book):
    sim = Sim(book, {"iron_ore": 1})
    r = sim.smelt("iron_ore")
    assert not r.ok and sim.state.fuel_credit == 0
    assert sim.inventory().data["inv"] == {"iron_ore": 1}


def test_missing_item_and_no_fuel_are_reported_together(book):
    r = Sim(book).smelt("iron_ore")
    assert r.message == ("smelt iron_ore failed: missing 1 x iron_ore; "
                         "no fuel (coal, charcoal or any planks)")


def test_unsmeltable_item_fails(book):
    r = Sim(book, {"stick": 1, "coal": 1}).smelt("stick")
    assert r.message == "smelt stick failed: it cannot be smelted"


def test_inventory_shows_fuel_credit(book):
    sim = Sim(book, {"iron_ore": 1, "coal": 1})
    sim.smelt("iron_ore")
    assert sim.inventory().message.endswith("fuel credit: 7 smelt(s)")
