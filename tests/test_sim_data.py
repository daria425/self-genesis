"""Structured `data` (journal/0007): plain JSON, and every failure says why in `reasons`."""

import json

import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import Sim


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_every_action_data_survives_a_json_round_trip(book):
    sim = Sim(book, {"oak_log": 2, "iron_ore": 1}, step_cap=12)
    sim.get_recipe("iron_ingot")
    sim.get_recipe("gold_ore")
    sim.gather("oak_log")
    sim.craft("oak_planks")
    sim.smelt("iron_ore")
    sim.inventory()
    sim.craft("diamond_pickaxe")
    sim.do("fly")
    for r in sim.log:
        assert json.loads(json.dumps(r.data)) == r.data, r.action


def test_gather_without_the_pickaxe_names_the_one_needed(book):
    r = Sim(book).gather("diamond_ore")
    assert r.data == {"reasons": ["needs_tool"], "min_pickaxe": "iron_pickaxe"}


def test_craft_reports_both_reasons_and_what_is_missing(book):
    r = Sim(book, {"oak_planks": 1, "stick": 2}).craft("wooden_pickaxe")
    assert r.data["reasons"] == ["needs_table", "missing"]
    [short] = r.data["missing"]
    assert short["qty"] == 2 and short["tag"] == "wooden_tool_materials"
    assert "oak_planks" in short["any_of"]


def test_smelt_with_neither_item_nor_fuel_gives_both_reasons(book):
    r = Sim(book).smelt("iron_ore")
    assert r.data == {
        "reasons": ["missing", "no_fuel"],
        "missing": [{"qty": 1, "any_of": ["iron_ore"], "tag": None}],
    }


def test_smelt_counts_burned_fuel_as_used(book):
    r = Sim(book, {"iron_ore": 1, "coal": 1}).smelt("iron_ore")
    assert r.data["used"] == {"iron_ore": 1, "coal": 1}
    assert r.data["made"] == {"iron_ingot": 1}


@pytest.mark.parametrize(
    "action, reason",
    [(("fly",), "unknown_action"), (("craft",), "bad_args"),
     (("craft", "nope"), "unknown_recipe"), (("craft", "iron_ingot_from_smelting_iron_ore"), "is_smelt"),
     (("gather", "stick"), "not_raw"), (("get_recipe", "nope"), "unknown_item"),
     (("smelt", "stick"), "not_smeltable")],
)
def test_each_failure_kind_has_its_reason_code(book, action, reason):
    r = Sim(book).do(*action)
    assert not r.ok and r.data["reasons"] == [reason]


def test_step_cap_refusal_is_coded(book):
    sim = Sim(book, step_cap=1)
    sim.inventory()
    r = sim.inventory()
    assert r.step == 0 and r.data == {"reasons": ["step_cap"], "step_cap": 1}
