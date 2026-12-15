"""Structured `data` (journal/0007): a failure says why, with every reason at once."""

import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import Sim


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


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

