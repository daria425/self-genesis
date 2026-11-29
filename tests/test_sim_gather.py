import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import Sim


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_gather_raw_item_bare_handed_adds_one_and_costs_a_step(book):
    sim = Sim(book)
    r = sim.gather("oak_log")
    assert r.ok and r.step == 1
    assert sim.inventory().data["inv"] == {"oak_log": 1}


def test_gather_accepts_minecraft_prefix(book):
    sim = Sim(book)
    assert sim.gather("minecraft:oak_log").ok


def test_gather_crafted_item_fails_without_changing_inventory(book):
    sim = Sim(book)
    r = sim.gather("oak_planks")
    assert not r.ok and "not a raw resource" in r.message
    assert sim.steps == 1  # failed actions still cost a step
    assert sim.inventory().data["inv"] == {}


def test_raw_iron_is_not_gatherable_because_a_recipe_makes_it(book):
    # raw_iron comes from raw_iron_block; you gather iron_ore instead
    r = Sim(book, {"stone_pickaxe": 1}).gather("raw_iron")
    assert not r.ok and "not a raw resource" in r.message


def test_gather_unknown_item_fails(book):
    r = Sim(book).gather("unobtainium")
    assert not r.ok and "unknown resource" in r.message


@pytest.mark.parametrize(
    "tools, resource, ok",
    [
        ({}, "cobblestone", False),
        ({"wooden_pickaxe": 1}, "cobblestone", True),
        ({"golden_pickaxe": 1}, "cobblestone", True),      # golden mines like wooden
        ({"golden_pickaxe": 1}, "iron_ore", False),
        ({"stone_pickaxe": 1}, "iron_ore", True),
        ({"diamond_pickaxe": 1}, "iron_ore", True),        # higher tier is fine
        ({"stone_pickaxe": 1}, "deepslate_diamond_ore", False),
        ({"iron_pickaxe": 1}, "deepslate_diamond_ore", True),
    ],
)
def test_tool_tiers(book, tools, resource, ok):
    assert Sim(book, tools).gather(resource).ok is ok


def test_tool_failure_names_the_tool_needed(book):
    r = Sim(book, {"wooden_pickaxe": 1}).gather("iron_ore")
    assert r.message == "gather iron_ore failed: needs stone_pickaxe or better"


def test_inventory_is_a_step_and_returns_a_detached_snapshot(book):
    sim = Sim(book, {"stick": 2})
    snap = sim.inventory().data["inv"]
    snap["stick"] = 99
    assert sim.steps == 1
    assert sim.inventory().data["inv"] == {"stick": 2}


def test_start_inventory_is_copied_not_shared(book):
    start = {"stick": 2}
    sim = Sim(book, start)
    sim.gather("oak_log")
    assert start == {"stick": 2}


def test_step_cap_refuses_further_actions_without_running_them(book):
    sim = Sim(book, step_cap=2)
    sim.gather("oak_log")
    sim.gather("oak_log")
    r = sim.gather("oak_log")
    assert not r.ok and r.step == 0 and "step cap" in r.message
    assert sim.steps == 2
    sim.step_cap = 10  # peek without the cap getting in the way
    assert sim.inventory().data["inv"] == {"oak_log": 2}


def test_log_records_every_call_in_order_including_failures(book):
    sim = Sim(book)
    sim.gather("oak_log")
    sim.gather("iron_ore")
    sim.inventory()
    assert [(r.step, r.action, r.ok) for r in sim.log] == [
        (1, "gather", True), (2, "gather", False), (3, "inventory", True),
    ]
