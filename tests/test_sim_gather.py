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


@pytest.mark.parametrize("item, too_weak, enough", [
    ("raw_iron", "wooden_pickaxe", "stone_pickaxe"),
    ("raw_copper", "wooden_pickaxe", "stone_pickaxe"),
    ("raw_gold", "stone_pickaxe", "iron_pickaxe"),
])
def test_raw_ores_from_storage_loops_need_the_same_tier_as_their_ore(book, item, too_weak, enough):
    assert not Sim(book, {too_weak: 1}).gather(item).ok
    assert Sim(book, {enough: 1}).gather(item).data["made"] == {item: 1}


def test_wheat_breaks_the_hay_loop_and_is_gatherable_bare_handed(book):
    assert Sim(book).gather("wheat").ok


def test_storage_block_side_of_a_loop_stays_craft_only(book):
    r = Sim(book, {"iron_pickaxe": 1}).gather("raw_gold_block")
    assert not r.ok and r.data["reasons"] == ["not_raw"]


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


def test_every_stone_tool_material_needs_a_pickaxe(book):
    # otherwise a stone pickaxe can be made bare-handed and the wooden tier is skipped
    # (blackstone did this until it got a tool rule)
    materials = {o for r in book.recipes_for("stone_pickaxe") for i in r.ingredients
                 if i.tag == "stone_tool_materials" for o in i.any_of}
    assert materials
    for m in sorted(materials):
        assert not Sim(book).gather(m).ok, m
        assert Sim(book, {"wooden_pickaxe": 1}).gather(m).ok, m
