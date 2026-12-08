import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.sim import Sim


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


# --- get_recipe ---------------------------------------------------------------

def test_get_recipe_lists_every_route_with_ids_and_costs_a_step(book):
    sim = Sim(book)
    r = sim.get_recipe("iron_ingot")
    ids = {rec["id"] for rec in r.data["recipes"]}
    assert r.ok and sim.steps == 1
    assert {"iron_ingot_from_nuggets", "iron_ingot_from_smelting_iron_ore"} <= ids
    assert r.message.startswith("iron_ingot can be made 5 ways:\n")
    craft = "  - craft recipe id iron_ingot_from_nuggets: 9 x iron_nugget -> 1 iron_ingot (needs table)"
    smelt = "  - smelt iron_ore: 1 x iron_ore -> 1 iron_ingot (needs fuel)"
    assert craft in r.message and smelt in r.message
    # the smelt line names the input smelt() takes, never the recipe id craft() would reject
    assert "iron_ingot_from_smelting_iron_ore" not in r.message


def test_get_recipe_labels_an_id_that_looks_like_an_item(book):
    # dye_light_gray_wool is not an item; unlabelled, lfm passed it to get_recipe (s15)
    r = Sim(book).get_recipe("light_gray_wool")
    assert r.message.startswith("light_gray_wool can be made 1 way:\n  - craft recipe id dye_light_gray_wool: ")


def test_get_recipe_smelt_with_several_inputs_says_one_input(book):
    r = Sim(book).get_recipe("glass")
    assert "  - smelt one input: 1 x any smelts_to_glass (sand|red_sand) -> 1 glass (needs fuel)" in r.message


@pytest.mark.parametrize(
    "item, pickaxe, tool",
    [("oak_log", None, "no tool needed"),
     ("nether_gold_ore", "wooden_pickaxe", "needs wooden_pickaxe or better"),
     ("gold_ore", "iron_pickaxe", "needs iron_pickaxe or better")],
)
def test_get_recipe_on_raw_item_says_gather_and_which_tool(book, item, pickaxe, tool):
    # without the tool, ores that smelt to the same thing look identical
    r = Sim(book).get_recipe(item)
    assert r.ok and r.data == {"item": item, "raw": True, "min_pickaxe": pickaxe}
    assert r.message == f"{item}: no recipe; it is a raw resource, gather it ({tool})"


def test_get_recipe_on_a_loop_item_says_raw_with_its_tool_and_still_lists_recipes(book):
    r = Sim(book).get_recipe("raw_gold")
    assert r.data["raw"] is True and r.data["min_pickaxe"] == "iron_pickaxe"
    assert [x["id"] for x in r.data["recipes"]] == ["raw_gold"]
    assert "gather it (needs iron_pickaxe or better)" in r.message


def test_get_recipe_lists_the_items_a_tag_accepts(book):
    r = Sim(book).get_recipe("iron_pickaxe")
    assert "3 x any iron_tool_materials (iron_ingot)" in r.message


def test_get_recipe_on_unknown_item_fails(book):
    assert not Sim(book).get_recipe("unobtainium").ok


# --- craft: success -----------------------------------------------------------

def test_one_log_makes_four_planks(book):
    sim = Sim(book, {"oak_log": 1})
    r = sim.craft("oak_planks")
    assert r.ok and r.data == {"used": {"oak_log": 1}, "made": {"oak_planks": 4}}
    assert sim.inventory().data["inv"] == {"oak_planks": 4}


def test_mixed_planks_are_used_in_list_order(book):
    # stick takes 2 x any planks; oak comes before birch in the planks tag
    sim = Sim(book, {"oak_planks": 1, "birch_planks": 3})
    r = sim.craft("stick")
    assert r.ok and r.data["used"] == {"oak_planks": 1, "birch_planks": 1}
    assert sim.inventory().data["inv"] == {"birch_planks": 2, "stick": 4}


def test_crafting_table_is_required_but_not_consumed(book):
    start = {"iron_ingot": 3, "stick": 2, "crafting_table": 1}
    sim = Sim(book, start)
    assert sim.craft("iron_pickaxe").ok
    assert sim.inventory().data["inv"] == {"crafting_table": 1, "iron_pickaxe": 1}


def test_small_recipe_needs_no_table(book):
    assert Sim(book, {"oak_planks": 2}).craft("stick").ok


def test_named_recipe_is_the_one_used(book):
    sim = Sim(book, {"iron_nugget": 9, "crafting_table": 1})  # 9 nuggets = 3x3 grid
    assert not sim.craft("iron_ingot_from_iron_block").ok  # has nuggets, not a block
    assert sim.craft("iron_ingot_from_nuggets").ok


# --- craft: failures ----------------------------------------------------------

def test_missing_ingredients_are_counted_and_inventory_is_untouched(book):
    sim = Sim(book, {"oak_planks": 1})
    r = sim.craft("stick")
    assert r.message.startswith("craft stick failed: missing 1 x any planks (oak_planks|")
    assert sim.inventory().data["inv"] == {"oak_planks": 1}


def test_missing_table_and_ingredients_are_reported_together(book):
    r = Sim(book, {"iron_ingot": 3, "stick": 1}).craft("iron_pickaxe")
    assert r.message == "craft iron_pickaxe failed: needs a crafting_table; missing 1 x stick"


def test_unknown_recipe_id_points_to_get_recipe(book):
    r = Sim(book).craft("iron_ingot")  # an item, not a recipe id
    assert not r.ok and "get_recipe" in r.message


def test_smelting_recipe_cannot_be_crafted(book):
    r = Sim(book, {"iron_ore": 1}).craft("iron_ingot_from_smelting_iron_ore")
    assert r.message == ("craft iron_ingot_from_smelting_iron_ore failed: "
                         "it is a smelting recipe; use smelt(iron_ore)")
