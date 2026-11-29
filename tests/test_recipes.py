import pytest

from frozen.data.recipes import Ingredient, RecipeBook, Skip, expand_tag, normalise_recipe

TAGS = {
    "planks": {"values": ["minecraft:oak_planks", "minecraft:birch_planks"]},
    "logs": {"values": ["#minecraft:oak_logs", "minecraft:birch_log"]},
    "oak_logs": {"values": ["minecraft:oak_log", "minecraft:oak_wood"]},
    "loop_a": {"values": ["#minecraft:loop_b"]},
    "loop_b": {"values": ["#minecraft:loop_a"]},
    "dupes": {"values": ["minecraft:oak_log", "#minecraft:oak_logs"]},
}
PLANKS = ("oak_planks", "birch_planks")


def shaped(pattern, key, result="minecraft:thing", count=None):
    res = {"id": result} | ({"count": count} if count else {})
    return {"type": "minecraft:crafting_shaped", "pattern": pattern, "key": key, "result": res}


def shapeless(ingredients, result="minecraft:thing"):
    return {"type": "minecraft:crafting_shapeless", "ingredients": ingredients, "result": {"id": result}}


# --- shaped: grid -> counts ---------------------------------------------------

def test_beehive_counts_each_symbol_across_rows():
    raw = shaped(["PPP", "HHH", "PPP"], {"H": "minecraft:honeycomb", "P": "#minecraft:planks"})
    r = normalise_recipe("beehive", raw, TAGS)
    assert r.ingredients == (Ingredient(6, PLANKS, "planks"), Ingredient(3, ("honeycomb",)))


def test_spaces_in_pattern_are_empty_cells():
    raw = shaped(["XX", "X#", " #"], {"#": "minecraft:stick", "X": "minecraft:iron_ingot"})
    r = normalise_recipe("iron_axe", raw, TAGS)
    assert {i.any_of: i.qty for i in r.ingredients} == {("iron_ingot",): 3, ("stick",): 2}


def test_two_symbols_with_same_items_are_merged():
    raw = shaped(["AB"], {"A": "minecraft:stick", "B": "minecraft:stick"})
    assert normalise_recipe("x", raw, TAGS).ingredients == (Ingredient(2, ("stick",)),)


def test_pattern_symbol_missing_from_key_is_an_error():
    with pytest.raises(ValueError, match="not in key"):
        normalise_recipe("x", shaped(["AZ"], {"A": "minecraft:stick"}), TAGS)


@pytest.mark.parametrize(
    "pattern, needs_table",
    [
        (["#"], False),            # 1x1
        (["##", "##"], False),     # 2x2 fits in hand
        (["X", "#", "Y"], True),   # arrow: 1 wide but 3 tall
        (["###"], True),           # 3 wide, 1 tall
    ],
)
def test_shaped_table_rule_uses_larger_grid_side(pattern, needs_table):
    key = {c: "minecraft:stick" for c in "#XY"}
    assert normalise_recipe("x", shaped(pattern, key), TAGS).needs_table is needs_table


# --- shapeless ----------------------------------------------------------------

def test_shapeless_repeated_entries_are_counted():
    r = normalise_recipe("x", shapeless(["minecraft:sugar", "minecraft:egg", "minecraft:sugar"]), TAGS)
    assert {i.any_of: i.qty for i in r.ingredients} == {("sugar",): 2, ("egg",): 1}


def test_shapeless_specific_item_is_not_widened_to_tag():
    # bamboo button takes bamboo planks only, not any plank
    r = normalise_recipe("bamboo_button", shapeless(["minecraft:bamboo_planks"]), TAGS)
    assert r.ingredients == (Ingredient(1, ("bamboo_planks",)),)


@pytest.mark.parametrize("n, needs_table", [(4, False), (5, True)])
def test_shapeless_needs_table_above_four_ingredients(n, needs_table):
    r = normalise_recipe("x", shapeless(["minecraft:stick"] * n), TAGS)
    assert r.needs_table is needs_table


# --- smelting -----------------------------------------------------------------

def test_smelting_is_one_in_no_table():
    raw = {"type": "minecraft:smelting", "ingredient": "minecraft:raw_iron",
           "result": {"id": "minecraft:iron_ingot"}, "cookingtime": 200}
    r = normalise_recipe("x", raw, TAGS)
    assert (r.kind, r.output, r.count, r.needs_table) == ("smelt", "iron_ingot", 1, False)
    assert r.ingredients == (Ingredient(1, ("raw_iron",)),)


# --- result -------------------------------------------------------------------

def test_count_defaults_to_one_and_reads_explicit_count():
    key = {"#": "#minecraft:planks"}
    assert normalise_recipe("x", shaped(["#"], key), TAGS).count == 1
    assert normalise_recipe("x", shaped(["#", "#"], key, count=4), TAGS).count == 4


def test_result_components_are_ignored():
    raw = shapeless(["minecraft:bowl"], result="minecraft:suspicious_stew")
    raw["result"]["components"] = {"minecraft:suspicious_stew_effects": [{"id": "minecraft:nausea"}]}
    r = normalise_recipe("x", raw, TAGS)
    assert (r.output, r.count) == ("suspicious_stew", 1)


def test_dropped_type_is_skipped():
    with pytest.raises(Skip, match="dropped type"):
        normalise_recipe("x", {"type": "minecraft:stonecutting", "result": {"id": "minecraft:x"}}, TAGS)


# --- ingredients and tags -----------------------------------------------------

def test_list_ingredient_means_any_of_and_has_no_tag():
    r = normalise_recipe("x", shapeless([["minecraft:white_wool", "minecraft:red_wool"]]), TAGS)
    assert r.ingredients == (Ingredient(1, ("white_wool", "red_wool")),)


def test_nested_tags_expand_recursively():
    assert expand_tag("logs", TAGS) == ("oak_log", "oak_wood", "birch_log")


def test_tag_expansion_dedupes_items_reached_twice():
    assert expand_tag("dupes", TAGS) == ("oak_log", "oak_wood")


def test_tag_cycle_is_an_error():
    with pytest.raises(ValueError, match="cycle"):
        expand_tag("loop_a", TAGS)


def test_unknown_tag_is_skipped_not_crashed():
    with pytest.raises(Skip, match="unknown tag"):
        normalise_recipe("x", shapeless(["#minecraft:nope"]), TAGS)


# --- real snapshot ------------------------------------------------------------

@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_real_snapshot_only_skips_for_expected_reasons(book):
    book.all()
    unexpected = {k: v for k, v in book.skipped.items() if not v.startswith("dropped type")}
    assert unexpected == {}


def test_real_snapshot_iron_ingot_has_smelt_and_craft_routes_but_no_blasting(book):
    ids = {r.id for r in book.recipes_for("minecraft:iron_ingot")}
    assert "iron_ingot_from_smelting_raw_iron" in ids
    assert "iron_ingot_from_nuggets" in ids
    assert not any("blasting" in i for i in ids)


def test_raw_material_has_no_recipes(book):
    assert book.recipes_for("honeycomb") == []


def test_every_unstartable_loop_has_exactly_one_gatherable_base_item(book):
    from frozen.data.recipes import GATHERABLE_LOOP_ITEMS
    loops = book.loop_items - {i for i in book.loop_items if i.endswith("_smithing_template")}
    assert GATHERABLE_LOOP_ITEMS <= loops
    # every other loop item is the storage side, made from one of the base items
    for item in loops - GATHERABLE_LOOP_ITEMS:
        made_from = {k for r in book.recipes_for(item) for ing in r.ingredients for k in ing.any_of}
        assert made_from & GATHERABLE_LOOP_ITEMS, item
    assert GATHERABLE_LOOP_ITEMS <= book.raw_items
    assert not (loops - GATHERABLE_LOOP_ITEMS) & book.raw_items
