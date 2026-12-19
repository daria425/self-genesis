import random

import pytest

from frozen.data.recipes import Ingredient, Recipe, RecipeBook
from frozen.data.worlds import (
    _change_one, changed, ingredient_tree, made_up_words, on_cycle, renamed, world,
)
from frozen.sim.rules import BASE
from frozen.sim.sim import State, apply
from frozen.solver.solver import solve


@pytest.fixture(scope="module")
def base():
    b = RecipeBook()
    b.all()
    return b


@pytest.fixture(scope="module")
def ren(base):
    return renamed(base, 18)


@pytest.fixture(scope="module")
def chg(base):
    return changed(base, 18)


def craft(rid, output, count, *ings):
    return Recipe(rid, "craft", output, count, False,
                  tuple(Ingredient(q, (i,)) for i, q in ings))


# --- made-up words -------------------------------------------------------------------

def test_made_up_words_are_one_to_one_seeded_and_never_an_original_word():
    words = ["oak", "log", "planks", "stick", "iron", "pickaxe"] * 2
    a, b = made_up_words(words, 1), made_up_words(list(reversed(words)), 1)
    assert a == b  # input order doesn't matter, only the seed
    assert len(set(a.values())) == len(a) == 6
    assert not set(a.values()) & set(words)
    assert made_up_words(words, 2) != a


# --- renamed -------------------------------------------------------------------------

def test_renamed_keeps_related_ids_related(ren):
    log, planks = ren.translate("oak_log"), ren.translate("oak_planks")
    assert log.split("_")[0] == planks.split("_")[0]
    assert log != "oak_log"


def test_renamed_shares_no_word_with_the_base_world(base, ren):
    base_words = {w for r in base.all() for i in (r.id, r.output) for w in i.split("_")}
    new_ids = {i for r in ren.book.all() for i in (r.id, r.output)} | set(ren.book.raw_items) \
        | set(ren.book.rules.pickaxe_tier) | set(ren.book.rules.tool_rules)
    assert not {w for i in new_ids for w in i.split("_")} & base_words


@pytest.mark.parametrize("target", ["iron_pickaxe", "torch"])
def test_renamed_plan_has_the_base_length_and_replays(base, ren, target):
    plan = solve(ren.translate(target), {}, ren.book)
    assert plan.steps == solve(target, {}, base).steps
    state = State.start({})
    for action in plan.actions:
        state, result = apply(state, action, ren.book)
        assert result.ok, result.message
    assert state.inv[ren.translate(target)] >= 1


def test_renamed_rules_follow_the_names(ren):
    t, rules = ren.translate, ren.book.rules
    assert rules.tool_rules[t("iron_ore")] == t("stone_pickaxe")
    assert rules.crafting_table == t("crafting_table")
    # planks still burn as fuel under their renamed tag
    state = State.start({t("raw_iron"): 1, t("oak_planks"): 1})
    _, result = apply(state, ("smelt", t("raw_iron")), ren.book)
    assert result.ok and result.data["burned"] == t("oak_planks")


# --- changed -------------------------------------------------------------------------

def test_on_cycle_finds_reversible_pairs_and_only_them():
    recipes = [craft("ingot", "ingot", 1, ("nugget", 9)), craft("nugget", "nugget", 9, ("ingot", 1)),
               craft("stick", "stick", 4, ("planks", 2))]
    assert on_cycle(recipes) == {"ingot", "nugget"}


def test_change_one_moves_exactly_one_number_and_never_below_one():
    r = craft("stick", "stick", 1, ("planks", 1))
    for seed in range(20):
        new = _change_one(r, random.Random(seed))
        numbers = [new.count, new.ingredients[0].qty]
        assert sorted(numbers) == [1, 2]  # a 1 that would go to 0 goes up instead


def test_changed_is_the_same_world_every_time(base, chg):
    again = changed(base, 18)
    assert again.book.all() == chg.book.all() and again.book.rules == chg.book.rules


def test_changed_keeps_names_and_cycles_and_changes_some_recipes(base, chg):
    base_by_id = {r.id: r for r in base.all()}
    assert base_by_id.keys() == {r.id for r in chg.book.all()}
    fixed = on_cycle(base.all())
    moved = [r for r in chg.book.all() if r != base_by_id[r.id]]
    assert moved and not {r.id for r in moved} & fixed
    for r in moved:  # one number at a time, crafting only
        old = base_by_id[r.id]
        assert r.kind == "craft"
        diffs = (r.count != old.count) + sum(a.qty != b.qty for a, b in zip(r.ingredients, old.ingredients))
        assert diffs == 1


def test_changed_fuel_all_differs_and_no_ore_needs_the_pickaxe_made_from_it(base, chg):
    rules = chg.book.rules
    assert all(rules.fuel[k] != BASE.fuel[k] and rules.fuel[k] >= 1 for k in BASE.fuel)
    for item, pickaxe in rules.tool_rules.items():
        assert item not in ingredient_tree(pickaxe, base)
        assert rules.pickaxe_tier[pickaxe] <= 3


def test_world_names(base):
    assert world("base", base).book is base
    with pytest.raises(ValueError, match="unknown world"):
        world("nether", base)


# --- tasks in a world ----------------------------------------------------------------

def test_in_world_translates_tasks_and_drops_those_out_of_band(base, ren):
    from frozen.data.worlds import World
    from frozen.tasks.tasks import TaskSpec, in_world

    specs = [TaskSpec("t1", "minecraft:iron_pickaxe", "gate", {"oak_log": 2}, ("x",)),
             TaskSpec("t2", "stick", "train"),  # 3 steps from nothing: below the band
             TaskSpec("t3", "stick", "train", {"crafting_table": 1})]  # 3 is fine with a start
    kept, dropped = in_world(specs, ren)
    assert [(k.id, k.target, dict(k.start), k.bucket, k.tags) for k in kept] == [
        ("t1", ren.translate("iron_pickaxe"), {ren.translate("oak_log"): 2}, "gate", ("x",)),
        ("t3", ren.translate("stick"), {ren.translate("crafting_table"): 1}, "train", ())]
    assert list(dropped) == ["t2"] and "outside 5-60" in dropped["t2"]
    assert in_world(specs, World("base", base, str)) == (specs, {})
