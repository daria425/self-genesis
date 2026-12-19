import pytest

from frozen.data.recipes import RecipeBook
from frozen.sim.rules import TOOL_RULES, Rules
from frozen.sim.sim import State, apply
from frozen.solver.solver import Unsolvable, lookups_for, max_tier_needed, solve


@pytest.fixture(scope="module")
def book():
    b = RecipeBook()
    b.all()
    return b


def replay(plan, start, book):
    state = State.start(start)
    for action in plan.actions:
        state, result = apply(state, action, book)
        assert result.ok, result.message
    return state


def test_wooden_pickaxe_from_nothing_matches_hand_count(book):
    # 9 planks needed (table 4, pickaxe 3, sticks 2) -> 3 logs; 3 gathers + 3 plank
    # crafts + stick + table + pickaxe = 9 steps
    plan = solve("wooden_pickaxe", {}, book)
    assert (plan.raw_cost, plan.steps) == (3, 9)


@pytest.mark.parametrize("target", ["wooden_pickaxe", "iron_pickaxe", "torch"])
def test_plans_replay_in_the_sim_and_reach_the_target(book, target):
    plan = solve(target, {}, book)
    assert replay(plan, {}, book).inv.get(target, 0) >= 1
    assert plan.steps == len(plan.actions)
    assert plan.raw_cost == sum(1 for a in plan.actions if a[0] == "gather")


def test_cheaper_alternative_recipe_is_chosen_from_start_inventory(book):
    start = {"iron_block": 1, "crafting_table": 1, "stick": 2}
    plan = solve("iron_pickaxe", start, book)
    assert plan.actions == (("craft", "iron_ingot_from_iron_block"), ("craft", "iron_pickaxe"))
    assert plan.raw_cost == 0


def test_target_already_held_needs_no_actions(book):
    assert solve("stick", {"stick": 1}, book).actions == ()


def test_item_nothing_can_make_is_unsolvable(book):
    with pytest.raises(Unsolvable):
        solve("netherite_pickaxe", {}, book)  # smithing only, which we dropped


def test_pickaxe_is_not_used_to_mine_its_own_ore(book):
    # regression: the ILP once counted the iron pickaxe being built as the tool for its iron
    actions = solve("iron_pickaxe", {}, book).actions
    # any stone-tier source (iron_ore, raw_iron, deepslate_iron_ore...): the tie is arbitrary
    first_iron = next(i for i, a in enumerate(actions)
                      if a[0] == "gather" and TOOL_RULES.get(a[1]) == "stone_pickaxe")
    assert ("craft", "stone_pickaxe") in actions[:first_iron]


def test_first_fuel_cannot_come_out_of_the_furnace(book):
    # regression guard: coal can't fuel the smelt that produces it, so a plank is burned
    # first: gather coal_ore + a log, craft planks, smelt = 2 raw, 4 steps
    plan = solve("coal", {"wooden_pickaxe": 1}, book)
    assert (plan.raw_cost, plan.steps) == (2, 4)


def test_starting_fuel_counts_as_bootstrap(book):
    plan = solve("iron_ingot", {"iron_ore": 1, "coal": 1}, book)
    assert plan.actions == (("smelt", "iron_ore"),)


@pytest.mark.parametrize(
    "item, tier",
    [("wooden_pickaxe", 0), ("diamond_pickaxe", 3)],
)
def test_max_tier_needed_follows_ingredients(book, item, tier):
    assert max_tier_needed(item, book) == tier


def test_plan_is_the_same_under_any_hash_seed():
    """Set order depends on PYTHONHASHSEED and HiGHS breaks ties by variable order, so an
    unsorted model gave different plans per process (nether_brick_fence even failed under
    some seeds). Each seed needs its own process."""
    import os
    import subprocess
    import sys

    code = ("from frozen.data.recipes import RecipeBook; from frozen.solver.solver import solve;"
            "print(solve('nether_brick_fence', {}, RecipeBook()).actions)")
    plans = {
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": seed}).stdout.splitlines()[-1]
        for seed in ("0", "1", "2", "3")
    }
    assert len(plans) == 1


def test_lookups_are_each_crafted_or_smelted_item_once_in_order_of_first_use(book):
    actions = (("gather", "oak_log"), ("craft", "oak_planks"), ("craft", "oak_planks"),
               ("craft", "stick"), ("smelt", "raw_iron"), ("craft", "stick"))
    assert lookups_for(actions, book) == ("oak_planks", "stick", "iron_ingot")


def test_solved_plan_carries_its_lookups(book):
    plan = solve("stick", {}, book)
    assert plan.lookups == lookups_for(plan.actions, book) and "stick" in plan.lookups


def test_rules_on_the_book_drive_the_sim_and_the_solver(book):
    # A world where iron needs no pickaxe: the sim lets you gather it bare-handed, and the
    # optimal plan for an iron ingot skips the whole pickaxe chain.
    easy = {k: v for k, v in TOOL_RULES.items() if k not in ("iron_ore", "raw_iron")}
    world = RecipeBook(rules=Rules(tool_rules=easy))
    _, base_gather = apply(State.start({}), ("gather", "iron_ore"), book)
    _, easy_gather = apply(State.start({}), ("gather", "iron_ore"), world)
    assert not base_gather.ok and easy_gather.ok

    base_plan, easy_plan = solve("iron_ingot", {}, book), solve("iron_ingot", {}, world)
    assert any(a[1].endswith("_pickaxe") for a in base_plan.actions)
    assert not any(a[1].endswith("_pickaxe") for a in easy_plan.actions)
    assert easy_plan.steps < base_plan.steps
    assert replay(easy_plan, {}, world).inv.get("iron_ingot", 0) >= 1


def test_rules_reject_a_tool_rule_naming_a_pickaxe_with_no_tier():
    with pytest.raises(ValueError, match="no tier"):
        Rules(tool_rules={"iron_ore": "bronze_pickaxe"})
