"""Optimal plan for a task, via an ILP (see journal/0003).

1. Prune: collect only the recipes and items that can lead to the target, plus what
   they need to run (crafting table, pickaxes, fuel).
2. Model: integer counts for every recipe run and gather; item balances; fuel; and
   yes/no "must hold one" rules for the table and pickaxes (needed, never used up).
3. Solve three times: minimise raw items gathered; then, with that fixed, minimise
   actions; then, with both fixed, minimise how many distinct items are made or gathered.
   The last one keeps plans to one wood type where it can: the sim takes "any planks"
   in `any_of` order, so a plan that mixes types can't always be replayed.
4. Order + verify: turn the counts into a sequence by repeatedly running any action
   the sim accepts. Getting stuck or missing the target is a solver bug and raises.
"""

import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import pulp

from frozen.data.recipes import Recipe, RecipeBook, strip
from frozen.sim.sim import Action, Sim, State, apply, fuel_items

BIG_M = 10_000  # upper bound on any single count, for "needs at least one" rules

log = logging.getLogger(__name__)


class Unsolvable(Exception):
    """The target cannot be obtained under the sim's rules."""


class SolverError(Exception):
    """The ILP's answer didn't replay in the sim. This is a bug in the model."""


@dataclass(frozen=True)
class Plan:
    """An optimal, verified sequence of actions."""

    target: str
    actions: tuple[Action, ...]
    raw_cost: int  # raw items gathered
    steps: int  # number of actions (info actions excluded; the optimum needs none)
    # Items whose recipe an agent that knows none must look up, in order of first use:
    # each item the plan crafts or smelts, once. A reference for `get_recipe` calls, not a
    # hard minimum (an agent with a recipe memory can beat it).
    lookups: tuple[str, ...] = ()


# --- 1. prune ----------------------------------------------------------------------

def relevant(target: str, book: RecipeBook) -> tuple[set[str], dict[str, Recipe]]:
    """Items and recipes that can play a part in making `target`."""
    items: set[str] = set()
    recipes: dict[str, Recipe] = {}
    frontier = [target]
    fuels = [item for item, _ in fuel_items(book)]
    rules = book.rules

    def add(item: str) -> None:
        if item not in items:
            items.add(item)
            frontier.append(item)

    add(target)
    while frontier:
        item = frontier.pop()
        for r in book.recipes_for(item):
            if r.id in recipes:
                continue
            recipes[r.id] = r
            for ing in r.ingredients:
                for option in ing.any_of:
                    add(option)
            if r.needs_table:
                add(rules.crafting_table)
            if r.kind == "smelt":
                for fuel in fuels:
                    add(fuel)
        if item in rules.tool_rules:
            tier = rules.pickaxe_tier[rules.tool_rules[item]]
            for pickaxe, t in rules.pickaxe_tier.items():
                if t >= tier:
                    add(pickaxe)
    return items, recipes


def max_tier_needed(item: str, book: RecipeBook) -> int:
    """Highest pickaxe tier needed by any raw item in `item`'s ingredient tree (0 if none).

    Follows recipe ingredients only (not tools or fuel). Used to stop a pickaxe from
    counting as the tool that mines its own ingredients, e.g. an iron pickaxe mining
    the iron ore it is made from.
    """
    seen = {item}
    frontier = [item]
    while frontier:
        for r in book.recipes_for(frontier.pop()):
            for ing in r.ingredients:
                for option in ing.any_of:
                    if option not in seen:
                        seen.add(option)
                        frontier.append(option)
    rules = book.rules
    tiers = [rules.pickaxe_tier[rules.tool_rules[i]] for i in seen if i in rules.tool_rules]
    return max(tiers, default=0)


# --- 2 + 3. model and solve --------------------------------------------------------

def _solve_counts(
    target: str, start: Mapping[str, int], book: RecipeBook
) -> tuple[Counter, int]:
    """Optimal action counts as a Counter of actions, plus the raw cost."""
    items, recipes = relevant(target, book)
    rules = book.rules
    # Variables are created by iterating `items`. A set's order depends on the hash seed, and
    # HiGHS breaks ties by variable order, so without sorting the plan can differ per process.
    items = sorted(items)
    prob = pulp.LpProblem("plan", pulp.LpMinimize)
    names = iter(range(10**9))

    def var(cat: str = "Integer") -> pulp.LpVariable:
        return prob.add_variable(f"v{next(names)}", lowBound=0, cat=cat)

    runs = {rid: var() for rid in recipes}                      # times each recipe runs
    gathers = {i: var() for i in items if i in book.raw_items}  # times each item is gathered
    fuel_value = {i: v for i, v in fuel_items(book) if i in items}
    burns = {i: var() for i in fuel_value}                      # fuel items burned
    choices: dict[tuple[str, int, str], pulp.LpVariable] = {}   # any-of picks

    produced: dict[str, list] = {i: [] for i in items}
    consumed: dict[str, list] = {i: [] for i in items}
    for rid, r in recipes.items():
        produced[r.output].append(r.count * runs[rid])
        for j, ing in enumerate(r.ingredients):
            if len(ing.any_of) == 1:
                consumed[ing.any_of[0]].append(ing.qty * runs[rid])
                continue
            picks = {k: var() for k in ing.any_of}
            choices.update({(rid, j, k): v for k, v in picks.items()})
            prob += pulp.lpSum(picks.values()) == ing.qty * runs[rid]
            for k, v in picks.items():
                consumed[k].append(v)
    for i, v in gathers.items():
        produced[i].append(v)
    for i, v in burns.items():
        consumed[i].append(v)

    final = {i: start.get(i, 0) + pulp.lpSum(produced[i]) - pulp.lpSum(consumed[i])
             for i in items}
    for i in items:
        prob += final[i] >= 0
    prob += final[target] >= 1

    smelts = [runs[rid] for rid, r in recipes.items() if r.kind == "smelt"]
    if smelts:
        prob += pulp.lpSum(smelts) <= pulp.lpSum(fuel_value[i] * burns[i] for i in burns)
        # The first fuel can't come out of a furnace: burn a fuel that isn't smelted
        # (planks), or start with some fuel.
        has_smelt = var("Binary")
        prob += pulp.lpSum(smelts) <= BIG_M * has_smelt
        bootstrap = [burns[i] for i in burns
                     if all(r.kind != "smelt" for r in book.recipes_for(i))]
        start_fuel = sum(start.get(i, 0) for i in fuel_value)
        prob += pulp.lpSum(bootstrap) + start_fuel >= has_smelt

    table_runs = [runs[rid] for rid, r in recipes.items() if r.needs_table]
    if table_runs:
        has_table = var("Binary")
        prob += pulp.lpSum(table_runs) <= BIG_M * has_table
        prob += final[rules.crafting_table] >= has_table

    def tier_of(raw_item: str) -> int:
        return rules.pickaxe_tier[rules.tool_rules[raw_item]] if raw_item in rules.tool_rules else 0

    for tier in sorted({tier_of(i) for i in gathers} - {0}):
        has_tier = var("Binary")
        needing = [gathers[i] for i in gathers if tier_of(i) == tier]
        prob += pulp.lpSum(needing) <= BIG_M * has_tier
        # Only pickaxes that don't need this tier themselves (or that we start with) count.
        usable = [final[p] for p in items if rules.pickaxe_tier.get(p, 0) >= tier
                  and (start.get(p, 0) > 0 or max_tier_needed(p, book) < tier)]
        prob += pulp.lpSum(usable) >= has_tier

    raw = pulp.lpSum(gathers.values())
    solver = pulp.HiGHS(msg=False, gapRel=0)  # gapRel=0: proven optimal, not "close enough"

    prob.setObjective(raw)
    if prob.solve(solver).status != pulp.LpSolveStatus.Optimal:
        raise Unsolvable(f"{target}: no plan exists under the sim's rules")
    best_raw = round(pulp.value(raw) or 0)

    prob += raw <= best_raw
    steps = raw + pulp.lpSum(runs.values())
    prob.setObjective(steps)
    if prob.solve(solver).status != pulp.LpSolveStatus.Optimal:
        raise SolverError(f"{target}: second solve failed after raw cost was fixed")
    best_steps = round(pulp.value(steps))

    prob += steps <= best_steps
    kinds = []  # 1 if the item is made or gathered at all
    for i in items:
        if produced[i]:
            made = var("Binary")
            prob += pulp.lpSum(produced[i]) <= BIG_M * made
            kinds.append(made)
    prob.setObjective(pulp.lpSum(kinds))
    if prob.solve(solver).status != pulp.LpSolveStatus.Optimal:
        raise SolverError(f"{target}: third solve failed after raw cost and steps were fixed")

    counts: Counter = Counter()
    for i, v in gathers.items():
        counts[("gather", i)] += round(v.value())
    for rid, r in recipes.items():
        n = round(runs[rid].value())
        if not n:
            continue
        if r.kind == "craft":
            counts[("craft", rid)] += n
            continue
        options = r.ingredients[0].any_of
        if len(options) == 1:
            counts[("smelt", options[0])] += n
        else:
            for k in options:
                counts[("smelt", k)] += round(choices[(rid, 0, k)].value())
    return +counts, best_raw


# --- 4. order and verify -----------------------------------------------------------

def _priority(action: Action) -> tuple:
    """Try gathers, then smelts, then crafts; alphabetical within each."""
    return ({"gather": 0, "smelt": 1, "craft": 2}[action[0]], action[1:])


def order(counts: Counter, start: Mapping[str, int], target: str, book: RecipeBook) -> list:
    """Sequence `counts` by running whatever the sim accepts next. Raises if stuck."""
    state = State.start(start)
    remaining = Counter(counts)
    plan: list[Action] = []
    log.debug("[4 order] replaying in the sim")
    while remaining:
        for action in sorted(remaining, key=_priority):
            new_state, result = apply(state, action, book, step_cap=10**9)
            if result.ok:
                state = new_state
                plan.append(action)
                log.debug("  %2d. %s %-30s inv=%s", len(plan), action[0], action[1], dict(state.inv))
                remaining[action] -= 1
                remaining = +remaining
                break
        else:
            raise SolverError(
                f"{target}: plan got stuck; left {dict(remaining)}, inventory {dict(state.inv)}"
            )
    if state.inv.get(target, 0) < 1:
        raise SolverError(f"{target}: plan replayed but the target is missing")
    return plan


def solve(target: str, start: Mapping[str, int] | None, book: RecipeBook) -> Plan:
    """The optimal, replay-verified plan for getting 1 `target` from `start`."""
    target = strip(target)
    start = {strip(k): v for k, v in (start or {}).items()}
    if start.get(target, 0) >= 1:
        return Plan(target, (), 0, 0)
    if not book.recipes_for(target) and target not in book.raw_items:
        raise Unsolvable(f"{target}: no recipe makes it and it can't be gathered")
    counts, raw_cost = _solve_counts(target, start, book)
    actions = tuple(order(counts, start, target, book))
    return Plan(target, actions, raw_cost, len(actions), lookups_for(actions, book))


def lookups_for(actions: tuple[Action, ...], book: RecipeBook) -> tuple[str, ...]:
    """Every item the actions craft or smelt, once each, in order of first use. Pure."""
    made: dict[str, None] = {}
    for name, arg in actions:
        if name == "craft":
            made[book.get(arg).output] = None
        elif name == "smelt":
            made[book.smelting_for(arg).output] = None
    return tuple(made)


# --- display -----------------------------------------------------------------------

def items_text(counts: Mapping[str, int]) -> str:
    """Display: `{'stick': 4}` -> `'4 stick'`."""
    return ", ".join(f"{n} {i}" for i, n in counts.items())


def plan_lines(plan: Plan, start: Mapping[str, int], book: RecipeBook) -> list[str]:
    """Display: the plan replayed in the sim, one line per step with what it used and made.

    Each reference lookup (`plan.lookups`) gets an unnumbered `?` line just before the
    first step that makes its item: where a cold-start agent would call `get_recipe`.
    """
    sim = Sim(book, start)
    pending = list(plan.lookups)
    lines = []
    for n, action in enumerate(plan.actions, 1):
        res = sim.do(*action)
        used, made = res.data.get("used", {}), res.data.get("made", {})
        for item in [i for i in pending if i in made]:
            lines.append(f"   ? get_recipe {item}")
            pending.remove(item)
        burned = res.data.get("burned")
        note = f" (burned {burned} as fuel)" if burned else ""
        lines.append(f"{n:3}. {action[0]:<6} {action[1]:<34} "
                     + (f"{items_text(used)} -> " if used else "") + items_text(made) + note)
    return lines


if __name__ == "__main__":  # uv run python -m frozen.solver.solver iron_pickaxe
    import sys

    logging.basicConfig(level=logging.DEBUG, format="%(message)s")
    _book = RecipeBook()
    _plan = solve(sys.argv[1] if len(sys.argv) > 1 else "wooden_pickaxe", {}, _book)
    log.info("[done] raw_cost=%d steps=%d", _plan.raw_cost, _plan.steps)
