"""The mini Minecraft engine (see journal/0002 and journal/0006).

The core is a pure reducer: `apply(state, action, book) -> (new_state, result)`.
States are immutable, so any past state can be kept, replayed from, or dry-run against.
`Sim` is a thin stateful wrapper that holds the current state and the action log.

Every action costs 1 step and succeeds or fails deterministically.
"""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from frozen.data.recipes import Ingredient, Recipe, RecipeBook, expand_tag, strip
from frozen.sim.rules import STEP_CAP, Rules

Action = tuple  # ("craft", "stick"), ("inventory",), ...
Outcome = tuple[bool, str, dict[str, Any]]  # (ok, message, data) returned by each handler


def _freeze(inv: Mapping[str, int]) -> Mapping[str, int]:
    """Read-only, sorted, zero-free copy of an inventory."""
    return MappingProxyType({k: v for k, v in sorted(inv.items()) if v > 0})


@dataclass(frozen=True)
class State:
    """Everything the sim knows. Immutable: actions return a new State."""

    inv: Mapping[str, int]
    steps: int = 0
    fuel_credit: int = 0  # smelts left from fuel already burned

    @classmethod
    def start(cls, inv: Mapping[str, int] | None = None) -> "State":
        """A fresh state from a starting inventory (ids may carry the minecraft: prefix)."""
        return cls(_freeze({strip(k): v for k, v in (inv or {}).items()}))


@dataclass(frozen=True)
class ActionResult:
    """One logged action call."""

    step: int  # 1-based step number; 0 if refused by the step cap
    action: str  # "gather", "craft", ...
    args: tuple
    ok: bool
    message: str  # readable, e.g. "gather iron_ore failed: needs stone_pickaxe or better"
    data: dict[str, Any] = field(default_factory=dict)  # plain-JSON payload (journal/0007)


@dataclass
class _Work:
    """Mutable scratch copy of a State that a handler edits. Discarded if it fails."""

    inv: Counter[str] = field(default_factory=Counter)
    fuel_credit: int = 0


# --- descriptions (shared by messages and, later, the grader's trace) ------------

def describe_ingredient(ing: Ingredient) -> str:
    """'any iron_tool_materials (iron_ingot)', 'stick', or 'one of white_wool|red_wool'.

    Tags list their items, so the name alone never hides what is accepted.
    """
    if ing.tag:
        return f"any {ing.tag} ({'|'.join(ing.any_of)})"
    if len(ing.any_of) == 1:
        return ing.any_of[0]
    return "one of " + "|".join(ing.any_of)


def describe_recipe(r: Recipe) -> str:
    """One line that starts with the call that uses it, e.g.
    'craft recipe id stick: 2 x any planks (...) -> 4 stick (no table)' or
    'smelt iron_ore: 1 x iron_ore -> 1 iron_ingot (needs fuel)'.

    Craft lines name the recipe id, because craft() takes one; smelt lines name the input,
    because smelt() takes the item. Without the label, ids like dye_light_gray_wool read
    as item names.
    """
    parts = ", ".join(
        f"{i.qty} x {describe_ingredient(i)}" for i in r.ingredients)
    if r.kind == "smelt":
        source = r.ingredients[0].any_of
        call = f"smelt {source[0]}" if len(source) == 1 else "smelt one input"
        where = "needs fuel"
    else:
        call = f"craft recipe id {r.id}"
        where = "needs table" if r.needs_table else "no table"
    return f"{call}: {parts} -> {r.count} {r.output} ({where})"


def describe_routes(recipes: list[Recipe]) -> str:
    """'can be made 2 ways:' and one '  - ' line per recipe."""
    ways = "1 way" if len(recipes) == 1 else f"{len(recipes)} ways"
    lines = "\n".join("  - " + describe_recipe(r) for r in recipes)
    return f"can be made {ways}:\n{lines}"


# --- structured data (journal/0007) ----------------------------------------------
# `data` holds every fact in `message`, in plain JSON types. Successes that change the
# inventory carry {"used", "made"}; every failure carries {"reasons": [...]} plus details.

def ingredient_data(ing: Ingredient, qty: int | None = None) -> dict[str, Any]:
    """{"qty", "any_of", "tag"}; `qty` overrides the recipe amount (e.g. how many are missing)."""
    return {"qty": ing.qty if qty is None else qty, "any_of": list(ing.any_of), "tag": ing.tag}


def recipe_data(r: Recipe) -> dict[str, Any]:
    """A Recipe as a plain dict."""
    return {
        "id": r.id, "kind": r.kind, "output": r.output, "count": r.count,
        "needs_table": r.needs_table, "ingredients": [ingredient_data(i) for i in r.ingredients],
    }


def _failed(message: str, *reasons: str, **details: Any) -> Outcome:
    return False, message, {"reasons": list(reasons), **details}


# --- helpers ---------------------------------------------------------------------

def _best_pickaxe_tier(inv: Mapping[str, int], rules: Rules) -> int:
    held = (tier for tool, tier in rules.pickaxe_tier.items() if inv.get(tool, 0) > 0)
    return max(held, default=0)


def _allocate(
    inv: Mapping[str, int], recipe: Recipe
) -> tuple[Counter[str], list[tuple[int, Ingredient]]]:
    """Pick items for each ingredient in `any_of` order.

    Returns (items to consume, shortages as (how many missing, ingredient)). Ingredients
    are filled one after another from a working copy, so two never claim the same item.
    """
    available = Counter(inv)
    used: Counter[str] = Counter()
    short: list[tuple[int, Ingredient]] = []
    for ing in recipe.ingredients:
        need = ing.qty
        for item in ing.any_of:
            take = min(need, available[item])
            if take:
                available[item] -= take
                used[item] += take
                need -= take
            if not need:
                break
        if need:
            short.append((need, ing))
    return used, short


def fuel_items(book: RecipeBook) -> list[tuple[str, int]]:
    """Every fuel item with its smelts-per-item, in burn-priority order (tags expanded)."""
    items: list[tuple[str, int]] = []
    for key, value in book.rules.fuel.items():
        names = expand_tag(key[1:], book.tags) if key.startswith(
            "#") else (key,)
        items.extend((name, value) for name in names)
    return items


def _pick_fuel(inv: Mapping[str, int], book: RecipeBook, reserved: str) -> tuple[str, int] | None:
    """The first fuel in priority order that's in the inventory, not counting one `reserved`."""
    for item, value in fuel_items(book):
        if inv.get(item, 0) - (item == reserved) > 0:
            return item, value
    return None


# --- action handlers -------------------------------------------------------------
# Each handler edits a _Work copy of the state. `apply` keeps the edits only on success.

def _inventory(w: _Work, _book: RecipeBook) -> Outcome:
    snapshot = dict(sorted((k, v) for k, v in w.inv.items() if v > 0))
    fuel = f"; fuel credit: {w.fuel_credit} smelt(s)" if w.fuel_credit else ""
    return True, f"inventory: {snapshot or 'empty'}{fuel}", {
        "inv": snapshot, "fuel_credit": w.fuel_credit}


def _gather(w: _Work, book: RecipeBook, resource: str) -> Outcome:
    item = strip(resource)
    fail = f"gather {item} failed: "
    if item not in book.raw_items:
        if book.recipes_for(item):
            return _failed(fail + "it is not a raw resource; craft or smelt it instead", "not_raw")
        return _failed(fail + "unknown resource", "unknown_item")
    needed = book.rules.tool_rules.get(item)
    if needed and _best_pickaxe_tier(w.inv, book.rules) < book.rules.pickaxe_tier[needed]:
        return _failed(fail + f"needs {needed} or better", "needs_tool", min_pickaxe=needed)
    w.inv[item] += 1
    return True, f"gathered 1 {item}", {"used": {}, "made": {item: 1}}


def _get_recipe(_w: _Work, book: RecipeBook, item: str) -> Outcome:
    item = strip(item)
    recipes = book.recipes_for(item)
    if recipes and item in book.raw_items:  # a storage-loop item: gatherable, and has recipes
        needed = book.rules.tool_rules.get(item)
        tool = f"needs {needed} or better" if needed else "no tool needed"
        data = {"item": item, "raw": True, "min_pickaxe": needed,
                "recipes": [recipe_data(r) for r in recipes]}
        return True, (f"{item}: a raw resource, gather it ({tool}); "
                      f"also {describe_routes(recipes)}"), data
    if recipes:
        data = {"item": item, "raw": False, "recipes": [recipe_data(r) for r in recipes]}
        return True, f"{item} {describe_routes(recipes)}", data
    if item in book.raw_items:
        needed = book.rules.tool_rules.get(item)
        tool = f"needs {needed} or better" if needed else "no tool needed"
        data = {"item": item, "raw": True, "min_pickaxe": needed}
        return True, f"{item}: no recipe; it is a raw resource, gather it ({tool})", data
    return _failed(f"get_recipe {item} failed: unknown item", "unknown_item")


def _craft(w: _Work, book: RecipeBook, recipe_id: str) -> Outcome:
    fail = f"craft {recipe_id} failed: "
    recipe = book.get(recipe_id)
    if recipe is None:
        return _failed(fail + "unknown recipe id; use get_recipe(item) to list ids",
                       "unknown_recipe")
    if recipe.kind == "smelt":
        source = recipe.ingredients[0].any_of[0]
        return _failed(fail + f"it is a smelting recipe; use smelt({source})",
                       "is_smelt", source=source)

    used, short = _allocate(w.inv, recipe)
    problems, reasons = [], []
    table = book.rules.crafting_table
    if recipe.needs_table and w.inv[table] < 1:
        problems.append(f"needs a {table}")
        reasons.append("needs_table")
    if short:
        problems.append("missing " + ", ".join(
            f"{n} x {describe_ingredient(ing)}" for n, ing in short))
        reasons.append("missing")
    if problems:
        return _failed(fail + "; ".join(problems), *reasons,
                       missing=[ingredient_data(ing, n) for n, ing in short])

    w.inv.subtract(used)
    w.inv[recipe.output] += recipe.count
    used_text = ", ".join(f"{n} {item}" for item, n in used.items())
    data = {"used": dict(used), "made": {recipe.output: recipe.count}}
    return True, f"crafted {recipe.count} {recipe.output} (used {used_text})", data


def _smelt(w: _Work, book: RecipeBook, item: str) -> Outcome:
    item = strip(item)
    fail = f"smelt {item} failed: "
    recipe = book.smelting_for(item)
    if recipe is None:
        return _failed(fail + "it cannot be smelted", "not_smeltable")

    fuel = None if w.fuel_credit else _pick_fuel(w.inv, book, reserved=item)
    problems, reasons, missing = [], [], []
    if w.inv[item] < 1:
        problems.append(f"missing 1 x {item}")
        reasons.append("missing")
        missing.append({"qty": 1, "any_of": [item], "tag": None})
    if not w.fuel_credit and fuel is None:
        problems.append("no fuel (coal, charcoal or any planks)")
        reasons.append("no_fuel")
    if problems:
        return _failed(fail + "; ".join(problems), *reasons, missing=missing)

    burned = None
    if fuel is not None:
        burned, value = fuel
        w.inv[burned] -= 1
        w.fuel_credit += value
    w.fuel_credit -= 1
    w.inv[item] -= 1
    w.inv[recipe.output] += recipe.count

    burn_text = f"burned 1 {burned}, " if burned else ""
    message = (f"smelted 1 {item} into {recipe.count} {recipe.output} "
               f"({burn_text}{w.fuel_credit} smelt(s) of fuel left)")
    used = {item: 1}
    if burned:
        used[burned] = used.get(burned, 0) + 1
    data = {"used": used, "made": {recipe.output: recipe.count},
            "burned": burned, "fuel_credit": w.fuel_credit}
    return True, message, data


HANDLERS: dict[str, Callable[..., Outcome]] = {
    "inventory": _inventory,
    "gather": _gather,
    "get_recipe": _get_recipe,
    "craft": _craft,
    "smelt": _smelt,
}


# --- the reducer -----------------------------------------------------------------

def apply(
    state: State, action: Action, book: RecipeBook, step_cap: int = STEP_CAP
) -> tuple[State, ActionResult]:
    """Run one action against `state`. Never mutates `state`; returns the next one.

    A refused action (step cap) returns the same state. Any other call costs a step,
    including failures, unknown actions and bad arguments. Only successes change the
    inventory or fuel credit.
    """
    name, args = action[0], tuple(action[1:])
    if state.steps >= step_cap:
        message = f"{name} refused: step cap of {step_cap} reached"
        data = {"reasons": ["step_cap"], "step_cap": step_cap}
        return state, ActionResult(0, name, args, False, message, data)

    step = state.steps + 1
    handler = HANDLERS.get(name)
    work = _Work(Counter(state.inv), state.fuel_credit)
    if handler is None:
        ok, message, data = _failed(f"unknown action {name!r}", "unknown_action")
    else:
        try:
            ok, message, data = handler(work, book, *args)
        except TypeError:
            ok, message, data = _failed(f"{name} failed: wrong arguments {args!r}", "bad_args")

    if ok:
        new_state = State(_freeze(work.inv), step, work.fuel_credit)
    else:
        new_state = replace(state, steps=step)
    return new_state, ActionResult(step, name, args, ok, message, data)


# --- stateful wrapper ------------------------------------------------------------

class Sim:
    """Holds the current State and the log. Each method is one `apply` call."""

    def __init__(
        self, book: RecipeBook, start: Mapping[str, int] | None = None, step_cap: int = STEP_CAP
    ):
        self.book = book
        self.step_cap = step_cap
        self.state = State.start(start)
        self.log: list[ActionResult] = []

    @property
    def steps(self) -> int:
        """Steps used so far."""
        return self.state.steps

    @property
    def capped(self) -> bool:
        """True once the step cap is reached; further actions are refused."""
        return self.state.steps >= self.step_cap

    def do(self, *action: str) -> ActionResult:
        """Run any action by name, e.g. sim.do("craft", "stick")."""
        self.state, result = apply(
            self.state, action, self.book, self.step_cap)
        self.log.append(result)
        return result

    def inventory(self) -> ActionResult:
        """Show the inventory. Costs a step; `data` is a detached snapshot."""
        return self.do("inventory")

    def gather(self, resource: str) -> ActionResult:
        """Add 1 of a raw resource, if the held pickaxe is good enough."""
        return self.do("gather", resource)

    def get_recipe(self, item: str) -> ActionResult:
        """List every recipe that makes `item`, with ids. `data` is the list of Recipes."""
        return self.do("get_recipe", item)

    def craft(self, recipe_id: str) -> ActionResult:
        """Run one crafting recipe once. Ingredients are taken in `any_of` order."""
        return self.do("craft", recipe_id)

    def smelt(self, item: str) -> ActionResult:
        """Smelt 1 `item`, burning fuel only when the fuel credit is used up."""
        return self.do("smelt", item)


# if __name__ == "__main__":
#     from frozen.data.recipes import RecipeBook
#     book = RecipeBook()
#     sim = Sim(book, {"minecraft:planks": 1})
#     print(sim.get_recipe("gold_nugget"))
