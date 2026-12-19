"""World variants: the base world, renamed, and changed rules (ADR-0018 step 2).

A world is a recipe book (recipes, fuel tags, rules) plus `translate`, which maps a base
item id to its id in this world, so the same tasks can be set in it. Variants are built from
the base book by pure, seeded functions. Changed worlds are eval-only; Meta Agent sessions
stay on `base`.

- `renamed`: every word of every id (items, recipes, tags, pickaxes, fuel) maps to a made-up
  word, the same word everywhere, so `oak_log` / `oak_planks` stay visibly related. Same
  structure, so every task maps one to one with the same optimal plan length.
- `changed`: original names, different numbers. Some craft yields and ingredient counts move
  by one, some gather rules move one pickaxe tier, and every fuel value changes. Memorised
  facts are now wrong, not just unknown.
"""

import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from frozen.data.recipes import Ingredient, Recipe, RecipeBook, expand_tag
from frozen.sim.rules import Rules

WORLDS = ("base", "renamed", "changed")
SEED = 18  # fixed: a world is the same every time it is built (ADR-0018)

# `changed`: how often a craft recipe changes one number (its yield or one ingredient count).
CHANGE_P = 0.3
# `changed`: how often a gather rule moves one pickaxe tier, and the highest tier it may need.
TIER_P = 0.3
MAX_TIER = 3  # iron; asking for diamond would make iron a loop (iron needs diamond needs iron)

_ONSETS = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
           "br", "dr", "fl", "gr", "kl", "pr", "sk", "st", "tr")
_VOWELS = ("a", "e", "i", "o", "u")
_CODAS = ("", "k", "l", "m", "n", "r", "s", "t", "sk", "rv", "nd")


@dataclass(frozen=True)
class World:
    name: str
    book: RecipeBook
    translate: Callable[[str], str]  # base item id -> this world's id


def world(name: str, base: RecipeBook | None = None) -> World:
    """The named world, built from `base` (default: the raw snapshot)."""
    base = base or RecipeBook()
    if name == "base":
        return World("base", base, lambda item: item)
    if name == "renamed":
        return renamed(base, SEED)
    if name == "changed":
        return changed(base, SEED)
    raise ValueError(f"unknown world {name!r}; one of {', '.join(WORLDS)}")


# --- renamed -------------------------------------------------------------------------

def made_up_words(words: list[str], seed: int) -> dict[str, str]:
    """A seeded one-to-one map from each word to a new made-up word. Pure.

    New words never equal an original word, so no id keeps a real word by accident.
    """
    rng = random.Random(seed)
    taken = set(words)
    out: dict[str, str] = {}
    for word in sorted(set(words)):
        while True:
            new = rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
            if rng.random() < 0.4:
                new += rng.choice(_VOWELS) + rng.choice(_CODAS)
            if new not in taken:
                break
        taken.add(new)
        out[word] = new
    return out


def _base_fuel_tags(base: RecipeBook) -> dict[str, tuple[str, ...]]:
    """Each fuel tag of the base rules, expanded: {"planks": ("oak_planks", ...)}."""
    return {key[1:]: expand_tag(key[1:], base.tags)
            for key in base.rules.fuel if key.startswith("#")}


def renamed(base: RecipeBook, seed: int) -> World:
    """The base world with every word of every id replaced by a made-up word. Pure."""
    rules, fuel_tags = base.rules, _base_fuel_tags(base)
    ids = set(base.raw_items) | set(rules.pickaxe_tier) | set(rules.tool_rules) \
        | {rules.crafting_table} | {k.lstrip("#") for k in rules.fuel} | set(fuel_tags)
    for r in base.all():
        ids |= {r.id, r.output}
        for ing in r.ingredients:
            ids |= set(ing.any_of) | ({ing.tag} if ing.tag else set())
    words = made_up_words([w for i in ids for w in i.split("_")], seed)

    def tr(item: str) -> str:
        return "_".join(words[w] for w in item.split("_"))

    def tr_fuel(key: str) -> str:
        return "#" + tr(key[1:]) if key.startswith("#") else tr(key)

    recipes = [replace(r, id=tr(r.id), output=tr(r.output), ingredients=tuple(
        Ingredient(i.qty, tuple(map(tr, i.any_of)), tr(i.tag) if i.tag else None)
        for i in r.ingredients)) for r in base.all()]
    new_rules = Rules(
        pickaxe_tier={tr(p): t for p, t in rules.pickaxe_tier.items()},
        tool_rules={tr(i): tr(p) for i, p in rules.tool_rules.items()},
        fuel={tr_fuel(k): v for k, v in rules.fuel.items()},
        crafting_table=tr(rules.crafting_table),
    )
    tags = {tr(t): {"values": [tr(i) for i in items]} for t, items in fuel_tags.items()}
    book = RecipeBook.built(recipes, tags, new_rules, map(tr, base.loop_gatherable))
    return World("renamed", book, tr)


# --- changed -------------------------------------------------------------------------

def on_cycle(recipes: list[Recipe]) -> set[str]:
    """Ids of recipes whose output can be turned back into one of their ingredients. Pure.

    Changing a number on a cycle (9 nuggets -> 1 ingot -> 9 nuggets) can make it give out
    more than it takes, which would let a plan make items from nothing.
    """
    uses: dict[str, set[str]] = {}  # item -> items made from it
    for r in recipes:
        for ing in r.ingredients:
            for item in ing.any_of:
                uses.setdefault(item, set()).add(r.output)
    reach: dict[str, set[str]] = {}

    def reachable(item: str) -> set[str]:
        if item not in reach:
            seen, frontier = set(), [item]
            while frontier:
                for nxt in uses.get(frontier.pop(), ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        frontier.append(nxt)
            reach[item] = seen
        return reach[item]

    return {r.id for r in recipes
            if any(item in reachable(r.output) or item == r.output
                   for ing in r.ingredients for item in ing.any_of)}


def _change_one(r: Recipe, rng: random.Random) -> Recipe:
    """`r` with its yield or one ingredient count moved by one (never below 1)."""
    slots = len(r.ingredients) + 1  # slot 0 is the yield
    for slot in rng.sample(range(slots), slots):
        old = r.count if slot == 0 else r.ingredients[slot - 1].qty
        new = max(1, old + rng.choice((-1, 1)))
        if new == old:
            new = old + 1  # a 1 that couldn't go down goes up
        if slot == 0:
            return replace(r, count=new)
        ings = list(r.ingredients)
        ings[slot - 1] = replace(ings[slot - 1], qty=new)
        return replace(r, ingredients=tuple(ings))
    return r


def ingredient_tree(item: str, book: RecipeBook) -> set[str]:
    """Every item any recipe for `item` can use, all the way down (not tools or fuel)."""
    seen: set[str] = set()
    frontier = [item]
    while frontier:
        for r in book.recipes_for(frontier.pop()):
            for ing in r.ingredients:
                for option in ing.any_of:
                    if option not in seen:
                        seen.add(option)
                        frontier.append(option)
    return seen


def changed(base: RecipeBook, seed: int) -> World:
    """The base world with some numbers changed: yields, counts, tiers, fuel. Pure.

    Each recipe and rule gets its own seeded draw (keyed by its id), so the change to one
    doesn't depend on what else is in the book. Recipes on a cycle are left alone.
    """
    def rng_for(key: str) -> random.Random:
        return random.Random(f"{seed}:{key}")

    base_recipes = base.all()
    fixed = on_cycle(base_recipes)
    recipes = []
    for r in base_recipes:
        rng = rng_for(r.id)
        # smelting stays one in, one out
        if r.kind == "craft" and r.id not in fixed and rng.random() < CHANGE_P:
            r = _change_one(r, rng)
        recipes.append(r)

    rules = base.rules
    by_tier: dict[int, str] = {}
    for pickaxe, tier in rules.pickaxe_tier.items():
        by_tier.setdefault(tier, pickaxe)  # the first named pickaxe of each tier
    made_from = {p: ingredient_tree(p, base) for p in rules.pickaxe_tier}
    tool_rules = {}
    for item, pickaxe in rules.tool_rules.items():
        rng = rng_for(f"tool:{item}")
        tier = rules.pickaxe_tier[pickaxe]
        if rng.random() < TIER_P:
            new = min(MAX_TIER, max(0, tier + rng.choice((-1, 1))))
            # No ore may need the pickaxe made from it (iron ore needing an iron pickaxe).
            if not any(item in made_from[p] for p, t in rules.pickaxe_tier.items() if t == new):
                tier = new
        if tier:
            tool_rules[item] = by_tier[tier]
    fuel = {}
    for key, value in rules.fuel.items():
        step = max(1, value // 4)
        fuel[key] = max(1, value + rng_for(f"fuel:{key}").choice((-step, step)))
        if fuel[key] == value:  # a 1 that couldn't go down goes up
            fuel[key] = value + step

    new_rules = Rules(pickaxe_tier=rules.pickaxe_tier, tool_rules=tool_rules, fuel=fuel,
                      crafting_table=rules.crafting_table)
    tags = {t: {"values": list(items)} for t, items in _base_fuel_tags(base).items()}
    book = RecipeBook.built(recipes, tags, new_rules, base.loop_gatherable)
    return World("changed", book, lambda item: item)


def differences(base: RecipeBook, other: RecipeBook) -> Mapping[str, int]:
    """How many recipes, gather rules and fuels differ between two same-named books. Pure."""
    other_by_id = {r.id: r for r in other.all()}
    recipes = sum(other_by_id.get(r.id) != r for r in base.all())
    keys = set(base.rules.tool_rules) | set(other.rules.tool_rules)
    tools = sum(base.rules.tool_rules.get(k) != other.rules.tool_rules.get(k) for k in keys)
    fuel = sum(base.rules.fuel.get(k) != other.rules.fuel.get(k) for k in base.rules.fuel)
    return MappingProxyType({"recipes": recipes, "tool_rules": tools, "fuel": fuel})
