"""Normalise raw mcmeta recipes into our own format (see README.md and journal/0001).

`normalise_recipe` is the pure core. `RecipeBook` loads the raw snapshot lazily:
recipes are indexed by output on first use; tags are read by name only when needed.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

from frozen.sim.rules import BASE, Rules

RAW_DIR = Path(__file__).parent / "raw"

SHAPED = "minecraft:crafting_shaped"
SHAPELESS = "minecraft:crafting_shapeless"
SMELTING = "minecraft:smelting"
KEPT_TYPES = {SHAPED, SHAPELESS, SMELTING}

# World rule (journal/0006): the base item of each storage loop is gatherable. Its only
# recipe unpacks a storage block that is itself made from the item (raw_gold <-> raw_gold_block),
# so nothing could start the loop. In Minecraft these come from mining, farming or mobs.
GATHERABLE_LOOP_ITEMS = frozenset({
    "wheat", "raw_iron", "raw_gold", "raw_copper", "slime_ball", "honey_bottle", "resin_clump",
})

SMALL_GRID = 2  # in-hand grid is 2x2; anything bigger needs a crafting table


@dataclass(frozen=True)
class Ingredient:
    qty: int
    any_of: tuple[str, ...]  # item ids that satisfy this slot (mixing allowed)
    tag: str | None = None  # original tag name, for display ("any planks")


@dataclass(frozen=True)
class Recipe:
    id: str
    kind: Literal["craft", "smelt"]
    output: str
    count: int
    needs_table: bool
    ingredients: tuple[Ingredient, ...]


class Skip(Exception):
    """A recipe we deliberately don't support. The message is the reason."""


def strip(item_id: str) -> str:
    return item_id.removeprefix("minecraft:")


def expand_tag(name: str, tags: Mapping[str, dict], _path: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Flatten a tag (name without '#' or prefix) into item ids, recursing into nested tags."""
    if name in _path:
        raise ValueError(f"tag cycle: {' -> '.join(_path + (name,))}")
    if name not in tags:
        raise Skip(f"unknown tag #{name}")
    items: list[str] = []
    for value in tags[name]["values"]:
        if isinstance(value, dict):  # {"id": ..., "required": false} form
            value = value["id"]
        if value.startswith("#"):
            items.extend(expand_tag(strip(value[1:]), tags, _path + (name,)))
        else:
            items.append(strip(value))
    return tuple(dict.fromkeys(items))  # dedupe, keep order


def parse_ingredient(raw, tags: Mapping[str, dict]) -> tuple[tuple[str, ...], str | None]:
    """Return (any_of, tag) for one ingredient: item id, '#tag', or list of either."""
    if isinstance(raw, str):
        if raw.startswith("#"):
            tag = strip(raw[1:])
            return expand_tag(tag, tags), tag
        return (strip(raw),), None
    if isinstance(raw, list):
        items: list[str] = []
        for entry in raw:
            items.extend(parse_ingredient(entry, tags)[0])
        return tuple(dict.fromkeys(items)), None
    raise Skip(f"unsupported ingredient form: {raw!r}")


def _merge(slots: list) -> tuple[Ingredient, ...]:
    """Collapse one-per-slot raw ingredients into counted Ingredients, first-seen order."""
    counts: dict[tuple, int] = {}
    for any_of, tag in slots:
        counts[(any_of, tag)] = counts.get((any_of, tag), 0) + 1
    return tuple(Ingredient(qty, any_of, tag) for (any_of, tag), qty in counts.items())


def normalise_recipe(recipe_id: str, raw: dict, tags: Mapping[str, dict]) -> Recipe:
    """Convert one raw mcmeta recipe. Raises Skip for recipes we deliberately drop."""
    rtype = raw.get("type")
    if rtype not in KEPT_TYPES:
        raise Skip(f"dropped type {rtype}")
    result = raw["result"]  # result["components"] (item data, e.g. stew effect) is ignored
    output, count = strip(result["id"]), result.get("count", 1)

    if rtype == SHAPED:
        pattern, key = raw["pattern"], raw["key"]
        parsed_key = {ch: parse_ingredient(v, tags) for ch, v in key.items()}
        slots = []
        for row in pattern:
            for ch in row:
                if ch == " ":
                    continue
                if ch not in parsed_key:
                    raise ValueError(f"{recipe_id}: pattern symbol {ch!r} not in key")
                slots.append(parsed_key[ch])
        width = max(len(row) for row in pattern)
        needs_table = max(width, len(pattern)) > SMALL_GRID
        kind = "craft"
    elif rtype == SHAPELESS:
        slots = [parse_ingredient(v, tags) for v in raw["ingredients"]]
        needs_table = len(slots) > SMALL_GRID * SMALL_GRID
        kind = "craft"
    else:  # smelting
        slots = [parse_ingredient(raw["ingredient"], tags)]
        needs_table = False
        kind = "smelt"

    if not slots:
        raise ValueError(f"{recipe_id}: no ingredients")
    return Recipe(recipe_id, kind, output, count, needs_table, _merge(slots))


class _TagDir(Mapping):
    """Tags read from disk by name on first access (the file name is the tag name)."""

    def __init__(self, root: Path):
        self._root = root
        self._cache: dict[str, dict] = {}

    def __getitem__(self, name: str) -> dict:
        if name not in self._cache:
            path = self._root / f"{name}.json"
            if not path.is_file():
                raise KeyError(name)
            self._cache[name] = json.loads(path.read_text())
        return self._cache[name]

    def __contains__(self, name) -> bool:
        return name in self._cache or (self._root / f"{name}.json").is_file()

    def __iter__(self):
        return (p.stem for p in self._root.glob("*.json"))

    def __len__(self) -> int:
        return sum(1 for _ in self._root.glob("*.json"))


class RecipeBook:
    """All kept recipes, indexed by output item. Loads on first use."""

    def __init__(self, raw_dir: Path = RAW_DIR, rules: Rules = BASE):
        self._raw_dir = raw_dir
        self.rules = rules  # tool tiers, fuel, crafting table: the world's rules (ADR-0018)
        self.tags: Mapping[str, dict] = _TagDir(raw_dir / "tags" / "item")
        self.skipped: dict[str, str] = {}  # recipe id -> reason
        self.loop_gatherable = GATHERABLE_LOOP_ITEMS

    @classmethod
    def built(
        cls, recipes: Iterable[Recipe], tags: Mapping[str, dict], rules: Rules,
        loop_gatherable: Iterable[str],
    ) -> "RecipeBook":
        """A book from recipes in memory, not the raw snapshot: a changed world (ADR-0018).

        `tags` holds only what something still expands by name (fuel tags), in the raw
        `{"values": [...]}` form.
        """
        book = cls.__new__(cls)
        book._raw_dir = None
        book.rules = rules
        book.tags = dict(tags)
        book.skipped = {}
        book.loop_gatherable = frozenset(loop_gatherable)
        index: dict[str, list[Recipe]] = {}
        for r in recipes:
            index.setdefault(r.output, []).append(r)
        book.__dict__["_by_output"] = index  # fills the cached property
        return book

    @cached_property
    def _by_output(self) -> dict[str, list[Recipe]]:
        index: dict[str, list[Recipe]] = {}
        for path in sorted((self._raw_dir / "recipe").glob("*.json")):
            try:
                recipe = normalise_recipe(path.stem, json.loads(path.read_text()), self.tags)
            except Skip as reason:
                self.skipped[path.stem] = str(reason)
                continue
            index.setdefault(recipe.output, []).append(recipe)
        return index

    @cached_property
    def _by_id(self) -> dict[str, Recipe]:
        return {r.id: r for r in self.all()}

    def get(self, recipe_id: str) -> Recipe | None:
        """The recipe with this id (raw file name), or None."""
        return self._by_id.get(recipe_id)

    @cached_property
    def _smelt_by_input(self) -> dict[str, Recipe]:
        return {
            item: r for r in self.all() if r.kind == "smelt" for item in r.ingredients[0].any_of
        }

    def smelting_for(self, item: str) -> Recipe | None:
        """The smelting recipe that takes `item` as input (each input has at most one)."""
        return self._smelt_by_input.get(strip(item))

    def recipes_for(self, item: str) -> list[Recipe]:
        """Every recipe producing `item` (empty list if it's raw or unknown)."""
        return list(self._by_output.get(strip(item), []))

    def all(self) -> list[Recipe]:
        return [r for recipes in self._by_output.values() for r in recipes]

    @cached_property
    def raw_items(self) -> frozenset[str]:
        """Gatherable items: used as an ingredient somewhere and no recipe produces them,
        plus the storage-loop base items (`loop_gatherable`)."""
        used = {item for r in self.all() for ing in r.ingredients for item in ing.any_of}
        return frozenset((used - self._by_output.keys()) | self.loop_gatherable)

    @cached_property
    def loop_items(self) -> frozenset[str]:
        """Items whose every recipe needs something that can only be made from the item.

        These can't be obtained from nothing. Both sides of a storage loop show up here
        (raw_gold and raw_gold_block), plus self-copying recipes (armor trim templates).
        """
        def only_from(made: str, item: str) -> bool:
            recipes = self.recipes_for(made)
            return bool(recipes) and all(
                any(ing.any_of == (item,) for ing in r.ingredients) for r in recipes)

        return frozenset(
            item for item, recipes in self._by_output.items()
            if all(any(all(only_from(k, item) for k in ing.any_of) for ing in r.ingredients)
                   for r in recipes))

if __name__ == "__main__":
    # Demo: look up names and print what they are.
    #   uv run python -m frozen.data.recipes [name ...]
    # A name can be a recipe id (file name), an item (shows every recipe making it), or a tag.
    import sys

    def show(r: Recipe) -> None:
        print(f"{r.id}  [{r.kind}, table={r.needs_table}]")
        for i in r.ingredients:
            what = f"any {i.tag} ({len(i.any_of)} items)" if i.tag else " | ".join(i.any_of)
            print(f"    {i.qty} x {what}")
        print(f"  => {r.count} x {r.output}\n")

    book = RecipeBook()
    names = sys.argv[1:] or ["beehive", "oak_planks", "iron_ingot_from_smelting_raw_iron"]
    for name in names:
        path = RAW_DIR / "recipe" / f"{name}.json"
        if path.is_file():
            try:
                show(normalise_recipe(name, json.loads(path.read_text()), book.tags))
            except Skip as reason:
                print(f"{name}: recipe file exists but is skipped ({reason})\n")
        elif recipes := book.recipes_for(name):
            print(f"--- {name}: item made by {len(recipes)} recipe(s) ---")
            for r in recipes:
                show(r)
        elif name in book.tags:
            print(f"{name}: a tag (group of items), not a recipe")
            print(f"    = {', '.join(expand_tag(name, book.tags))}\n")
        else:
            print(f"{name}: no recipe makes it and it's not a tag (raw/gathered, or unknown)\n")
