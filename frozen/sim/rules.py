"""World rules for the sim (see journal/0002, journal/0006 and ADR-0018).

Anything no recipe produces is gatherable bare-handed (plus the storage-loop base items
in frozen.data.recipes.GATHERABLE_LOOP_ITEMS), except the items listed in `tool_rules`,
which need at least that pickaxe tier.

The rules are data (`Rules`), carried by the recipe book (`book.rules`), so a changed world
can swap them. `BASE` is the original world; the module constants below are its values.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

# Pickaxe tiers, weakest first. Golden mines like wooden.
PICKAXE_TIER = {
    "wooden_pickaxe": 1,
    "golden_pickaxe": 1,
    "stone_pickaxe": 2,
    "iron_pickaxe": 3,
    "diamond_pickaxe": 4,
    "netherite_pickaxe": 5,
}

# Raw item -> minimum pickaxe needed to gather it.
TOOL_RULES = {
    "cobblestone": "wooden_pickaxe",
    "cobbled_deepslate": "wooden_pickaxe",
    "blackstone": "wooden_pickaxe",  # the third stone_tool_material; bare-handed it skipped the wooden tier
    "coal_ore": "wooden_pickaxe",
    "deepslate_coal_ore": "wooden_pickaxe",
    "nether_gold_ore": "wooden_pickaxe",
    "nether_quartz_ore": "wooden_pickaxe",
    "iron_ore": "stone_pickaxe",
    "raw_iron": "stone_pickaxe",  # raw ores need the same tier as their ore
    "raw_copper": "stone_pickaxe",
    "raw_gold": "iron_pickaxe",
    "deepslate_iron_ore": "stone_pickaxe",
    "copper_ore": "stone_pickaxe",
    "deepslate_copper_ore": "stone_pickaxe",
    "lapis_ore": "stone_pickaxe",
    "deepslate_lapis_ore": "stone_pickaxe",
    "gold_ore": "iron_pickaxe",
    "deepslate_gold_ore": "iron_pickaxe",
    "redstone_ore": "iron_pickaxe",
    "deepslate_redstone_ore": "iron_pickaxe",
    "emerald_ore": "iron_pickaxe",
    "deepslate_emerald_ore": "iron_pickaxe",
    "diamond_ore": "iron_pickaxe",
    "deepslate_diamond_ore": "iron_pickaxe",
}

# Fuel item (or tag, prefixed with '#') -> smelts per item burned, in burn-priority order.
# Coal and charcoal are burned before planks so crafting materials aren't used up first.
FUEL = {
    "coal": 8,
    "charcoal": 8,
    "#planks": 1,
}

CRAFTING_TABLE = "crafting_table"

# Max actions per episode, info actions included. Kept well above any optimal plan.
# Not part of a world: every world gets the same budget.
STEP_CAP = 200


def _frozen(m: Mapping) -> Mapping:
    return MappingProxyType(dict(m))


@dataclass(frozen=True)
class Rules:
    """The rules of one world. Read-only."""

    pickaxe_tier: Mapping[str, int] = field(default_factory=lambda: _frozen(PICKAXE_TIER))
    tool_rules: Mapping[str, str] = field(default_factory=lambda: _frozen(TOOL_RULES))
    fuel: Mapping[str, int] = field(default_factory=lambda: _frozen(FUEL))  # burn-priority order
    crafting_table: str = CRAFTING_TABLE

    def __post_init__(self) -> None:
        for name in ("pickaxe_tier", "tool_rules", "fuel"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        unknown = set(self.tool_rules.values()) - set(self.pickaxe_tier)
        if unknown:
            raise ValueError(f"tool rules name pickaxes with no tier: {sorted(unknown)}")


BASE = Rules()
