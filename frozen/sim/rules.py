"""World rules for the sim, as plain constants (see journal/0002 and journal/0006).

Anything no recipe produces is gatherable bare-handed (plus the storage-loop base items
in frozen.data.recipes.GATHERABLE_LOOP_ITEMS), except the items listed in TOOL_RULES,
which need at least that pickaxe tier.
"""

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
STEP_CAP = 200
