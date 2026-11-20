# Recipe data

`raw/` is an untouched snapshot of [misode/mcmeta](https://github.com/misode/mcmeta). The pinned version is in `raw/SOURCE`, and `vendor.py` re-creates it. This file explains how to read the raw format. Our normalised format will be documented here once it exists.

## Item ids

Items are written as `minecraft:<name>`, e.g. `minecraft:iron_ingot`. A leading `#` means a **tag**, i.e. a named group of items: `#minecraft:planks` means "any plank".

## Ingredient

Wherever a recipe asks for an item, the value takes one of three forms:

| Form | Example | Meaning |
| --- | --- | --- |
| item id | `"minecraft:stick"` | exactly this item |
| tag | `"#minecraft:planks"` | any item in the tag |
| list | `["minecraft:white_wool", "minecraft:red_wool"]` | any one of these |

Each slot consumes **one** item.

## Recipe types we keep

### `crafting_shaped`: a grid layout

```json
{
  "type": "minecraft:crafting_shaped",
  "category": "equipment",
  "key": { "#": "minecraft:stick", "X": "#minecraft:iron_tool_materials" },
  "pattern": ["XX", "X#", " #"],
  "result": { "id": "minecraft:iron_axe" }
}
```

- **`pattern`** is the crafting grid. Each string is one row, and each character is one cell. A space is an empty cell. The iron axe grid looks like this:
  ```
  X X
  X #
    #
  ```
- **`key`** is the legend for the grid. It maps each character to an ingredient: `X` is anything in `#iron_tool_materials` (i.e. an iron ingot) and `#` is a stick. (A `#` inside the `key` is just a symbol. It only means "tag" at the start of an item id.)
- **Counting ingredients:** count each character in the pattern. The iron axe has `X` ×3 and `#` ×2, so it takes **3 iron ingots + 2 sticks**.
- **Grid size:** the larger of the row count and the longest row's length. If it's more than 2, the recipe needs a crafting table (ADR-0001). The iron axe grid is 3 rows, so it needs a table.

### `crafting_shapeless`: a bag of ingredients

```json
{
  "type": "minecraft:crafting_shapeless",
  "ingredients": ["#minecraft:oak_logs"],
  "result": { "count": 4, "id": "minecraft:oak_planks" }
}
```

- **`ingredients`** is a list where each entry uses one item. A repeated entry means more of that item.
- **Grid size:** if there are more than 4 ingredients, the recipe needs the 3×3 grid, and so a crafting table.

### `smelting`: one item in, one item out

```json
{
  "type": "minecraft:smelting",
  "ingredient": "minecraft:raw_iron",
  "result": { "id": "minecraft:iron_ingot" },
  "cookingtime": 200,
  "experience": 0.7
}
```

- **`ingredient`** is a single ingredient.
- **`cookingtime`** and **`experience`** are ignored. Fuel is our own rule (ADR-0002).

## Common fields

| Field | Meaning |
| --- | --- |
| `result.id` | the item produced |
| `result.count` | how many are produced. **Defaults to 1** when absent. |
| `result.components` | item data such as potion type (rare). Ignored. |
| `group`, `category` | recipe-book grouping only. Ignored. |

One output can have **several recipes**. Their files have different names, e.g. `iron_ingot_from_smelting_raw_iron.json` and `iron_ingot_from_nuggets.json`. We keep all of them.

## Tags (`raw/tags/item/`)

```json
{ "values": ["#minecraft:logs_that_burn", "#minecraft:crimson_stems", "#minecraft:warped_stems"] }
```

- **`values`** lists the members of the tag. A member can be an item, or **another tag** (starting with `#`), which has to be expanded recursively.
- The file name is the tag name: `logs.json` is `#minecraft:logs`.

## Recipe types we drop

Stonecutting, blasting, smoking, campfire cooking, smithing, `crafting_transmute`, `crafting_dye`, `crafting_imbue`, `crafting_decorated_pot` and every `crafting_special_*` type. They're either outside our action set or their output depends on item data.
