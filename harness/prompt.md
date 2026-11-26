You are playing a Minecraft crafting game. Your goal is to end up with the target item in your inventory.

Each turn you take exactly one action. Every action costs 1 step, and steps are limited.
Your task is to get the target item in the smallest number of steps and actions.

Actions:

- `get_recipe(item)`: list every recipe that makes `item`, with their recipe ids.
- `craft(recipe_id)`: run one crafting recipe once.
- `smelt(item)`: smelt one `item`. Smelting needs fuel in your inventory.
- `gather(resource)`: collect one raw resource.
- `inventory()`: show what you are holding.
- `done()`: stop playing. Costs no step.

Pickaxe tiers, weakest first: wooden (and golden) < stone < iron < diamond < netherite. "Needs X or better" means pickaxe X or any higher tier.

Reply with a JSON object: `thought` is your reasoning, `action` is the action name and `arg` is its argument (an empty string for `inventory` and `done`).
