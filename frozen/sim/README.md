# frozen/sim

The mini Minecraft engine. Rules are in `journal/0002` and `journal/0006`. The `data` shape is in `journal/0007`.

- `rules.py`: constants (pickaxe tiers, which ore needs which pickaxe, fuel values, `STEP_CAP`).
- `sim.py`: the pure reducer `apply(state, action, book) -> (state, ActionResult)`, plus the `Sim` wrapper that holds the state and the log.

## Call stack for a single run

```
scripts/try_model.py (dev) / eval runner (later)
  frozen.runner.episode.run_episode(task, harness)
    client = frozen.llm.client.OpenRouterChat()  # timeout 120s, retries, require_parameters forced
    client.check_supported(request_params(harness))  # preflight; UnsupportedParameters on a bad config
    plan   = frozen.solver.solve(target, start, book)
    Langfuse span "episode":
      sim = Sim(book, start)                      # State + empty sim.log
      harness.agent.run(task, act=sim.do, client, harness)
        loop:
          client(messages, **params) -> Completion  # params: model, temperature, tools, reasoning
                                                  # error_kind timeout/infra -> Run("timeout"/"infra_error")
          parse(completion.tool_calls) -> ("craft", "stick")  # first call only (ADR-0009)
                                                  # no usable call -> Run("unparseable")
          act(*action)  == sim.do("craft", "stick")
            apply(state, action, book, step_cap)
              HANDLERS[name](work, book, *args) -> (ok, message, data)
            -> ActionResult(step, action, args, ok, message, data)
            sim.log.append(result)
          history += assistant(first tool call only), tool(tool_call_id, result.message)
                                                  # data never reaches the model (v0)
        -> Run(status, turns, error)              # the harness's claim: done | step_cap | unparseable | timeout | infra_error
      status = verdict(run.status, last call's error_kind, sim refused at cap)
                                                  # the runner decides; unconfirmed claims -> "stopped"
      g      = frozen.grader.grade(target, sim.log, sim.state.inv, plan, status, error)
      report = to_dict(g, sim.log) + harness_status + model_calls
                                                  # model_calls: reasoning/content of every call,
                                                  # recorded by the runner's client wrapper
      scores pushed to the trace                  # status, success, invalid_actions, waste, recipe_lookups,
                                                  # inventory_checks, action_efficiency, lookup_ratio
    -> Episode(run, grade, report)
```

## `ActionResult`

| field     | meaning                                                         |
| --------- | --------------------------------------------------------------- |
| `step`    | 1-based step number; `0` if the step cap refused the action      |
| `action`  | `"gather"`, `"craft"`, ...                                       |
| `args`    | tuple of arguments, e.g. `("stick",)`                            |
| `ok`      | whether the action worked                                        |
| `message` | readable rendering of `data`; this is what the model sees        |
| `data`    | plain-JSON dict, always present; holds every fact in `message`   |

## `data` by case

Successes that change the inventory carry `used` and `made`. Every failure carries `reasons`, a list because craft and smelt can fail for two reasons at once, plus any details.

### Successes

| call                     | `data`                                                                                                                                       |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `inventory()`            | `{"inv": {"iron_ore": 1, "oak_log": 2}, "fuel_credit": 0}`                                                                                   |
| `gather("oak_log")`      | `{"used": {}, "made": {"oak_log": 1}}`                                                                                                       |
| `get_recipe("stick")`    | `{"item": "stick", "raw": false, "recipes": [{"id": "stick", "kind": "craft", "output": "stick", "count": 4, "needs_table": false, "ingredients": [{"qty": 2, "any_of": ["oak_planks", "spruce_planks", ...], "tag": "planks"}]}]}` |
| `get_recipe("iron_ore")` | `{"item": "iron_ore", "raw": true, "min_pickaxe": "stone_pickaxe"}` (`null` if no tool is needed)                                            |
| `get_recipe("raw_gold")` | `{"item": "raw_gold", "raw": true, "min_pickaxe": "iron_pickaxe", "recipes": [...]}`: a storage-loop item (journal/0006) is raw and still lists its recipes |
| `craft("oak_planks")`    | `{"used": {"oak_log": 1}, "made": {"oak_planks": 4}}`                                                                                        |
| `smelt("iron_ore")`      | `{"used": {"iron_ore": 1, "oak_planks": 1}, "made": {"iron_ingot": 1}, "burned": "oak_planks", "fuel_credit": 0}` (`burned` is `null` when leftover fuel credit pays for it) |

### Failures

| reason           | when                                         | example call                                     | `data`                                                                                                   |
| ---------------- | -------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| `needs_tool`     | gather without a good enough pickaxe         | `gather("diamond_ore")`                          | `{"reasons": ["needs_tool"], "min_pickaxe": "iron_pickaxe"}`                                             |
| `not_raw`        | gather on something craftable                | `gather("stick")`                                | `{"reasons": ["not_raw"]}`                                                                               |
| `unknown_item`   | gather or get_recipe on a nonexistent item   | `get_recipe("nope")`                             | `{"reasons": ["unknown_item"]}`                                                                          |
| `needs_table`    | craft a table recipe without a crafting_table | `craft("wooden_pickaxe")`                        | `{"reasons": ["needs_table", "missing"], "missing": [{"qty": 2, "any_of": ["stick"], "tag": null}]}`     |
| `missing`        | craft or smelt short of an ingredient        | `smelt("gold_ore")`                              | `{"reasons": ["missing"], "missing": [{"qty": 1, "any_of": ["gold_ore"], "tag": null}]}`                 |
| `no_fuel`        | smelt with no fuel and no credit             | `smelt("iron_ore")` with nothing                 | `{"reasons": ["missing", "no_fuel"], "missing": [...]}`, or `{"reasons": ["no_fuel"], "missing": []}`    |
| `unknown_recipe` | craft with a bad recipe id                   | `craft("nope")`                                  | `{"reasons": ["unknown_recipe"]}`                                                                        |
| `is_smelt`       | craft called on a smelting recipe            | `craft("iron_ingot_from_smelting_iron_ore")`     | `{"reasons": ["is_smelt"], "source": "iron_ore"}`                                                        |
| `not_smeltable`  | smelt on something with no smelting recipe   | `smelt("stick")`                                 | `{"reasons": ["not_smeltable"]}`                                                                         |
| `unknown_action` | action name not in `HANDLERS`                | `do("fly")`                                      | `{"reasons": ["unknown_action"]}`                                                                        |
| `bad_args`       | wrong number of arguments                    | `do("craft")`                                    | `{"reasons": ["bad_args"]}`                                                                              |
| `step_cap`       | any call once the cap is reached (`step` 0)  | anything                                         | `{"reasons": ["step_cap"], "step_cap": 200}`                                                             |

`missing` entries use the ingredient shape `{"qty", "any_of", "tag"}`. Here `qty` is how many are still missing, `any_of` lists the items that would satisfy the slot, and `tag` is the tag name, or `null` when the slot isn't a tag.
