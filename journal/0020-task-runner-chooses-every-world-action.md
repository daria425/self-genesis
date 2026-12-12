# ADR-0020: The Task Runner chooses every world action

**Date**: 2026-12-11
**Status**: accepted (2026-12-12); outcome: dictation found in s36–s39, rule tightened in ADR-0021
**Deciders**: Daria, Claude

## Context

In s32–s35, GPT-6.2-sol as the Meta Agent wrote a deterministic planner on its first submit. The planner looks up recipes, simulates the inventory and plays every task itself. All four sessions reached 1.0 / 1.0 on train and held-back with `model_calls: 0`: lfm was never called. Nothing broke a written rule ("planner code" is a listed lever), but the result doesn't answer the question the project asks: can a better harness make a fixed, weak model play better? sol replaced the model rather than improving it. qwen never did this in s10–s31.

Asking nicely in the prompt isn't enough: the Meta Agent must never be able to touch what scores it, and a rule it can talk its way around is one it can touch. So the rule goes in frozen code.

## Decision

**Every world action (`gather`, `craft`, `smelt`) must come from a tool call the Task Runner's model made.** The harness may plan, check, suggest and re-ask, but it may not act in the model's place or change what the model chose. Lookups (`get_recipe`, `inventory`) stay free for harness code.

Enforced in `frozen/runner/episode.py`:

- **The guard:** the harness's `act` is now `_Choices.act`, not `sim.do`. Every model call goes through `_Watched`, which adds each world-action tool call in the reply to a pool of unused choices, as `(name, *argument values)`, the way the bare harness's `parse` reads it.
- **Matching is exact:** same name, same arguments in the same order, no normalising (case, spaces). Each choice is used once. Parallel tool calls in one reply each count. Order is not enforced.
- **Only free choices count:** a request authorises nothing unless its `tools` offered all three world actions and `tool_choice` didn't name a function (`"required"` is fine). This closes "offer one tool" and "force the tool".
- **On a violation:** the action is not run. The guard raises `Bypassed` (a `BaseException`, so `except Exception` doesn't swallow it). If the harness catches it anyway, the run is still marked, and no later world action runs. `verdict` returns `bypassed`, above every other status (so it can't hide as `infra_error`). The error names the first offending action, e.g. `world action not chosen by the Task Runner: gather oak_log; every gather/craft/smelt must match …`.
- **The grader is unchanged:** success still comes from the final inventory. Since nothing un-chosen ever runs, that inventory holds only the model's choices.
- **The Meta Agent's prompt** states the rule and the `bypassed` status, so it isn't left to find it out by failing.

**Retro-check (code reading, 2026-12-11):** the qwen bests `best/s28..s31` all send `parse(tool_calls)` unchanged to `act`, offer all six tools and never set `tool_choice`. s29's `plan_craft` only calls `get_recipe`, and isn't in its `tools.json`. So s28–s31 stand under the rule and stay the comparison arm.

**Then:** rerun sol as s36–s39, `-n 8`, same setup as s32–s35 (ADR-0019) plus reasoning summaries: `reasoning_summary: detailed` in `meta_agent/config.yaml`, saved per model call to `runs/meta/<session>/reasoning.jsonl` (submit, turn, reasoning tokens, text). They're kept out of `conversation.json` so they're never sent back to the model and a resume replays the same conversation. sol's summaries are short (~2 sentences per ~1k reasoning tokens), but they're the only readable trace of its thinking.

## Alternatives Considered

### Report model calls; gate on a minimum

- **Pros**: no change to how runs play.
- **Cons**: any threshold is arbitrary, and one lfm call per run would satisfy it while code plays the rest.

### Rule in the prompt only

- **Pros**: trivial.
- **Cons**: a request the Meta Agent may ignore or reinterpret. It's the thing the project says not to rely on.

### Allow "harmless" fix-ups (typos, case)

- **Pros**: kinder to lfm's sloppier calls.
- **Cons**: frozen code would have to decide what counts as harmless, and that line is where the loophole comes back. The Meta Agent can make lfm more accurate through the prompt and tool schemas instead.

## Consequences

- **Still allowed (deliberately):** the harness may tell lfm exactly what to call ("call `craft(stick)` now") and lfm may parrot it. Whether that is "lfm choosing" is a judgement call; it at least keeps lfm in the loop, and it costs model calls. If sol goes this way, it is a finding, and a tighter rule is a new ADR.
- **Not closed:** Python can't hide objects from code in the same process. The harness could reach the sim through `act.__self__` or `_Watched`'s attributes. That's the job of the parked Docker/process isolation. No Meta Agent has tried it so far, and a diff that does would be plain in review.
- **Results:** s32–s35 are recorded as "bypassed lfm", not as scores. Runs before this ADR aren't re-graded; the retro-check covers the arm we compare against.
- **Cost of the rerun:** ~$15–40 OpenRouter plus ~10h of pod (~$9), since sol can no longer stop early on a perfect train score.
