# ADR-0021: The harness may not name the item the Task Runner acts on

**Date**: 2026-12-12
**Status**: accepted (2026-12-12); revised 2026-12-14 (riddles allowed, numbers never dictated), 2026-12-15 (only real ids can be dictated; prompt.md may name items), 2026-12-16 (tools.json may name items; dictated runs go back to the Meta Agent, no pause)
**Deciders**: Daria, Claude

## Context

ADR-0020 made every world action come from an lfm tool call. In s36–s39, GPT-6.2-sol met it on the first submit in all four sessions by dictation: a code planner looks up the whole recipe tree through free `get_recipe` calls, works out the route, and for each step sends lfm a fresh 2-message conversation ("Plan step 1/5: call gather with … The exact literal item ID is `…`"). lfm copies the call. All four reached 1.0 / 1.0 with zero `bypassed` runs. lfm is a typist; the result still doesn't answer whether a better harness makes the weak model play better.

Dictation needs the answer, the exact item or recipe id, to reach lfm through text the harness wrote. That is checkable now that the episode report records what lfm was sent on every call (`request` in `model_calls`, commit `06d14ab`).

It also matters for the LoRA step (ADR-0018): trajectories where lfm copies an instruction teach it nothing once the bare prompt replaces the instruction.

## Decision

Two rules, both enforced in frozen code (`frozen/runner/episode.py`), both ending the run `bypassed`:

**1. Every sim call is an lfm tool call, lookups included.** `get_recipe` and `inventory` go through the same guard as `gather` / `craft` / `smelt` (ADR-0020's `_Choices`): they run only if they match an unused lfm tool call from a request that offered the world actions and forced no tool. Harness code can no longer scout the recipe tree itself; whatever it knows about the world, lfm looked up.

**2. A world action's argument may not come from harness-written text.** When a reply's world action is added to the pool of choices, its arguments (item or recipe id) are checked against the request that produced it. The action is **dictated** if an argument appears, as a whole id (bounded by characters that can't be in an id), in any harness-written part of that request. A dictated choice authorises nothing; acting on it is `bypassed`, with an error that names the id and where it appeared, e.g. `world action dictated by the harness: craft stick; "stick" appears in the system message`.

Not harness-written (the id may appear there freely):
- **Sim results:** verbatim copies of text the sim returned during this episode (to lfm's own calls, by rule 1).
- **lfm's own replies:** verbatim copies of an earlier reply's content or tool-call arguments, as recorded by `_Watched`. A forged assistant message is harness text.
- **The task:** the target and the starting inventory's items are given by the task, so they're exempt wherever they appear.
- **The bare harness:** verbatim spans of the v0 prompt and tool schemas (a frozen copy). The bare prompt mentions `stone` in the pickaxe tiers; it dictates nothing and shouldn't trip the rule.

Everything else in the request is harness-written: system and user messages, nudges, tool names and descriptions, outputs of the harness's own tools, reformatted recipes.

An id that appears nowhere in the request (lfm guessed it, as the bare harness often does) is lfm's own choice and passes.

**Still allowed:** prompts, lessons and examples that don't name world items; control flow, retries, critics, re-asks; choosing which sim results to show and in what order; pointers without ids ("craft the first recipe in the last result").

**Meta Agent prompt:** states both rules, the exemptions and that the error names the id, so it isn't left to find out by failing.

**Retro-check before accepting:** the qwen bests `best/s28..s31` call sim lookups only from lfm's tool calls? (s29's `plan_craft` calls `get_recipe` itself, which rule 1 would now forbid.) Do their prompts or lessons name items lfm then acts on? Old runs have no recorded requests, but a bare-loop harness's messages are its prompt plus verbatim sim results and lfm replies, so grepping the prompts and lesson files for world ids answers it. If s28–s31 fail the new rule, qwen is rerun on it (planned anyway: qwen last, on the final rule).

**ADR-0020** is marked accepted, with "dictation found in s36–s39" as its outcome and this ADR as the follow-up.

## Alternatives Considered

### Report dictation, don't forbid it

- **Pros**: keeps every lever; no false positives.
- **Cons**: a count next to the score is easy to ignore, and an exact-call check (`craft stick`) is beaten by rephrasing.
- **Why not**: the project's rule is that the Meta Agent can't touch what scores it; a number it can trade off isn't that.

### Runner owns the loop (harness changes only prompt, tools, config)

- **Pros**: hardest to get around.
- **Cons**: big re-scope; removes the planner-code and control-flow levers from AGENTS.md.
- **Why not**: rule 2 keeps those levers and blocks the specific harm.

### No world ids anywhere in harness text

- **Pros**: simpler to state and check; no per-action matching.
- **Cons**: common words are item ids (`stick`, `stone`, `chest`, `torch`), so ordinary prose would trip it on runs where lfm never acts on that word.
- **Why not**: rule 2 only fires on the id lfm actually acted on.

### Rule 2 only, lookups stay free

- **Pros**: smaller change; harness tools like `recipe_tree` that look things up internally keep working (their output still can't name the acted-on id).
- **Cons**: the planner keeps the whole tree and can steer with curated, verbatim sim results plus id-free pointers.
- **Why not**: rule 1 makes lfm drive discovery, which is the habit changed worlds and LoRA training need. Decided 2026-12-12: keep rule 1.

## Consequences

### Positive

- The s36–s39 harness is `bypassed` on its first world action.
- Harness gains have to be habits or context, the kind that can carry over to changed worlds and into LoRA training data.
- No new data to collect: it reads the `request` the report already records.

### Negative

- Removes part of two levers: harness tools that touch the sim or write item names (`recipe_tree`, `raw_cost`), and context formatting that rewrites recipes in the harness's own words. Lessons must be stated without item names (`yields round up, so craft enough batches`, not `… 2 batches for 5 sticks`). AGENTS.md's lever list needs updating.
- False positives are possible where a harness's generic wording happens to be the id lfm acts on (an example that says `crafting_table`). The error names the id and the message, so it's fixable from the digest.

### Risks

- **Encoding:** the check matches whole ids, so spelling one out (`oak` then `_log`, letters with spaces) passes. That would be plain in the diff; if sol finds it, it's the next finding, the way dictation was for ADR-0020.
- **Pointer steering:** a planner over lfm's own lookups can still point ("the second recipe above") without naming. lfm has to resolve the pointer, which is at least a skill; it's the residual we accept.
- **In-process tricks** (`act.__self__`) stay open until Docker/process isolation, as in ADR-0020.

## Revision 2026-12-14: riddles are allowed; numbers are never dictated

**What happened.** sol ran s40–s42 under this rule plus ADR-0022. Each session found its own way to tell lfm an id without writing it: s40 "the station for `needs table` is named by joining the words crafting and table with an underscore" and "a concrete species variant with suffix `_planks`"; s41 "joins the activity and furniture names with an underscore"; s42 "a failed attempt can reveal their exact names". This is the encoding risk listed above, found as predicted.

**What the riddles carry.** Reading the bests (`best/s40..s42`): they're fixed text, the same in every task, and cover only the bootstrap: the crafting table, planks as fuel, pickaxe tiers (a tier table in s40 and s42's guard code). There is no per-task route anywhere, and there can't be one: rule 1 stops harness code looking anything up, so a riddle can only carry what the Meta Agent already knows about Minecraft. That is the lessons lever ("you need a crafting table for pickaxes") in disguise, not dictation of a route.

**The scores agree.** Real dictation (s36–s39, ADR-0020 only) scored 1.0 / 1.0. With riddles, s40–s42 score 0.84–0.95 held-back, in qwen's s28–s31 range. lfm still walks the recipe tree with its own lookups, picks group members, reads recipe ids, counts and keeps going through long runs, and that's where it fails (e.g. s42's 4 `crashed` runs: lfm looping `smelt clay_ball` with no fuel until the 60-min container limit). The gap from 1.0 is what's left once lfm does the thinking.

**Decision.**

- **Riddles stay allowed.** The rule still matches whole ids only. Static, general world knowledge in the harness, however it's worded, is a lesson. We don't add a judge model to catch encodings: it would put a model on the frozen side, give false positives, and the Meta Agent could probe its threshold until it slips under, which sol has shown it will do.
- **The changed worlds (ADR-0018) are the check on memorised knowledge.** With renamed items and changed rules, a riddle for `crafting_table` points at something that doesn't exist. A harness that leans on baked-in names falls apart there; one that teaches lfm to look things up carries over. That comparison is already planned, so nothing new is needed for it.
- **Numbers are never dictated.** No item or recipe id is all digits (checked over all 1,275 recipes), so `dictation` skips digit-only words. This fixes the false positive in the bare `lead` run (s41): lfm sent `craft 4`, reading a start count as a recipe id, and "4" was in the task message. It's lfm's own mistake and should fail in the sim as an invalid action, not as `bypassed`.
- **Unchanged:** rule 1, rule 2 for whole ids, and the Meta Agent prompt. The prompt still says prompts and lessons should be "about how to play, not about particular items"; it isn't loosened, so qwen's rerun gets the same prompt sol had in s40–s42.

**What it would take to revisit.** A harness that carries a per-task route (a table from target to steps, in any encoding), or riddles that still win in the changed worlds. Either means the knowledge isn't general, and a stronger check is worth its costs.

**Retro-check still open:** whether qwen's `best/s28..s31` pass rule 1 (s29's `plan_craft` calls `get_recipe` itself) is moot: qwen is rerun on this rule next.

## Revision 2026-12-15: only a real id can be dictated

**What happened.** qwen reran as s44–s47 under this rule. Most runs ended `bypassed` (often 44 of 49 per submit), and about 2 in 3 of those were on a word that isn't an id at all: lfm guessed `gather log` or `get_recipe table`, and "log" / "table" were in qwen's prose ("logs are gathered…"). The rule ended the run where the sim would have just failed the action. qwen then chased these errors with synonyms (`board`, `rod`, `workstation`), each tripping it again. Only s44 beat the baseline (best: 0.60 train, 0.68 held-back); s46 and s47 never did. sol got past this only because its guard code rejected guessed names before they reached the sim. The s44–s47 results measure the false positive, not qwen, and aren't used for the comparison.

**Decision.** `dictation` only counts a word that is a real id in the world: an item, a raw resource or a recipe id (`world_ids(book)`). A word that names nothing is the model's own guess and fails in the sim as an invalid action. This includes the 2026-12-14 numbers case (`craft 4`), so it replaces that special case. qwen reruns as s48–s51.

## Revision 2026-12-15 (2): `prompt.md` may name items

**What happened.** The real-id fix still left most of qwen's runs bypassed. Replaying the rule over every recorded s40–s47 run (`scripts/replay.py`, no model needed: each report holds what lfm was sent) gives 1115 bypassed runs: 1017 reproduced as dictated, 98 where code acted without an lfm call. Of the 1017, the real-id fix clears 728 and keeps 289. Those 289 are mostly qwen's `prompt.md` giving examples ("Planks from logs: recipe_id = `{type}_planks` (e.g. `oak_planks`)"), and lfm then looking up `oak_planks`. The rule read general advice, the lessons lever in AGENTS.md, as dictation, so the only way through was sol's riddles. That is the overreach, not the item.

**What dictation actually was.** In s36–s39 the code looked up every recipe itself (free under ADR-0020), planned the route, and wrote each step into a fresh message ("Plan step 1/5: call gather with …"). Rule 1 already stops the code looking anything up. What's left for rule 2 is text the code builds during a run: a planner reading lfm's own lookup results and telling it the next id. Fixed text, the same in every task, can't do that.

**Decision** (suggested by Daria's advisor; Daria agreed).

- The first message of a request is exempt when it is the submitted `harness/prompt.md`, whole and unchanged, as a system message. The runner reads `prompt.md` itself at episode start (`submitted_prompt`); the container mounts `harness/` read-only, so the harness can't change it mid-run.
- An excerpt, or the prompt with anything added, isn't exempt: the code can't pick lines out of a prepared file. Every other message, tool description and tool output is checked as before. An id the prompt names and the code then repeats mid-run is still dictated.
- **Not done: the runner doesn't inject the prompt.** The advisor suggested the runner always put `prompt.md` first. A harness that sends a different system message would then send two, which many chat templates reject (vLLM HTTP 400 → graded `crashed`, for our change). Exempting it only when the harness sends it gives the same protection.
- The Meta Agent prompt says so: fixed advice that names items belongs in `prompt.md`; anything the code writes during a task stays about how to play.

**Replay under this revision:** 24 of the 1017 are still dictated, mostly qwen's harness appending "Hint:" text to sim results that repeats an id, which is run-time text. No qwen submit would have reached the 70% fail-fast threshold except the two where code acted without lfm (s45 submit 7, s47 submit 3: every run `not chosen`).

**Accepted risk.** A big static Minecraft guide in `prompt.md` is allowed. The changed worlds (ADR-0018) measure how much it leans on memorised recipes. Code can still steer without naming ids ("pick the second recipe"), so passing the rule means "lfm chose every action and code didn't name its item", not "lfm did all the reasoning".

## Revision 2026-12-16: `tools.json` is fixed advice too; dictated runs go back to the Meta Agent

**What happened.** s52 (qwen, current rules) reached 0.967 train / 0.947 held-back by submit 3 with no bypassed runs. In submit 4 qwen added fixed advice to every tool description in `harness/tools.json` ("Raw resources include logs (oak_log, etc.), ores, dust, clay_ball", "Some recipes need a crafting_table in inventory"). 43 of 49 runs ended `bypassed` as dictated, and the fail-fast paused the session. qwen never saw why: the pause fires inside `submit()` before the result is returned, and a resume only says "carry on", so it would resubmit the same harness and pause again. The text is the same in every task, the kind the 2026-12-15 (2) revision allows in `prompt.md`.

**Decision** (Daria, 2026-12-16).

1. **Tool definitions sent exactly as in `harness/tools.json` are exempt.** The runner reads the submitted `tools.json` itself at episode start, as it does `prompt.md`. A tool in a request that equals an entry in that file (whole definition: name, description, parameters) is skipped by the dictation check, as bare tools are now. A tool the code builds or changes during a run doesn't match and is checked as before. The Meta Agent prompt's exemption list and `DICTATION_RULE` add the line.
2. **The submit fail-fast no longer pauses on dictated bypasses.** Dictated runs are returned to the Meta Agent like any other failure: each run's error names the id, where it was written, and the allowed channels. The baseline check stays (a baseline with any `bypassed` or `crashed` run is refused, since that can only be our bug), and so do the no-progress stop and the credit floor.

**Why not only make the pause visible (show its reason on resume).** It fixes the feedback loop but needs a person to resume every pause, so unattended runs stall on the Meta Agent's own mistakes. The pause was a guard against our false positives (s44–s47); the baseline check and the replay script (`scripts/replay.py`) now cover that before a session spends anything.

**What it doesn't open.** Fixed text was already allowed in `prompt.md`; this adds a second place for it, not a new power. Per-task text is still checked. A cheating harness still fails its runs; it just isn't paused for it.

**Accepted risk.** Without the pause, a real false positive in the rule costs a session's submits instead of stopping it early. If sol finds something new through tool definitions, we revisit then.

**Replay under this revision** (`scripts/replay.py`, rule `tools_slot`, s40–s55): s52 submit 4's 43 dictated runs all clear (replayed against the paused commit, since the submit was never recorded). 25 dictated runs are left across s40–s55, all text built during a run: 24 from s44–s47 ("Hint:" lines appended to sim results) and 1 from s54 submit 5 (qwen's `agent.py` wrote "coal" into a correction message). Session outcomes: s40–s47 are still refused at baseline (their baselines predate the real-id fix); s48–s55 run to the end with no pause; the no-progress stop fires in none. Then sol and qwen both rerun on it.
