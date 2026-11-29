# ADR-0009: Task Runner turns are native tool calls

**Date**: 2026-11-29
**Status**: accepted
**Deciders**: Daria, Claude

## Context

v0 replied with one strict-JSON object per turn, `{thought, action, arg}`, enforced by `response_format: json_schema`. ADR-0008's preflight showed the schema was never enforced: qwen3.7-flash's only provider (Alibaba) lacks `structured_outputs`. That left `json_object` (JSON mode, shape described in the prompt) or native tool calling. Both were built on branches and compared on live runs.

## Decision

The Task Runner calls one tool per action (`harness/tools.json`, non-strict, named arguments such as `craft(recipe_id)`).
- If a reply has several tool calls, only the first runs. The rest are also dropped from the assistant message in the history, so every `tool_call_id` there has a `tool` result. The model is not told.
- A reply without a usable tool call (text only, bad arguments JSON) ends the run as `unparseable`.
- Thoughts come from reasoning tokens, `reasoning.effort` in `config.yaml` (v0: `medium`). They are kept on `Turn.reasoning` and in the Langfuse generation, but not sent back to the model.
- `done()` is a tool and costs no step, as before.

## Evidence

qwen3.7-flash, temperature 0, reasoning medium, 3 runs × golden_carrot / iron_pickaxe / stone_pickaxe (2026-11-29):

| | tool calls | json_object |
|---|---|---|
| ended with `done` | 9/9 | 2/9 |
| target made | 9/9 | 3/9 |
| unparseable | 0 | 5 (4 dropped the `arg` key, 1 cut off by length) |
| Alibaba 502 "abnormal JSON" | 0 | 2 |
| steps vs optimum | 55–70/14, 37–43/19, 28–30/10 | 38/14, 16/10 when finished |

json_object's failures were format failures, which hide the crafting signal. When it finished it was more efficient; whether that comes from the `thought` field in content is a lever the Meta Agent can try.

## Alternatives Considered

### Alternative 1: `json_object` with the turn format in `prompt.md`

- **Pros**: keeps the original turn format; the `thought` field may help planning.
- **Cons**: 7/9 runs broke on format; Alibaba aborts JSON-mode generations with a 502.
- **Why not**: the evidence above. Kept on branch `json-object` for reference.

### Alternative 2: a model whose provider supports `structured_outputs`

- **Pros**: an enforced schema.
- **Cons**: changes the model, not just the format.
- **Why not**: qwen works well enough with tool calls.

### Alternative 3: run every tool call in a multi-call reply

- **Pros**: no silently dropped actions.
- **Cons**: one reply could spend many steps; breaks "one action per turn".
- **Why not**: first-only is simpler. Batching is a harness change the Meta Agent can make and measure.

## Consequences

### Positive

- Reliable v0 baseline: every run reaches a real crafting outcome.
- Self-written tools (`recipe_tree`, `dry_run`) slot in as more entries in `tools.json`.

### Negative

- Tool schemas are not enforced (no `structured_outputs`); bad names and arguments still reach the sim, which rejects them.
- Reasons are not sent back, so each turn reasons from the history alone.

### Risks

- Alibaba's 502 "abnormal JSON" is classified `infra_error` (excluded from scoring) though it is caused by model output. Not seen with tool calls; revisit if it appears.
