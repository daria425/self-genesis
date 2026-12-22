# ADR-0023: LoRA pilot on qwen's best harness

**Date**: 2026-12-18
**Status**: accepted, revised 2026-12-20 (see the revision at the end)
**Deciders**: Daria, Claude

## Context

The question for the next stage (README "Next"): can lfm learn, in its weights, the habits the Meta Agent's harness search found for it, so it keeps the gains without the harness? The full comparison (ADR-0018: five arms, changed worlds, repeats) costs ~$35–45 plus building the changed worlds. A pilot answers the first half cheaply: does fine-tuning on the best harness's runs make *plain* lfm better in the original world at all? If not, the full comparison isn't worth paying for.

## Decision

1. **Source harness:** the best finalized pick of s56–s59 by its finalize means (train success, then held-back success, then train action efficiency; ADR-0010 revision 2026-12-16), never by held_out, so held_out stays a clean measure. Before s59: s56 submit 3 (`6ee176a`, 0.922 / 0.895), in effect a prompt rewrite.
2. **Data:** the source harness plays the 331-task pool (ADR-0018; no family shared with an eval task) **4 times** (`scripts/generate.py`), through the normal episode runner, so the bypass rule applies. One report per sample (`runs/gen-<commit>-s<n>/pool.json`), workers capped at 40 for the box's 4 GB. `run_eval` takes an explicit task list and harness folder for this; `scripts/eval.py` is unchanged and still can't load the pool.
3. **Training set** (`frozen/train/sft.py`, pure; `scripts/build_sft.py`): runs that succeeded and ended `done`; one example per run, the conversation rebuilt from the recorded requests (`expand`), with **lfm's reasoning kept** on every assistant turn. The source harness's system prompt and tools are replaced by the bare ones (`main`'s `harness/prompt.md` and `tools.json`), so the habits must live in the weights. A run that called a tool the bare harness doesn't offer is dropped. 10% of tasks (by task, not by run) held aside for validation loss.
4. **Training** (`scripts/train_lora.py`, on a new RunPod 4090 pod): LoRA r=16 on all linear layers, 2–3 epochs, loss on assistant turns only. New dependencies `peft`, `trl` in an optional `train` group, installed only on the pod.
5. **Arms**, both with the bare harness: plain lfm and lfm + adapter (served by vLLM `--enable-lora` under its own model name). Each on all 60 eval tasks (train, held-back, held_out; none in the training data), 3 times.
6. **Decision rule, fixed now:** go to the full comparison only if the adapter arm beats plain lfm on held-back and held_out success by more than the spread between its own reruns.

## Alternatives Considered

### One example per model call (input exactly as sent, target that call's reasoning and tool call)
- **Pros**: matches inference exactly (the harness never sends earlier reasoning back).
- **Cons**: ~40 examples per run, each repeating the whole history: ~15× the tokens.
- **Why not**: too slow for a pilot. One sequence per run carries earlier turns' reasoning that inference won't show; accepted as a known mismatch.

### Strip reasoning, train on tool calls only
- **Why not**: Daria: keep it; the habits are in how lfm thinks, not only in what it calls.

### 2 samples per task
- **Why not**: Daria: 4, more data for ~$5 more.

## Consequences

- Positive: a cheap go / no-go before the expensive comparison; the data and training pieces are reused by the full comparison.
- Negative: the pilot says nothing about transfer (no changed worlds yet). New dependencies, pod-only.
- Risks: one sequence per run can be long (an estimated 10–25k tokens); training may take several hours rather than one. Few successful runs on the hardest pool tasks, so the data leans towards easier tasks.

## Cost (estimate)

Generation: ~1,324 episodes at ~1.75 episodes/min (from eval timings) ≈ 12–13 h ≈ $11. Training: ~2–5 h ≈ $2–5. Evals: 2 arms × 3 reps × 60 tasks ≈ 3–4 h ≈ $3. Total ≈ $16–20.

## Revision 2026-12-20: worlds first, one example per move, s59

- **Order:** no separate pilot. Daria: a feasibility check that can't test transfer would need redoing anyway, so the changed worlds were built first (ADR-0018 revision 2026-12-19), and the trained lfm is evaluated in all three worlds (base, changed, renamed) from the start. The decision rule (point 6) now reads per world.
- **Source harness:** s59 submit 5 (`024fc8f`), a prompt change only. Over 3 evals in the original world: 0.90–0.93 train, 0.89–0.95 held-back, 0.82–1.0 held_out; it keeps its lead in the changed world and loses it in the renamed one (README).
- **Data world:** the pool is played in the original world only. s59 barely succeeds in the renamed world, so there's little to learn there, and the changed world stays unseen, the clean test of habits vs memory.
- **One example per move** replaces one per run (the alternative above becomes the decision). The input is exactly what lfm was sent for that move: bare system prompt and tools, the task, earlier moves without their reasoning; the target is that move's reasoning and tool call. This matches inference, which one sequence per run didn't. To keep the ~15× token cost down, about one move in five is kept per run (hashed by run, task and move, so stable), always the first move and the closing `done`. Validation is still split by task.

## Revision 2026-12-21: how training is built

- **`scripts/train_lora.py` is our own short loop** on `transformers` and `peft`; `trl` is dropped, since training only on the last turn, one example at a time, needed little else. The versions are pinned in the script's instructions and installed on the pod, not in an optional dependency group.
- **2 epochs**, the adapter saved after each. A timed test comes first, and the full run waits for its numbers.

## Revision 2026-12-22: position bug, retrain, result

- **Bug:** `transformers` 5.27.1 ignores lfm's `partial_rotary_factor: 0.5` on its 6 full-attention layers, so training saw position information vLLM (and Liquid's own code) never uses. Found by scoring the same 100 validation moves in both: plain lfm 0.82 in training code vs 0.49 in vLLM. Evals were unaffected (they run on vLLM). `train_lora.py` now zeroes those frequencies (`fix_positions`, `a290d77`); after the fix plain lfm scores 0.489 in both.
- **Retrain** (`runs/lora/024fc8f-rope`), settings otherwise unchanged: validation loss 0.489 → 0.185 (epoch 1) → 0.174 (epoch 2); 0.176 through vLLM. The first adapter (unfixed) was 0.273 through vLLM.
- **Serving:** vLLM 0.34 loads the adapter directly, but only knows `gate_proj`, which transformers saves as `g_proj`; `scripts/vllm_adapter.py` writes a renamed copy.
- **Result** (epoch 2, bare harness, 60 tasks × 3 worlds × 3 reps; train / held-back / held_out success):

  | World   | Plain lfm                         | Trained lfm                       |
  | ------- | --------------------------------- | --------------------------------- |
  | base    | 0.23–0.33 / 0.11–0.21 / 0.09–0.18 | 0.87–0.93 / 0.84–0.95 / 0.82–0.91 |
  | changed | 0.20–0.23 / 0.16–0.26 / 0.09–0.27 | 0.90–0.97 / 0.90–0.95 / 0.91–1.0  |
  | renamed | 0.13–0.17 / 0.00 / 0.09           | 0.17–0.20 / 0.05–0.10 / 0.09      |

  The decision rule (point 6) is met in base and changed, by far more than the rerun spread; trained lfm with the bare harness matches plain lfm with s59's harness. In renamed it isn't (held-back 0.05–0.10 vs 0.00 is one or two tasks, inside the spread; held_out equal). There lfm guesses real Minecraft names for raw materials and ends 45 of 180 games with a text reply (`unparseable`; none in the other worlds). Possible follow-up, not decided: train on copies with names randomly swapped, test on an unseen name set.
- **Cost:** retrain pod ~7.5 h, eval pod ~9.2 h (trained lfm's games run longer than plain lfm's), both $0.89/h.
