"""Fine-tuning examples from recorded runs (ADR-0023). Pure.

One example per move, from runs that succeeded and ended `done`: the input is exactly what lfm
was sent for that move (rebuilt from the report's recorded requests, earlier moves without their
reasoning, as at inference), the target is that move's reasoning and tool call. The source
harness's system prompt and tools are swapped for the bare ones, so a model trained on it must
carry the habits itself. The task message is kept as sent. About one move in five is kept (always
the first move and the closing `done`), so long runs don't swamp the data with near-copies.

A run is dropped, with a reason, when it can't be rebuilt faithfully: its assistant turns don't
line up one to one with the calls that made a tool call (a harness that re-asks or makes extra
calls), or it called a tool the bare harness doesn't offer.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from frozen.runner.episode import expand

DONE = {"name": "done", "arguments": "{}"}


def examples(report: Mapping[str, Any], bare_prompt: str, bare_tools: Sequence[Mapping[str, Any]],
             key: str = "", share: float = 0.2) -> tuple[list[dict[str, Any]], str]:
    """(the run's examples, "") or ([], why it was dropped). `key` (e.g. run and task id) makes
    which moves are kept stable but different across runs."""
    grade = report["grade"]
    if not grade.get("success") or grade.get("status") != "done" or grade.get("excluded"):
        return [], "not a success that ended done"
    calls = report["model_calls"]
    acting = [i for i, c in enumerate(calls) if c.get("tool_call")]
    if not acting:
        return [], "no tool calls"
    sent = expand([c["request"] for c in calls])
    history = sent[-1]["messages"]
    if [m["role"] for m in history[:2]] != ["system", "user"]:
        return [], "doesn't start with a system prompt and the task"
    turns = [m for m in history if m["role"] == "assistant"]
    if len(turns) + 1 != len(acting):
        return [], "assistant turns don't line up with the calls that acted"
    offered = {t["function"]["name"] for t in bare_tools}
    used = {tc["function"]["name"] for m in turns for tc in m.get("tool_calls") or ()}
    if used - offered:
        return [], f"called a tool the bare harness lacks: {', '.join(sorted(used - offered))}"

    done = {"role": "assistant", "content": None,
            "tool_calls": [{"id": "done", "type": "function", "function": DONE}]}
    out = []
    for move, (i, reply) in enumerate(zip(acting, [*turns, done])):
        last = move == len(acting) - 1
        if not (move == 0 or last or _kept(f"{key}:{move}", share)):
            continue
        seen = sent[i]["messages"]
        messages = [{"role": "system", "content": bare_prompt}, *seen[1:],
                    {**reply, "reasoning": calls[i].get("reasoning")}]
        out.append({"move": move, "messages": messages, "tools": list(bare_tools)})
    return out, ""


def _kept(key: str, share: float) -> bool:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") / 2**32 < share


def is_validation(task_id: str, share: float = 0.1) -> bool:
    """Whether a task's examples go to the validation set: stable across runs and machines, and
    by task, so no task is on both sides."""
    return _kept(task_id, share)


def build(reports: Iterable[tuple[str, str, Mapping[str, Any]]], bare_prompt: str,
          bare_tools: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """`reports`: (run id, task id, report). Returns train and validation examples, how many
    runs they came from, and a count of why runs were dropped."""
    out: dict[str, Any] = {"train": [], "validation": [], "runs_used": 0, "dropped": {}}
    for run_id, task_id, report in reports:
        exs, why = examples(report, bare_prompt, bare_tools, key=f"{run_id}:{task_id}")
        if not exs:
            out["dropped"][why] = out["dropped"].get(why, 0) + 1
            continue
        out["runs_used"] += 1
        side = "validation" if is_validation(task_id) else "train"
        out[side].extend({"task": task_id, "run": run_id, **ex} for ex in exs)
    return out


def jsonl(examples: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(e) + "\n" for e in examples)
