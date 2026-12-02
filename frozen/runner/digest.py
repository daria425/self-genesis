"""Compact text digest of an eval run: what the Meta Agent reads (ADR-0004).

Text, not the run JSON: the JSON's `data` fields repeat each `message`, and the nesting
roughly doubles the tokens. Every task is shown in full: grade, the solver's optimal plan,
and the run. The model's thoughts are shown only before a failed action and after the last
action (why it stopped), each cut to its last `REASONING_CHARS` characters (where the model
settles on its action), so a model that thinks at length doesn't push the digest past the
Meta Agent's context window. Langfuse keeps every thought in full.

Lives in `frozen/` so the Meta Agent can't change what it is shown. Only ever rendered for
train runs; gate and held_out results never reach the Meta Agent.
"""

import logging
from collections.abc import Mapping
from typing import Any

from frozen.data.recipes import RecipeBook
from frozen.solver.solver import Plan, items_text, plan_lines

log = logging.getLogger(__name__)

REASONING_CHARS = 500  # per model call, in the digest only; Langfuse keeps the full text


def _one_line(text: str) -> str:
    return " ".join(text.split())


def tail(text: str, limit: int = REASONING_CHARS) -> str:
    """The last `limit` characters, marked with a leading `…` if anything was cut. Pure."""
    return text if len(text) <= limit else "…" + text[-limit:]


def _summary(run: Mapping[str, Any]) -> list[str]:
    s = run["summary"]
    lines = [f"# Eval run {run['run_id']} · {run['bucket']} · model {run['model']}", "",
             "## Summary", ""]
    lines += [f"- {k}: {v}" for k, v in s.items() if k != "by_tag"]
    lines.append("- success by tag: " + ", ".join(
        f"{t} {v['success_rate']} (n={v['n']})" for t, v in s["by_tag"].items()))
    return lines


def _metrics(g: Mapping[str, Any]) -> str:
    eff = f" (action_efficiency {round(g['action_efficiency'], 3)})" \
        if g["action_efficiency"] is not None else ""
    return (f"world actions {g['action_steps']} vs optimal {g['optimal_steps']}{eff} · "
            f"get_recipe {g['recipe_lookups']} vs reference {g['reference_lookups']} "
            f"({g['repeat_lookups']} repeats) · inventory {g['inventory_checks']} · "
            f"invalid {g['invalid_actions']} · waste {g['waste']} · "
            f"total steps {g['steps']}")


def _calls(calls: list[Mapping[str, Any]], reasoning: bool = True) -> list[str]:
    out = []
    for c in calls:
        if reasoning and c.get("reasoning"):
            out.append("      » " + tail(_one_line(c["reasoning"])))
        if c.get("content"):
            out.append("      said: " + _one_line(c["content"]))
    return out


def run_lines(log_: list[Mapping[str, Any]], calls: list[Mapping[str, Any]]) -> list[str]:
    """Each action with the model calls made just before it; calls after the last action
    (e.g. the one that said done) come at the end. Reasoning is kept only before a failed
    action and at the end; what the model said (`content`) is always kept. Pure."""
    by_index: dict[int, list[Mapping[str, Any]]] = {}
    for c in calls:
        by_index.setdefault(c["actions_before"], []).append(c)
    out = []
    for i, e in enumerate(log_):
        out += _calls(by_index.pop(i, []), reasoning=not e["ok"])
        mark = "✓" if e["ok"] else "✗"
        step = f"{e['step']:3}" if e["step"] > 0 else "  -"  # refused at the step cap
        out.append(f"  {step} {mark} {' '.join([e['action'], *map(str, e['args'])])} → "
                   f"{_one_line(e['message'])}")
    for i in sorted(by_index):
        out += _calls(by_index[i])
    return out


def task_section(result: Mapping[str, Any], book: RecipeBook) -> list[str]:
    """One task: header, metrics, optimal plan, run. Pure given the book."""
    if "crash" in result:
        return [f"### {result['id']} · runner crashed, not scored", "", result["crash"]]
    rep = result["report"]
    g, task = rep["grade"], rep["task"]
    start = items_text(task["start"]) or "empty"
    status = g["status"] + (" (excluded from scores)" if g["excluded"] else "")
    lines = [f"### {g['target']} · {'success' if g['success'] else 'FAILED'} · {status}",
             f"start: {start} · tags: {' '.join(result['tags'])}", _metrics(g)]
    if g["error"]:
        lines.append(f"error: {_one_line(g['error'])}")
    plan = Plan(g["target"], tuple(tuple(a) for a in rep["plan"]["actions"]), g["optimal_raw"],
                g["optimal_steps"], tuple(rep["plan"]["lookups"]))
    lines += ["", "optimal plan (`?` = where a cold-start agent would look up a recipe):", "```",
              *plan_lines(plan, task["start"], book), "```",
              "", "run (✗ = failed; » = the model's reasoning, shown before failed actions and at the end):", "```",
              *run_lines(rep["log"], rep["model_calls"]), "```"]
    return lines


def render(run: Mapping[str, Any], book: RecipeBook) -> str:
    """The whole digest for one eval run (`runs/<run_id>/<bucket>.json`). Pure given the book."""
    lines = _summary(run) + ["", "## Tasks", ""]
    for r in run["results"]:
        lines += task_section(r, book) + [""]
    return "\n".join(lines)


if __name__ == "__main__":  # uv run python -m frozen.runner.digest runs/<run_id>/train.json
    import json
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = Path(sys.argv[1])
    text = render(json.loads(src.read_text()), RecipeBook())
    dst = src.with_suffix(".digest.md")
    dst.write_text(text + "\n")
    log.info("wrote %s (%d chars, ~%d tokens)", dst, len(text), len(text) // 4)
