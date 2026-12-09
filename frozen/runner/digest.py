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


def _thinking(u: Mapping[str, Any]) -> str:
    return (f"model calls {u['model_calls']} · reasoning {u['reasoning_tokens']} tokens · "
            f"cut off {u['cut_offs']}"
            + (f" · text replies {u['text_replies']}" if "text_replies" in u else ""))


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
    if "usage" in rep:
        lines.append(_thinking(rep["usage"]))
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


def read_task(run: Mapping[str, Any], task_id: str, book: RecipeBook) -> str:
    """One task's full section from a run, as the Meta Agent's `read_task` tool shows it. Pure
    given the book."""
    for r in run["results"]:
        if r["id"] == task_id:
            return "\n".join(task_section(r, book))
    return (f"error: no task {task_id!r}; the training tasks are: "
            + ", ".join(r["id"] for r in run["results"]))


def task_row(result: Mapping[str, Any]) -> dict[str, Any] | None:
    """success / action_efficiency / invalid / waste / model calls / reasoning tokens / cut-offs of one
    task (the last three None for runs recorded before usage was); None if it crashed or is excluded
    from scores (an infra error), so it isn't compared. Pure."""
    if "crash" in result or result["report"]["grade"]["excluded"]:
        return None
    g, u = result["report"]["grade"], result["report"].get("usage") or {}
    return {"success": g["success"], "eff": g["action_efficiency"], "invalid": g["invalid_actions"],
            "waste": g["waste"], "calls": u.get("model_calls"), "reasoning": u.get("reasoning_tokens"),
            "cut": u.get("cut_offs")}


def _change(before: Mapping[str, Any], after: Mapping[str, Any]) -> str:
    """better / worse / '' for one task: success first, then efficiency, then invalid."""
    if before["success"] != after["success"]:
        return "better" if after["success"] else "worse"
    for key, sign in (("eff", 1), ("invalid", -1)):
        b, a = before[key], after[key]
        if b is not None and a is not None and a != b:
            return "better" if (a - b) * sign > 0 else "worse"
    return ""


def _fmt(v: Any) -> str:
    return "–" if v is None else str(round(v, 2))


def _usage_cols(a: Mapping[str, Any], b: Mapping[str, Any] | None = None) -> str:
    """`   calls … reasoning … cut off …` for one task (or before → after), or "" when neither run has them."""
    if a["calls"] is None and (b is None or b["calls"] is None):
        return ""
    if b is None:
        return (f"   calls {_fmt(a['calls'])}   reasoning {_fmt(a['reasoning'])}   "
                f"cut off {_fmt(a['cut'])}")
    return (f"   calls {_fmt(b['calls'])} → {_fmt(a['calls'])}   "
            f"reasoning {_fmt(b['reasoning'])} → {_fmt(a['reasoning'])}   "
            f"cut off {_fmt(b['cut'])} → {_fmt(a['cut'])}")


def task_lines(run: Mapping[str, Any], prev: Mapping[str, Any]) -> list[str]:
    """One line per training task: this run against `prev`, with changes marked. Pure."""
    before = {r["id"]: task_row(r) for r in prev["results"]}
    width = max((len(r["id"]) for r in run["results"]), default=0)
    out = []
    for r in run["results"]:
        a, b = task_row(r), before.get(r["id"])
        name = r["id"].ljust(width)
        if a is None:
            out.append(f"  {name}  not scored ({'runner crashed' if 'crash' in r else 'infra error'})")
            continue
        if b is None:
            out.append(f"  {name}  {'✓' if a['success'] else '✗'}   eff {_fmt(a['eff'])}   "
                       f"invalid {a['invalid']}   waste {a['waste']}" + _usage_cols(a))
            continue
        mark = _change(b, a)
        out.append(f"  {name}  {'✓' if b['success'] else '✗'} → {'✓' if a['success'] else '✗'}   "
                   f"eff {_fmt(b['eff'])} → {_fmt(a['eff'])}   invalid {b['invalid']} → {a['invalid']}   "
                   f"waste {b['waste']} → {a['waste']}"
                   + _usage_cols(a, b)
                   + (f"   ← {mark}" if mark else ""))
    return out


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
