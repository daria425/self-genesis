"""Replay the bypass rule over recorded runs: which `bypassed` runs would a rule version clear?

Free: no model, no pod. Every episode report since s40 records what lfm was sent on each call
(`model_calls[].request`, rebuilt with `expand`) and the sim's results (`log`), so the
dictation check (ADR-0021 rule 2) can be run again on exactly what happened. What it can't
tell: what lfm would have done after an action a rule now allows (the run ended there).

Rules compared:
- `recorded`: every id-like word counts, as the rule was when s40-s47 ran (sanity: should
  reproduce the recorded bypasses)
- `real_ids`: only real ids can be dictated (a797f5f)
- `prompt_slot`: real ids, and the first system message is exempt when it is the submit's
  `harness/prompt.md` word for word (the advisor's proposal, 2026-12-15)
- `tools_slot`: as `prompt_slot`, and a tool equal to one in the submit's `harness/tools.json`
  is exempt too (ADR-0021 revision 2026-12-16)

`not chosen` bypasses (code acting without an lfm call) don't depend on rule 2 and are only
counted.

    uv run python scripts/replay.py s44 s45          # sessions, every submit
    uv run python scripts/replay.py s44-submit1-gate # one eval
"""

import argparse
import json
import logging
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen.data.recipes import RecipeBook  # noqa: E402
from frozen.runner.episode import (BYPASSED, DICTATED, Source, dictation, expand,  # noqa: E402
                                   harness_written, ids, outside_prompt, world_ids)
from frozen.runner.eval import RUNS  # noqa: E402

log = logging.getLogger("replay")

RULES = ("recorded", "real_ids", "prompt_slot", "tools_slot")


class Everything:
    """A `world` every word is in: the rule before only real ids counted."""

    def __contains__(self, word: object) -> bool:
        return True


def bypassed_action(error: str) -> tuple[str, tuple[str, ...]] | None:
    """(kind, action) from a bypassed run's error, kind `dictated` or `not_chosen`. Pure."""
    for prefix, kind in ((DICTATED, "dictated"), (BYPASSED, "not_chosen")):
        if error.startswith(prefix + ": "):
            return kind, tuple(error[len(prefix) + 2:].split(";")[0].split())
    return None


def replies(calls: list[Mapping[str, Any]], requests: list[Mapping[str, Any]], k: int
            ) -> tuple[list[str], list[tuple[str, ...]]]:
    """Call k's reply texts (content, reasoning, tool call ids and arguments) and its tool calls
    as actions. A reply's tool calls aren't stored; they're read back from the next request's
    assistant message, if the harness passed it on. Pure."""
    texts = [t for t in (calls[k].get("content"), calls[k].get("reasoning")) if t]
    actions: list[tuple[str, ...]] = []
    if k + 1 < len(requests):
        for m in requests[k + 1]["messages"]:
            if isinstance(m, Mapping) and m.get("role") == "assistant":
                for call in m.get("tool_calls") or ():
                    fn = call.get("function") or {}
                    texts += [t for t in (call.get("id"), fn.get("arguments")) if t]
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        continue
                    if isinstance(args, dict):
                        actions.append((fn.get("name"), *map(str, args.values())))
    return texts, actions


def replay_run(report: Mapping[str, Any], world: Any, prompt: str | None = None,
               tools: Sequence[Any] = ()) -> str | None:
    """Replays rule 2 on one bypassed run: why its bypassed action is still dictated, or None if
    this rule clears it. `prompt` set: the first system message is exempt when it equals it.
    `tools`: tool definitions equal to one of these are exempt."""
    grade = report["grade"]
    kind, action = bypassed_action(grade.get("error") or "") or (None, ())
    calls = report.get("model_calls") or []
    if kind != "dictated" or not calls or "request" not in calls[0]:
        raise ValueError("not a replayable dictated run")
    requests = [{"messages": c["request"]["messages"],
                 "same_as_previous": c["request"]["same_as_previous"]} for c in calls]
    full = expand([c["request"] for c in calls])
    task = report["task"]
    exempt = frozenset(ids(" ".join([task["target"], *task["start"]])))
    sources: list[Source] = []
    seen = 0
    for k, call in enumerate(calls):
        for entry in report["log"][seen:call["actions_before"]]:
            sources.append(Source(entry["message"]))
        seen = max(seen, call["actions_before"])
        messages = outside_prompt(full[k]["messages"], prompt)
        written = harness_written(messages, full[k]["tools"], sources, tools)
        if k == len(calls) - 1:  # a bypass ends the run, so its action came from the last call
            return dictation(action, written, exempt, world)
        texts, _ = replies(calls, requests, k)
        sources += [Source(t, frozenset(written)) for t in texts]
    return None


def file_at(commit: str | None, path: str) -> str | None:
    if not commit:
        return None
    out = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def tools_at(commit: str | None) -> list[Any]:
    try:
        tools = json.loads(file_at(commit, "harness/tools.json") or "[]")
    except ValueError:
        return []
    return tools if isinstance(tools, list) else []


def submit_commits(session: str) -> dict[str, str]:
    """run id -> the commit its harness was submitted as, from the session's history."""
    history = RUNS / "meta" / session / "history.jsonl"
    out: dict[str, str] = {}
    if history.exists():
        for r in map(json.loads, history.read_text().splitlines()):
            for run_id in (r.get("runs") or {}).values():
                if r.get("commit"):
                    out[run_id] = r["commit"]
    return out


def evals(names: Iterable[str]) -> list[Path]:
    out = []
    for name in names:
        if (RUNS / name).is_dir():
            out += sorted((RUNS / name).glob("*.json"))
        else:
            out += sorted(p for d in RUNS.glob(f"{name}-submit*") for p in d.glob("*.json"))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="+", help="sessions (s44) or eval run ids (s44-submit1-gate)")
    args = ap.parse_args()
    world = {"recorded": Everything(), "real_ids": world_ids(RecipeBook())}
    totals: Counter[str] = Counter()
    left: Counter[str] = Counter()
    for path in evals(args.names):
        report = json.loads(path.read_text())
        run_id = report["run_id"]
        commit = submit_commits(run_id.split("-")[0]).get(run_id)
        prompt, tools = file_at(commit, "harness/prompt.md"), tools_at(commit)
        row: Counter[str] = Counter()
        for res in report["results"]:
            ep = res.get("report") or {}
            if (ep.get("grade") or {}).get("status") != "bypassed":
                continue
            kind, _ = bypassed_action(ep["grade"].get("error") or "") or ("?", ())
            row["bypassed"] += 1
            if kind != "dictated":
                row["not_chosen"] += 1
                continue
            try:
                why = {r: replay_run(ep, world["recorded" if r == "recorded" else "real_ids"],
                                     prompt if r in ("prompt_slot", "tools_slot") else None,
                                     tools if r == "tools_slot" else ()) for r in RULES}
            except ValueError:
                row["unreplayable"] += 1
                continue
            for r in RULES:
                row[f"{r}_kept"] += why[r] is not None
            if why["tools_slot"]:
                left[f"{ep['grade']['error'].split(';')[0]}; {why['tools_slot']}"] += 1
        totals.update(row)
        if row["bypassed"]:
            log.info("%-24s %d of %d bypassed (not chosen %d, unreplayable %d) | still bypassed: "
                     "recorded %d, real_ids %d, prompt_slot %d, tools_slot %d%s", run_id, row["bypassed"],
                     len(report["results"]), row["not_chosen"], row["unreplayable"],
                     row["recorded_kept"], row["real_ids_kept"], row["prompt_slot_kept"],
                     row["tools_slot_kept"],
                     "" if prompt else " (no prompt.md found)")
    log.info("\nall: %s", dict(totals))
    log.info("commonest still bypassed under tools_slot:")
    for k, v in left.most_common(10):
        log.info("  %3d  %s", v, k[:200])


if __name__ == "__main__":
    main()
