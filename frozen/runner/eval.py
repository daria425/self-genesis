"""Run a harness over one bucket of tasks and summarise the results.

Loops `run_episode` over `frozen/tasks/tasks.json`, a few tasks at a time. The model config
is preflighted once for the whole set. Every episode trace in Langfuse gets the run id as
its session id and the bucket as a tag, so one eval run can be filtered in the UI.

The summary is what the gate (phase 9) compares; for train, the per-task reports are
rendered by `frozen.runner.digest` into what the Meta Agent reads. Results are written to
`runs/<run_id>/<bucket>.json`.
"""

import json
import logging
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from langfuse import get_client, propagate_attributes

from frozen.data.recipes import RecipeBook
from frozen.llm.client import OpenRouterChat
from frozen.runner.episode import TASK_RUNNER_MODEL, run_episode
from frozen.tasks.tasks import Bucket, TaskSpec, load
from harness.agent import Harness, Task, request_params

log = logging.getLogger(__name__)

RUNS = Path(__file__).resolve().parents[2] / "runs"
WORKERS = 4


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task results. Pure.

    Each result is `{"id", "tags", "report"}` or `{"id", "tags", "crash"}`. Infra errors
    (`excluded`) and crashes are counted but left out of every score.
    """
    graded = [r["report"]["grade"] for r in results if "report" in r]
    scored = [g for g in graded if not g["excluded"]]
    wins = [g for g in scored if g["success"]]

    def rate(gs: list[dict]) -> float | None:
        return _round(sum(g["success"] for g in gs) / len(gs)) if gs else None

    def avg(gs: list[dict], key: str) -> float | None:
        values = [g[key] for g in gs if g[key] is not None]
        return _round(mean(values)) if values else None

    by_tag: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        if "report" in r and not r["report"]["grade"]["excluded"]:
            for tag in r["tags"]:
                by_tag[tag].append(r["report"]["grade"])

    return {
        "tasks": len(results),
        "scored": len(scored),
        "excluded": len(graded) - len(scored),
        "crashed": sum("crash" in r for r in results),
        "success_rate": rate(scored),
        "mean_action_efficiency": avg(wins, "action_efficiency"),
        "mean_invalid_actions": avg(scored, "invalid_actions"),
        "mean_waste": avg(scored, "waste"),
        "mean_lookup_ratio": avg(wins, "lookup_ratio"),
        "mean_repeat_lookups": avg(scored, "repeat_lookups"),
        "mean_inventory_checks": avg(scored, "inventory_checks"),
        "statuses": dict(Counter(g["status"] for g in graded)),
        "by_tag": {t: {"n": len(gs), "success_rate": rate(gs)} for t, gs in sorted(by_tag.items())},
    }


def _one(spec: TaskSpec, harness: Harness, client: OpenRouterChat, book: RecipeBook,
         run_id: str, model: str) -> dict[str, Any]:
    out: dict[str, Any] = {"id": spec.id, "tags": list(spec.tags)}
    try:
        with propagate_attributes(session_id=run_id, tags=[spec.bucket],
                                  metadata={"task_id": spec.id, "bucket": spec.bucket}):
            ep = run_episode(Task(spec.target, dict(spec.start)), harness, client, book,
                             preflight=False, model=model)
        out["report"] = ep.report
    except Exception as e:  # a runner bug on one task shouldn't lose the whole eval
        log.exception("task %s crashed", spec.id)
        out["crash"] = f"{type(e).__name__}: {e}"
    return out


def run_eval(
    bucket: Bucket,
    harness: Harness | None = None,
    client: OpenRouterChat | None = None,
    book: RecipeBook | None = None,
    workers: int = WORKERS,
    run_id: str | None = None,
    out_dir: Path = RUNS,
    model: str = TASK_RUNNER_MODEL,
) -> dict[str, Any]:
    """Run every task in `bucket`; write and return `{run_id, bucket, model, summary, results}`."""
    harness = harness or Harness.load()
    client = client or OpenRouterChat()
    book = book or RecipeBook()
    # build the lazy indexes before threads share the book
    book.all(), book.get("stick"), book.smelting_for("iron_ore"), book.raw_items
    client.check_supported({**request_params(harness), "model": model})
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    specs = load(bucket)
    log.info("eval %s: %d %s tasks, model %s, %d workers",
             run_id, len(specs), bucket, model, workers)

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda s: _one(s, harness, client, book, run_id, model), specs))
    get_client().flush()

    out = {"run_id": run_id, "bucket": bucket, "model": model,
           "summary": summarize(results), "results": results}
    path = out_dir / run_id / f"{bucket}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    log.info("wrote %s", path)
    return out
