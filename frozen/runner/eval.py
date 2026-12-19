"""Run a harness over one bucket of tasks and summarise the results.

Loops `run_episode` over `frozen/tasks/tasks.json`, a few tasks at a time. The model config
is preflighted once for the whole set. Every episode trace in Langfuse gets the run id as
its session id and the bucket as a tag, so one eval run can be filtered in the UI.

Tasks that end as `infra_error` (rate limits, an outage that outlasted the client's retries) are
played once more after the first pass, and the second result counts: a few lost tasks shouldn't
decide which harness is best (s10 submit 3). The ids played again are kept as `rerun`.

The summary is what the gate (phase 9) compares; for train, the per-task reports are
rendered by `frozen.runner.digest` into what the Meta Agent reads. Results are written to
`runs/<run_id>/<bucket>.json`.
"""

import hashlib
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

from frozen.data import worlds
from frozen.data.recipes import RecipeBook
from frozen.llm.client import OpenRouterChat, chat_for
from frozen.runner.container import ContainerPlayer
from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER, run_episode
from frozen.runner.play import Player, Task
from frozen.tasks.tasks import Bucket, Pool, TaskSpec, in_world, load

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
HARNESS_DIR = ROOT / "harness"


FROZEN_DIR = ROOT / "frozen"
# what decides a run's score; the rest of runner/ and llm/ don't. The episode runner does: its
# verdicts and the bypass rules (ADR-0020/0021), so a rule change re-runs the baseline.
WORLD = ("data", "grader", "sim", "solver", "tasks", "runner/episode.py")


def content_hash(paths: Sequence[Path], root: Path) -> str:
    """Hash of every file under `paths` (paths relative to `root`, and bytes), caches ignored."""
    h = hashlib.sha256()
    files = sorted(p for d in paths if d.exists() for p in ([d] if d.is_file() else d.rglob("*"))
                   if p.is_file() and "__pycache__" not in p.parts)
    for path in files:
        h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def harness_hash(root: Path = HARNESS_DIR) -> str:
    """Content hash of `root`. Identifies a harness version whether or not it's committed, so
    a baseline eval can be reused for the same harness."""
    return content_hash([root], root)


def world_hash(root: Path = FROZEN_DIR, name: str = "base") -> str:
    """Content hash of the parts of `frozen/` that decide a score: recipes, sim, grader,
    solver, tasks. A cached eval is only reused on the same world (ADR-0014 changed the sim's
    messages, and a pre-change baseline must not stand in for a new one). A variant world's
    name is part of it (ADR-0018), so its evals never stand in for the base world's."""
    content = content_hash([root / d for d in WORLD], root)
    return content if name == "base" else f"{content}:{name}"


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task results. Pure.

    Each result is `{"id", "tags", "report"}` or `{"id", "tags", "crash"}`. Infra errors
    (`excluded`) and crashes are counted but left out of every score; `cost` is what the
    Task Runner's calls cost, so it counts excluded runs too.
    """
    graded = [r["report"]["grade"] for r in results if "report" in r]
    # Runs from before the runner recorded usage have none; their thinking numbers stay None.
    used = [r["report"]["usage"] for r in results
            if "report" in r and not r["report"]["grade"]["excluded"] and "usage" in r["report"]]
    calls = sum(u["model_calls"] for u in used)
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
        "model_calls": calls if used else None,
        "reasoning_per_call": round(sum(u["reasoning_tokens"] for u in used) / calls)
        if calls else None,
        "cut_offs": sum(u["cut_offs"] for u in used) if used else None,
        # runs from before text replies were counted have none: None, not 0
        "text_replies": sum(u["text_replies"] for u in used)
        if used and all("text_replies" in u for u in used) else None,
        "cost": _round(sum(r["report"]["usage"]["cost"] for r in results
                           if "report" in r and "usage" in r["report"])) if used else None,
        "statuses": dict(Counter(g["status"] for g in graded)),
        "by_tag": {t: {"n": len(gs), "success_rate": rate(gs)} for t, gs in sorted(by_tag.items())},
    }


def infra_ids(results: Sequence[dict[str, Any]]) -> list[str]:
    """Ids of the tasks whose run ended as `infra_error`. Pure."""
    return [r["id"] for r in results
            if "report" in r and r["report"]["grade"]["status"] == "infra_error"]


def _one(spec: TaskSpec, player: Player, client: OpenRouterChat, book: RecipeBook,
         session_id: str, tags: Sequence[str], model: str, provider: str) -> dict[str, Any]:
    out: dict[str, Any] = {"id": spec.id, "tags": list(spec.tags)}
    try:
        with propagate_attributes(session_id=session_id, tags=[spec.bucket, *tags],
                                  metadata={"task_id": spec.id, "bucket": spec.bucket}):
            ep = run_episode(Task(spec.target, dict(spec.start)), player, client, book,
                             preflight=False, model=model, provider=provider)
        out["report"] = ep.report
    except Exception as e:  # a runner bug on one task shouldn't lose the whole eval
        log.exception("task %s crashed", spec.id)
        out["crash"] = f"{type(e).__name__}: {e}"
    return out


def run_eval(
    bucket: Bucket | Pool,
    player: Player | None = None,
    client: OpenRouterChat | None = None,
    book: RecipeBook | None = None,
    workers: int | None = None,
    run_id: str | None = None,
    out_dir: Path = RUNS,
    model: str = TASK_RUNNER_MODEL,
    provider: str = TASK_RUNNER_PROVIDER,
    session_id: str | None = None,
    tags: Sequence[str] = (),
    specs: Sequence[TaskSpec] | None = None,
    harness_dir: Path = HARNESS_DIR,
    world: str = "base",
) -> dict[str, Any]:
    """Run every task in `bucket`; write and return
    `{run_id, bucket, world, model, provider, harness_hash, world_hash, session_id, summary,
    dropped, results}`.

    The Langfuse session defaults to the run id; the improvement loop passes its own so an
    iteration's evals sit together. `player` runs the harness: by default `harness/` in its
    container (ADR-0022). The preflight loads it there, so no Docker or a harness that doesn't
    load stops the eval before any task. `specs` and `harness_dir` are for generating training
    data (ADR-0023): the pool's tasks, played by a harness checked out elsewhere. `world` names
    a variant (ADR-0018: `renamed`, `changed`): the tasks are set in it, and those it breaks or
    moves out of the step band are listed in `dropped` and not played.
    """
    player = player or ContainerPlayer(harness_dir)
    client = client or chat_for(provider)
    variant = worlds.world(world, book or RecipeBook())
    book = variant.book
    # build the lazy indexes before threads share the book
    book.all(), book.get("stick"), book.smelting_for("iron_ore"), book.raw_items
    client.check_supported({**player.params(), "model": model, "provider": provider})
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    session_id = session_id or run_id
    version, world_version = harness_hash(harness_dir), world_hash(name=world)
    specs, dropped = in_world(list(specs) if specs is not None else load(bucket), variant)
    if dropped:
        log.info("eval %s: %d tasks dropped in world %s: %s", run_id, len(dropped), world,
                 "; ".join(f"{k}: {v}" for k, v in dropped.items()))
    workers = workers or len(specs)  # every task at once: an eval lasts about its longest episode
    log.info("eval %s: %d %s tasks, model %s on %s, %d workers",
             run_id, len(specs), bucket, model, provider, workers)

    def play(batch: Sequence[TaskSpec], extra: Sequence[str] = ()) -> list[dict[str, Any]]:
        with ThreadPoolExecutor(min(workers, len(batch))) as pool:
            return list(pool.map(lambda s: _one(s, player, client, book, session_id,
                                                [*tags, *extra], model, provider), batch))

    results = play(specs)
    rerun = infra_ids(results)
    if rerun:
        log.info("eval %s: %d infra errors, playing them again: %s", run_id, len(rerun),
                 ", ".join(rerun))
        again = dict(zip(rerun, play([s for s in specs if s.id in rerun], ["rerun"])))
        results = [again.get(r["id"], r) for r in results]
    get_client().flush()

    out = {"run_id": run_id, "bucket": bucket, "world": world, "model": model,
           "provider": provider, "harness_hash": version, "world_hash": world_version,
           "session_id": session_id, "summary": summarize(results), "rerun": rerun,
           "dropped": dropped, "results": results}
    path = out_dir / run_id / f"{bucket}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    log.info("wrote %s", path)
    return out
