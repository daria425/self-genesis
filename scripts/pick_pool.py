"""Draw the training task pool (ADR-0018, dev only, run once).

Training data is generated on these tasks, never on the eval tasks in `tasks.json`. The pool
uses the same candidates as `pick_tasks.py` (5-60 optimal steps, at least one craft), drops
every family that has an eval task, and keeps at most PER_FAMILY items per family so large
families (stained glass, fences) don't swamp it. A quarter of the tasks get a non-empty start,
as the eval tasks do. Written once to `frozen/pool/pool.json`, outside the folders `world_hash` covers, so
adding it doesn't invalidate cached evals.

    uv run python scripts/pick_pool.py           # print the draw
    uv run python scripts/pick_pool.py --write   # write pool.json
"""

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from frozen.data.recipes import RecipeBook  # noqa: E402
from frozen.solver.solver import solve  # noqa: E402
from frozen.tasks.tasks import POOL, TASKS  # noqa: E402
from scripts.pick_tasks import (START_SHARE, SURVEY, band, candidates, family,  # noqa: E402
                                pick_start, tags)

log = logging.getLogger("pick_pool")

SEED = 20261209
PER_FAMILY = 8


def families(targets: Iterable[str]) -> set[str]:
    return {family(t) for t in targets}


def pool_rows(rows: list[dict], exclude: set[str], per_family: int, seed: int) -> list[dict]:
    """Candidate rows outside the excluded families, at most `per_family` per family, chosen
    with a fixed seed; sorted by optimal steps, then item. Pure."""
    members: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if family(r["item"]) not in exclude:
            members[family(r["item"])].append(r)
    rng = random.Random(seed)
    out = []
    for f in sorted(members):
        items = sorted(members[f], key=lambda r: r["item"])
        rng.shuffle(items)
        out += items[:per_family]
    return sorted(out, key=lambda r: (int(r["steps"]), r["item"]))


def build_pool(drawn: list[dict], seed: int, book: RecipeBook) -> list[dict]:
    """Pool entries (bucket "pool") with seeded starts for START_SHARE of them and tags; every
    entry's optimal plan is solved here, so an unsolvable start never gets written."""
    rng = random.Random(seed)
    items = [r["item"] for r in drawn]
    with_start = set(rng.sample(items, round(len(items) * START_SHARE)))
    tasks = []
    for r in drawn:
        item = r["item"]
        if item in with_start:
            start, plan = pick_start(item, rng, book)
        else:
            start, plan = {}, solve(item, {}, book)
        tasks.append({"id": item, "target": item, "start": start, "bucket": "pool",
                      "tags": tags(plan, book, start, band(int(r["steps"])))})
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", type=Path, nargs="?", const=POOL, default=None,
                        help=f"write pool.json (default path {POOL.relative_to(ROOT)})")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    with SURVEY.open() as f:
        rows = candidates(list(csv.DictReader(f)))
    eval_targets = [t["target"] for t in json.loads(TASKS.read_text())["tasks"]]
    drawn = pool_rows(rows, families(eval_targets), PER_FAMILY, SEED)
    tasks = build_pool(drawn, SEED, RecipeBook())
    shared = families(t["target"] for t in tasks) & families(eval_targets)
    if shared:
        raise SystemExit(f"pool shares families with the eval tasks: {sorted(shared)}")

    log.info("pool (seed %d, at most %d per family): %d tasks in %d families", SEED, PER_FAMILY,
             len(tasks), len(families(t["target"] for t in tasks)))
    log.info("bands: %s", dict(sorted(Counter(t["tags"][0] for t in tasks).items())))
    log.info("with a start: %d", sum(bool(t["start"]) for t in tasks))
    log.info("quirks: %s", dict(sorted(Counter(q for t in tasks for q in t["tags"][1:]).items())))
    if args.write:
        out = {"seed": SEED, "per_family": PER_FAMILY, "tasks": tasks}
        args.write.write_text(json.dumps(out, indent=2) + "\n")
        log.info("wrote %s", args.write)


if __name__ == "__main__":
    main()
