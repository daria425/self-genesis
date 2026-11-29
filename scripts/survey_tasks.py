"""Survey candidate tasks: solve every craftable item from an empty inventory (dev only).

For each item it records the optimal steps and raw cost, plus which quirks the optimal
plan runs into, so tasks for `frozen/tasks/` can be hand-picked across difficulty and
quirks. Writes a CSV and logs a summary.

    uv run python scripts/survey_tasks.py --out survey.csv
"""

import argparse
import csv
import logging
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from frozen.data.recipes import RecipeBook  # noqa: E402
from frozen.sim.rules import CRAFTING_TABLE, PICKAXE_TIER, TOOL_RULES  # noqa: E402
from frozen.sim.sim import Sim  # noqa: E402
from frozen.solver.solver import Plan, SolverError, Unsolvable, solve  # noqa: E402

log = logging.getLogger("survey")

FIELDS = ["item", "status", "steps", "raw_cost", "raw_kinds", "crafts", "smelts", "pickaxe",
          "table", "tag", "leftover", "error"]
TIER_NAME = {0: "none", 1: "wooden", 2: "stone", 3: "iron", 4: "diamond", 5: "netherite"}
STEP_BANDS = [(1, 3), (4, 9), (10, 19), (20, 39), (40, 10_000)]

_book: RecipeBook | None = None


def quirks(plan: Plan, book: RecipeBook) -> dict:
    """What the optimal plan runs into, from its actions and a replay in the sim."""
    gathered = [a[1] for a in plan.actions if a[0] == "gather"]
    crafted = [book.get(a[1]) for a in plan.actions if a[0] == "craft"]
    tier = max((PICKAXE_TIER[TOOL_RULES[g]] for g in gathered if g in TOOL_RULES), default=0)

    sim = Sim(book)
    for action in plan.actions:
        sim.do(*action)
    keep = {plan.target, CRAFTING_TABLE, *PICKAXE_TIER}
    leftover = sum(n for item, n in sim.state.inv.items() if item not in keep)

    return {
        "raw_kinds": len(set(gathered)),
        "crafts": len(crafted),
        "smelts": sum(a[0] == "smelt" for a in plan.actions),
        "pickaxe": TIER_NAME[tier],
        "table": any(r.needs_table for r in crafted),
        "tag": any(i.tag for r in crafted for i in r.ingredients),
        "leftover": leftover,
    }


def survey_one(item: str) -> dict:
    global _book
    _book = _book or RecipeBook()
    row = {"item": item}
    try:
        plan = solve(item, {}, _book)
    except Unsolvable as e:
        return {**row, "status": "unsolvable", "error": str(e)}
    except SolverError as e:
        return {**row, "status": "solver_error", "error": str(e)}
    return {**row, "status": "ok", "steps": plan.steps, "raw_cost": plan.raw_cost,
            **quirks(plan, _book)}


def summary(rows: list[dict]) -> None:
    status = Counter(r["status"] for r in rows)
    log.info("items: %d  %s", len(rows), dict(status))
    ok = [r for r in rows if r["status"] == "ok"]
    for lo, hi in STEP_BANDS:
        band = [r for r in ok if lo <= r["steps"] <= hi]
        log.info(
            "steps %3d-%-5d %4d items | smelt %3d | pickaxe %s | table %3d | leftover %3d",
            lo, hi, len(band), sum(r["smelts"] > 0 for r in band),
            dict(Counter(r["pickaxe"] for r in band)), sum(r["table"] for r in band),
            sum(r["leftover"] > 0 for r in band))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="CSV to write")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    items = sorted({r.output for r in RecipeBook().all()})
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(survey_one, items, chunksize=8))

    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary(rows)
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
