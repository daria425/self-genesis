"""Pick the fixed task set from the survey (dev only, run once).

Reads `frozen/tasks/survey.csv` (from `scripts/survey_tasks.py`), keeps candidates with real
crafting depth and groups them into families, so near-duplicates (red_bed, blue_bed) count
as one, then draws one item per family with a fixed seed, per difficulty band, and checks
that the draw covers every quirk. Bucket split and starting inventories come next; for now
this prints the draw.

    uv run python scripts/pick_tasks.py
"""

import argparse
import csv
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from frozen.data.recipes import RecipeBook  # noqa: E402
from frozen.sim.sim import Sim  # noqa: E402
from frozen.solver.solver import Plan, SolverError, Unsolvable, solve  # noqa: E402
from scripts.survey_tasks import quirks as plan_quirks  # noqa: E402

SURVEY = ROOT / "frozen" / "tasks" / "survey.csv"
TASKS = ROOT / "frozen" / "tasks" / "tasks.json"
PLANS = ROOT / "frozen" / "tasks" / "plans.md"

log = logging.getLogger("pick_tasks")

MIN_STEPS, MAX_STEPS = 5, 60
BANDS = [(5, 9), (10, 19), (20, 39), (40, 60)]
PER_BAND = {(5, 9): 16, (10, 19): 16, (20, 39): 16, (40, 60): 12}
SEED = 20261130
SPLIT = {"train": 0.5, "gate": 0.3, "held_out": 0.2}
START_SHARE = 0.25  # share of each bucket that gets a non-empty start
MIN_START_STEPS = 3  # a start must leave at least this many optimal steps...
MIN_START_SHARE = 0.5  # ...and at least this share of the empty-start optimum
# Hand-review swaps, drawn item -> replacement, applied after the draw. Keeps the final list
# reproducible from SEED + SWAPS.
SWAPS: dict[str, str] = {}
REQUIRED = frozenset({"smelt", "pickaxe:wooden", "pickaxe:stone", "pickaxe:iron", "table",
                      "tag", "leftover"})

COLOURS = ["white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
           "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black"]
WOODS = ["oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "pale_oak", "mangrove",
         "cherry", "bamboo", "crimson", "warped", "poplar"]
COPPER_STATES = ["waxed", "exposed", "weathered", "oxidized"]
MODIFIERS = ["polished", "cracked", "chiseled", "smooth", "mossy", "cut", "cobbled", "stripped",
             "dark", "infested", "potent"]
# Kinds of item whose first word is a motif, not a material.
KINDS = ["banner_pattern", "smithing_template"]

# Whole `_`-separated tokens, anywhere in the id (stripped_oak_wood, cut_red_sandstone).
# Longest first, so light_blue goes before blue and dark_oak before oak.
_VARIANT = re.compile(
    r"(?:^|_)(?:"
    + "|".join(sorted(COLOURS + WOODS + COPPER_STATES + MODIFIERS, key=len, reverse=True))
    + r")(?=_|$)"
)


def family(item: str) -> str:
    """The item's material, so shapes and variants of it count as one family.

    Colour, wood, copper-state and modifier words are removed, then the first word left is
    the family: red_bed -> bed, granite_slab and polished_granite -> granite,
    red_nether_brick_stairs -> nether. Coarse on purpose: a too-big family only costs
    choice, a too-small one lets a lesson leak across buckets.
    """
    for kind in KINDS:
        if item.endswith(kind):
            return kind
    key = _VARIANT.sub("", item).strip("_")
    # bricks and brick_slab are one material
    return key.split("_")[0].removesuffix("s") if key else item


def band(steps: int) -> tuple[int, int] | None:
    return next(((lo, hi) for lo, hi in BANDS if lo <= steps <= hi), None)


def candidates(rows: list[dict]) -> list[dict]:
    """Solvable items within the step range that need at least one craft."""
    return [r for r in rows
            if r["status"] == "ok"
            and MIN_STEPS <= int(r["steps"]) <= MAX_STEPS
            and int(r["crafts"]) >= 1]


def quirks(row: dict) -> frozenset[str]:
    """Which quirks the item's optimal plan (from an empty start) runs into."""
    q = {f"pickaxe:{row['pickaxe']}"}
    if int(row["smelts"]) > 0:
        q.add("smelt")
    if row["table"] == "True":
        q.add("table")
    if row["tag"] == "True":
        q.add("tag")
    if int(row["leftover"]) > 0:
        q.add("leftover")
    return frozenset(q)


def draw(rows: list[dict], seed: int) -> list[dict]:
    """One item per family, PER_BAND families per band; no family twice in the whole draw.

    Families are drawn uniformly (not items), so 16-colour sets aren't overweighted. Bands go
    scarcest first, so a family that spans bands isn't used up before the band that needs it.
    """
    rng = random.Random(seed)
    used: set[str] = set()
    out: list[dict] = []
    for b in sorted(BANDS, key=lambda b: len({family(r["item"]) for r in rows
                                              if band(int(r["steps"])) == b})):
        members: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            if band(int(r["steps"])) == b and family(r["item"]) not in used:
                members[family(r["item"])].append(r)
        fams = sorted(members)
        rng.shuffle(fams)
        if len(fams) < PER_BAND[b]:
            raise ValueError(f"band {b}: only {len(fams)} families for {PER_BAND[b]} tasks")
        for f in fams[:PER_BAND[b]]:
            out.append(rng.choice(sorted(members[f], key=lambda r: r["item"])))
            used.add(f)
    return sorted(out, key=lambda r: (int(r["steps"]), r["item"]))


def missing(drawn: list[dict]) -> set[str]:
    return set(REQUIRED) - set().union(*(quirks(r) for r in drawn))


def cover(drawn: list[dict], rows: list[dict], seed: int) -> tuple[list[dict], list[str]]:
    """Swap items in until every REQUIRED quirk is covered; deterministic for a seed.

    For a missing quirk, take the first unused-family candidate with it (in seeded order) and
    swap out the last-drawn item of the same band whose removal uncovers nothing else.
    Returns the new draw and a log of the swaps (or of quirks that couldn't be covered).
    """
    drawn = list(drawn)
    notes: list[str] = []
    pool = sorted(rows, key=lambda r: r["item"])
    random.Random(seed).shuffle(pool)
    for q in sorted(missing(drawn)):
        if q not in missing(drawn):
            continue
        swapped = False
        for cand in pool:
            if q not in quirks(cand) or family(cand["item"]) in {family(r["item"]) for r in drawn}:
                continue
            b = band(int(cand["steps"]))
            for victim in reversed([r for r in drawn if band(int(r["steps"])) == b]):
                trial = [cand if r is victim else r for r in drawn]
                if missing(trial) <= missing(drawn) - {q}:
                    drawn = trial
                    notes.append(f"{q}: {victim['item']} -> {cand['item']}")
                    swapped = True
                    break
            if swapped:
                break
        if not swapped:
            notes.append(f"{q}: no swap found")
    return sorted(drawn, key=lambda r: (int(r["steps"]), r["item"])), notes


def split(drawn: list[dict], seed: int) -> dict[str, str]:
    """item -> bucket, SPLIT shares within each band, so every bucket gets the same mix.

    Tries seed, seed+1, ... until every bucket covers every REQUIRED quirk (or gives up after
    1000 tries and keeps the last); returns the mapping and logs the seed used.
    """
    for s in range(seed, seed + 1000):
        rng = random.Random(s)
        out: dict[str, str] = {}
        for b in BANDS:
            items = sorted(r["item"] for r in drawn if band(int(r["steps"])) == b)
            rng.shuffle(items)
            n_train = round(len(items) * SPLIT["train"])
            n_gate = round(len(items) * SPLIT["gate"])
            for i, item in enumerate(items):
                out[item] = ("train" if i < n_train else
                             "gate" if i < n_train + n_gate else "held_out")
        by_bucket = {k: [r for r in drawn if out[r["item"]] == k] for k in SPLIT}
        if not any(missing(rows) for rows in by_bucket.values()):
            break
    log.info("split seed %d", s)
    return out


def start_options(plan: Plan, book: RecipeBook) -> list[dict[str, int]]:
    """Candidate starts from the plan itself: each crafted or smelted non-target item, in the
    quantity the plan makes of it (a pickaxe, the crafting table, an intermediate)."""
    made: Counter[str] = Counter()
    for kind, arg in plan.actions:
        if kind == "craft":
            r = book.get(arg)
            made[r.output] += r.count
        elif kind == "smelt":
            made[book.smelting_for(arg).output] += book.smelting_for(arg).count
    return [{item: n} for item, n in sorted(made.items()) if item != plan.target]


def pick_start(target: str, rng: random.Random, book: RecipeBook) -> tuple[dict[str, int], Plan]:
    """A seeded start from the target's own optimal plan that the solver can still solve and
    that leaves at least MIN_START_STEPS and MIN_START_SHARE of the empty-start optimum, with
    its plan; ({}, empty-start plan) if none does."""
    base = solve(target, {}, book)
    options = start_options(base, book)
    rng.shuffle(options)
    for start in options:
        try:
            plan = solve(target, start, book)
        except (Unsolvable, SolverError):
            continue
        if plan.steps >= max(MIN_START_STEPS, MIN_START_SHARE * base.steps):
            return start, plan
    return {}, base


def tags(plan: Plan, book: RecipeBook, start: dict[str, int], drawn_band: tuple[int, int]
         ) -> list[str]:
    """Descriptive tags: the band the item was drawn from (empty-start steps, so a start
    doesn't move it), then quirks from the task's own optimal plan (with its start)."""
    q = plan_quirks(plan, book)
    out = [f"band:{drawn_band[0]}-{drawn_band[1]}"]
    if q["smelts"]:
        out.append("smelt")
    if q["pickaxe"] != "none":
        out.append(f"pickaxe:{q['pickaxe']}")
    out += [k for k in ("table", "tag") if q[k]]
    if q["leftover"]:
        out.append("leftover")
    if start:
        out.append("start")
    return out


def build(drawn: list[dict], seed: int, book: RecipeBook) -> tuple[list[dict], dict[str, Plan]]:
    """Buckets, starts and tags for the drawn items, as tasks.json entries, plus each task's
    optimal plan (for the plan view)."""
    buckets = split(drawn, seed)
    rng = random.Random(seed)
    with_start: set[str] = set()
    for k in SPLIT:
        items = sorted(i for i, b in buckets.items() if b == k)
        with_start |= set(rng.sample(items, round(len(items) * START_SHARE)))
    tasks, plans = [], {}
    for r in drawn:
        item = r["item"]
        if item in with_start:
            start, plan = pick_start(item, rng, book)
            if not start:
                log.warning("%s: no valid start, kept empty", item)
        else:
            start, plan = {}, solve(item, {}, book)
        plans[item] = plan
        tasks.append({"id": item, "target": item, "start": start, "bucket": buckets[item],
                      "steps": plan.steps, "tags": tags(plan, book, start, band(int(r["steps"])))})
    return tasks, plans


def _items(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {i}" for i, n in counts.items())


def plan_lines(plan: Plan, start: dict[str, int], book: RecipeBook) -> list[str]:
    """The optimal plan replayed in the sim, one line per step with what it used and made.

    Each reference lookup (`plan.lookups`) gets an unnumbered `?` line just before the
    first step that makes its item: where a cold-start agent would call `get_recipe`.
    """
    sim = Sim(book, start)
    pending = list(plan.lookups)
    lines = []
    for n, action in enumerate(plan.actions, 1):
        res = sim.do(*action)
        used, made = res.data.get("used", {}), res.data.get("made", {})
        for item in [i for i in pending if i in made]:
            lines.append(f"   ? get_recipe {item}")
            pending.remove(item)
        burned = res.data.get("burned")
        note = f" (burned {burned} as fuel)" if burned else ""
        lines.append(f"{n:3}. {action[0]:<6} {action[1]:<34} "
                     + (f"{_items(used)} -> " if used else "") + _items(made) + note)
    return lines


def plan_view(tasks: list[dict], plans: dict[str, Plan], book: RecipeBook) -> str:
    """Markdown: every task by bucket, with its optimal plan step by step."""
    out = ["# Task plans", "",
           f"Optimal plan per task from the solver, replayed in the sim (seed {SEED}). "
           "Generated by `scripts/pick_tasks.py`; do not edit.", "",
           "Numbered lines are world actions, the optimum `action_efficiency` compares "
           "against. `?` lines are the reference lookups: one `get_recipe` per item the plan "
           "crafts or smelts, placed before the first step that makes it. `lookup_ratio` "
           "compares the agent's `get_recipe` calls against their count. They don't count as "
           "steps here.", ""]
    for k in SPLIT:
        out += [f"## {k}", ""]
        for t in (t for t in tasks if t["bucket"] == k):
            start = _items(t["start"]) or "empty"
            out += [f"### {t['target']}", "",
                    f"{t['steps']} steps · {len(plans[t['target']].lookups)} lookups · "
                    f"start: {start} · {' '.join(t['tags'])}", "", "```",
                    *plan_lines(plans[t["target"]], t["start"], book), "```", ""]
    return "\n".join(out)


def apply_swaps(drawn: list[dict], rows: list[dict], swaps: dict[str, str]) -> list[dict]:
    by_item = {r["item"]: r for r in rows}
    return [by_item[swaps[r["item"]]] if r["item"] in swaps else r for r in drawn]


def show_tasks(tasks: list[dict]) -> None:
    for k in SPLIT:
        ts = [t for t in tasks if t["bucket"] == k]
        log.info("%s (%d):", k, len(ts))
        for t in ts:
            log.info("  %2d  %-30s %-28s %s", t["steps"], t["target"],
                     ",".join(f"{i}:{n}" for i, n in t["start"].items()), " ".join(t["tags"]))


def show_draw(drawn: list[dict], notes: list[str]) -> None:
    log.info("draw (seed %d): %d tasks", SEED, len(drawn))
    for r in drawn:
        log.info("  %2s steps  %-32s %-22s %s", r["steps"], r["item"], family(r["item"]),
                 " ".join(sorted(quirks(r) - {"pickaxe:none"})))
    counts = Counter(q for r in drawn for q in quirks(r))
    log.info("quirk counts: %s", dict(sorted(counts.items())))
    for n in notes:
        log.info("swap %s", n)
    if missing(drawn):
        log.warning("uncovered quirks: %s", sorted(missing(drawn)))


def report(rows: list[dict]) -> None:
    fams: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        fams[family(r["item"])].append(r["item"])
    log.info("candidates: %d items in %d families", len(rows), len(fams))
    log.info("largest families:")
    for key, items in sorted(fams.items(), key=lambda kv: -len(kv[1]))[:25]:
        log.info("  %-24s %3d  %s", key, len(items), ", ".join(sorted(items)[:4]))
    for lo, hi in BANDS:
        b = [r for r in rows if band(int(r["steps"])) == (lo, hi)]
        log.info("band %2d-%-2d %3d items %3d families | smelt %3d | pickaxe %s",
                 lo, hi, len(b), len({family(r["item"]) for r in b}),
                 sum(int(r["smelts"]) > 0 for r in b), dict(Counter(r["pickaxe"] for r in b)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--survey", type=Path, default=SURVEY)
    parser.add_argument("--write", type=Path, nargs="?", const=TASKS, default=None,
                        help=f"write tasks.json (default path {TASKS.relative_to(ROOT)})")
    parser.add_argument("--plans", type=Path, default=PLANS, help="plan view to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    with args.survey.open() as f:
        rows = candidates(list(csv.DictReader(f)))
    report(rows)
    drawn, notes = cover(draw(rows, SEED), rows, SEED)
    drawn = apply_swaps(drawn, rows, SWAPS)
    show_draw(drawn, notes)
    book = RecipeBook()
    tasks, plans = build(drawn, SEED, book)
    show_tasks(tasks)
    args.plans.write_text(plan_view(tasks, plans, book))
    log.info("wrote %s", args.plans)
    if args.write:
        for t in tasks:
            del t["steps"]  # the solver recomputes the optimum per episode
        out = {"seed": SEED, "swaps": SWAPS, "tasks": tasks}
        args.write.write_text(json.dumps(out, indent=2) + "\n")
        log.info("wrote %s", args.write)


if __name__ == "__main__":
    main()
