"""The fixed task set: load and validate `tasks.json`.

`tasks.json` is written once by `scripts/pick_tasks.py` and committed; it is never re-drawn at
eval time. If a world or solver change breaks a task, `validate` catches it and the fix is a
hand swap (`SWAPS` in the pick script), not a new draw.

`TaskSpec` is frozen data only; the runner turns it into `frozen.runner.play.Task`, so nothing
in `frozen/` depends on `harness/`.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from frozen.data.recipes import RecipeBook, strip
from frozen.data.worlds import World
from frozen.sim.rules import STEP_CAP
from frozen.solver.solver import SolverError, Unsolvable, solve

TASKS = Path(__file__).parent / "tasks.json"
POOL = Path(__file__).parent.parent / "pool" / "pool.json"  # training tasks only, never evaluated (ADR-0018)

STEP_BAND = (5, 60)  # optimal steps a task may take (journal/0005); `scripts/pick_tasks.py`
MIN_START_STEPS = 3  # a task with a starting inventory may be this short

Bucket = Literal["train", "gate", "held_out"]
BUCKETS: tuple[Bucket, ...] = ("train", "gate", "held_out")
Pool = Literal["pool"]


@dataclass(frozen=True)
class TaskSpec:
    """Make 1 `target` from `start`; `bucket` says who may see it (journal/0005)."""

    id: str
    target: str
    bucket: Bucket | Pool
    start: Mapping[str, int] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", MappingProxyType(dict(self.start)))
        object.__setattr__(self, "tags", tuple(self.tags))


def load(bucket: Bucket | None = None, path: Path = TASKS) -> list[TaskSpec]:
    """All tasks, or only one bucket's, in file order."""
    data = json.loads(path.read_text())
    specs = [TaskSpec(id=t["id"], target=t["target"], bucket=t["bucket"],
                      start=t.get("start", {}), tags=t.get("tags", ()))
             for t in data["tasks"]]
    for s in specs:
        if s.bucket not in BUCKETS:
            raise ValueError(f"task {s.id}: unknown bucket {s.bucket!r}")
    return [s for s in specs if bucket is None or s.bucket == bucket]


def load_pool(path: Path = POOL) -> list[TaskSpec]:
    """The training pool, in file order. Kept out of `tasks.json` so no eval can load it."""
    data = json.loads(path.read_text())
    return [TaskSpec(id=t["id"], target=t["target"], bucket="pool", start=t.get("start", {}),
                     tags=t.get("tags", ())) for t in data["tasks"]]


def validate(spec: TaskSpec, book: RecipeBook, band: tuple[int, int] | None = None) -> list[str]:
    """Why the task is broken under the current world and solver; [] if it's fine. With
    `band`, an optimum outside it is a problem too."""
    known = book.raw_items | {r.output for r in book.all()}
    target = strip(spec.target)
    problems = []
    if target not in known:
        problems.append(f"unknown target {spec.target}")
    for item, n in spec.start.items():
        if strip(item) not in known:
            problems.append(f"unknown start item {item}")
        if n < 1:
            problems.append(f"start {item}: count {n} < 1")
    if any(strip(item) == target and n >= 1 for item, n in spec.start.items()):
        problems.append(f"start already holds the target {target}")
    if problems:
        return problems
    try:
        plan = solve(target, spec.start, book)
    except (Unsolvable, SolverError) as e:
        return [f"solver: {e}"]
    if plan.steps > STEP_CAP:
        problems.append(f"optimum {plan.steps} steps is over the step cap {STEP_CAP}")
    if band and not band[0] <= plan.steps <= band[1]:
        problems.append(f"optimum {plan.steps} steps is outside {band[0]}-{band[1]}")
    return problems


def in_world(specs: list[TaskSpec], world: World) -> tuple[list[TaskSpec], dict[str, str]]:
    """The tasks set in `world`: ids kept, items translated (ADR-0018 step 2).

    Returns (kept, dropped id -> why). A task is dropped if it is broken in the world or its
    optimum leaves `STEP_BAND` (from `MIN_START_STEPS` up if it has a starting inventory, as
    `scripts/pick_tasks.py` drew them). The base world returns `specs` as they are, unchecked.
    """
    if world.name == "base":
        return list(specs), {}
    t = world.translate
    kept, dropped = [], {}
    for s in specs:
        moved = TaskSpec(s.id, t(strip(s.target)), s.bucket,
                         {t(strip(k)): n for k, n in s.start.items()}, s.tags)
        band = (MIN_START_STEPS if moved.start else STEP_BAND[0], STEP_BAND[1])
        problems = validate(moved, world.book, band)
        if problems:
            dropped[s.id] = "; ".join(problems)
        else:
            kept.append(moved)
    return kept, dropped
