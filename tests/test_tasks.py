import json

import pytest

import frozen.tasks.tasks as tasks_mod
from frozen.data.recipes import RecipeBook
from frozen.tasks.tasks import BUCKETS, TaskSpec, load, validate
from scripts.pick_tasks import REQUIRED, family


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def spec(target="torch", start=None, bucket="train"):
    return TaskSpec(id=target, target=target, bucket=bucket, start=start or {})


# --- validate --------------------------------------------------------------------------

def test_valid_task_has_no_problems(book):
    assert validate(spec("torch"), book) == []
    assert validate(spec("iron_pickaxe", {"stone_pickaxe": 1}), book) == []


@pytest.mark.parametrize("task, expected", [
    (spec("not_an_item"), "unknown target"),
    (spec("torch", {"not_an_item": 1}), "unknown start item"),
    (spec("torch", {"coal": 0}), "count 0 < 1"),
    (spec("torch", {"torch": 1}), "already holds the target"),
    (spec("torch", {"minecraft:torch": 1}), "already holds the target"),  # prefixed id
    (spec("bamboo_door"), "solver:"),  # the ILP/sim gap: plan doesn't replay (ADR-0003)
])
def test_validate_rejects(book, task, expected):
    problems = validate(task, book)
    assert any(expected in p for p in problems), problems


def test_validate_rejects_optimum_over_step_cap(book, monkeypatch):
    monkeypatch.setattr(tasks_mod, "STEP_CAP", 3)
    assert any("over the step cap" in p for p in validate(spec("torch"), book))


# --- load ------------------------------------------------------------------------------

def test_load_filters_by_bucket_and_rejects_unknown_bucket(tmp_path):
    path = tmp_path / "tasks.json"
    rows = [{"id": "a", "target": "torch", "bucket": "train"},
            {"id": "b", "target": "chest", "bucket": "gate", "start": {"stick": 2}}]
    path.write_text(json.dumps({"tasks": rows}))
    assert [t.id for t in load(path=path)] == ["a", "b"]
    assert [t.id for t in load("gate", path=path)] == ["b"]
    assert dict(load("gate", path=path)[0].start) == {"stick": 2}

    path.write_text(json.dumps({"tasks": [{**rows[0], "bucket": "test"}]}))
    with pytest.raises(ValueError):
        load(path=path)


def test_spec_start_is_read_only():
    with pytest.raises(TypeError):
        spec("torch", {"coal": 1}).start["coal"] = 2


# --- the real task set -----------------------------------------------------------------
# These catch a later world or solver change breaking the committed set. Fix a failure by
# a hand swap in scripts/pick_tasks.py SWAPS, never by re-drawing.

@pytest.fixture(scope="module")
def real():
    return load()


@pytest.mark.slow
def test_real_tasks_all_validate(real, book):
    broken = {t.id: p for t in real if (p := validate(t, book))}
    assert not broken


def test_real_tasks_unique_and_one_family_per_bucket(real):
    assert len({t.id for t in real}) == len(real)
    bucket_of: dict[str, str] = {}
    for t in real:
        f = family(t.target)
        assert bucket_of.setdefault(f, t.bucket) == t.bucket, f"{f} in two buckets"


def test_each_bucket_covers_each_quirk(real):
    for b in BUCKETS:
        tags = {tag for t in real if t.bucket == b for tag in t.tags}
        assert REQUIRED <= tags, (b, REQUIRED - tags)
