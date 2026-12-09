from scripts.pick_pool import pool_rows


def row(item, steps=10):
    return {"item": item, "steps": str(steps)}


ROWS = [row("red_bed", 8), row("blue_bed", 9), row("green_bed", 12), row("lime_bed", 6),
        row("oak_fence", 7), row("birch_fence", 11), row("granite_slab", 20)]


def test_pool_drops_excluded_families_and_caps_each_family():
    pool = pool_rows(ROWS, exclude={"granite"}, per_family=2, seed=1)
    items = [r["item"] for r in pool]
    assert "granite_slab" not in items
    assert sum(i.endswith("_bed") for i in items) == 2
    assert sum(i.endswith("_fence") for i in items) == 2
    assert [int(r["steps"]) for r in pool] == sorted(int(r["steps"]) for r in pool)


def test_pool_is_seeded():
    assert pool_rows(ROWS, set(), 2, seed=1) == pool_rows(list(reversed(ROWS)), set(), 2, seed=1)
    picks = {tuple(r["item"] for r in pool_rows(ROWS, set(), 1, seed=s)) for s in range(20)}
    assert len(picks) > 1  # the seed actually chooses
