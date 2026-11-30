import pytest

from scripts.pick_tasks import PER_BAND, band, candidates, cover, draw, family, missing, quirks


@pytest.mark.parametrize("item, key", [
    ("red_bed", "bed"),
    ("light_blue_bed", "bed"),          # two-token colour, not "light_" + blue
    ("light_gray_carpet", "carpet"),
    ("dark_oak_door", "door"),          # dark_oak, not dark_ + oak
    ("pale_oak_door", "door"),
    ("stripped_oak_wood", "wood"),      # variant mid-id
    ("cut_red_sandstone_slab", "sandstone"),
    ("waxed_exposed_cut_copper", "copper"),   # stacked prefixes
    ("granite_slab", "granite"),        # shapes of one material are one family
    ("polished_granite", "granite"),
    ("red_nether_brick_stairs", "nether"),
    ("bricks", "brick"),                # plural folds into brick_slab's family
    ("brick_slab", "brick"),
    ("redstone_torch", "redstone"),     # "red" only as a whole token
    ("creeper_banner_pattern", "banner_pattern"),   # motif, not material
    ("orange", "orange"),               # nothing left after stripping: keep the id
])
def test_family(item, key):
    assert family(item) == key


def test_band_edges():
    assert band(4) is None
    assert band(5) == (5, 9)
    assert band(9) == (5, 9)
    assert band(10) == (10, 19)
    assert band(60) == (40, 60)
    assert band(61) is None


def _row(item, status="ok", steps=10, crafts=1):
    return {"item": item, "status": status, "steps": str(steps), "crafts": str(crafts)}


def test_candidates_filter():
    rows = [
        _row("keep"),
        _row("err", status="solver_error"),
        _row("short", steps=4),
        _row("long", steps=61),
        _row("gather_only", crafts=0),
    ]
    assert [r["item"] for r in candidates(rows)] == ["keep"]


def _full(item, steps, pickaxe="none", smelts=0, table=True, tag=True, leftover=1):
    return {"item": item, "status": "ok", "steps": str(steps), "crafts": "1",
            "pickaxe": pickaxe, "smelts": str(smelts), "table": str(table), "tag": str(tag),
            "leftover": str(leftover)}


def test_quirks_from_row():
    assert quirks(_full("x", 10, pickaxe="stone", smelts=2, table=False, tag=False,
                        leftover=0)) == {"pickaxe:stone", "smelt"}


def _pool():
    """Enough families per band; each family has 3 colour variants."""
    rows = []
    for (lo, _), n in PER_BAND.items():
        for i in range(n + 5):
            for colour in ("red", "blue", "green"):
                rows.append(_full(f"{colour}_thing{lo}x{i}", lo))
    return rows


def test_draw_is_seeded_and_one_per_family():
    rows = _pool()
    a, b = draw(rows, 7), draw(rows, 7)
    assert a == b
    assert a != draw(rows, 8)
    fams = [r["item"].split("_", 1)[1] for r in a]
    assert len(fams) == len(set(fams)) == sum(PER_BAND.values())


def test_draw_family_used_once_across_bands():
    # "shared" family exists in every band; it may be drawn at most once overall.
    rows = _pool() + [_full(f"{c}_shared", lo) for (lo, _), c
                      in zip(PER_BAND, ("red", "blue", "green", "black"))]
    for seed in range(20):
        assert sum(r["item"].endswith("_shared") for r in draw(rows, seed)) <= 1


def test_draw_raises_when_band_too_small():
    rows = [r for r in _pool() if r["steps"] != "40"][:5]
    with pytest.raises(ValueError):
        draw(rows, 0)


def test_cover_swaps_in_missing_quirk_same_band():
    rows = _pool()
    drawn = draw(rows, 0)
    assert "pickaxe:iron" in missing(drawn)
    iron = _full("iron_thing", 20, pickaxe="iron", smelts=1)
    smelt = [_full(f"smelter{lo}", lo, smelts=1) for (lo, _) in PER_BAND]
    pick = [_full(f"{t}_pick", 20, pickaxe=t) for t in ("wooden", "stone")]
    out, notes = cover(drawn, rows + [iron] + smelt + pick, 0)
    assert not missing(out)
    assert len(out) == len(drawn)
    assert all(n.split(": ")[1] != "no swap found" for n in notes)
    # band counts unchanged
    assert sorted(band(int(r["steps"])) for r in out) == sorted(band(int(r["steps"])) for r in drawn)


def test_cover_reports_impossible_quirk():
    rows = _pool()
    out, notes = cover(draw(rows, 0), rows, 0)
    assert "pickaxe:iron: no swap found" in notes
    assert "pickaxe:iron" in missing(out)
