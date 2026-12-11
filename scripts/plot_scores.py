"""Draw the README's held-back scatter: one dot per eval, success on x, efficiency on y.

Reads the eval JSONs under runs/ (laptop copy) and writes docs/heldback-scatter.svg.
Usage: uv run python scripts/plot_scores.py
"""
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "heldback-scatter.svg"

BARE_HASH = "57a3f6182286eff2"  # the starting harness
# label, colour, run ids (the gate eval of each); None = every bare eval
GROUPS = [
    ("Bare lfm", "#8a8a8a", None),
    ("s28 best", "#257de0", [f"spread-s28best-r{r}-gate" for r in (1, 2, 3)]),
    ("s29 best", "#f47230", [f"spread-s29best-r{r}-gate" for r in (1, 2, 3)]),
    ("s30 best", "#00b894", [f"spread-s30best-r{r}-gate" for r in (1, 2, 3)]),
    ("s31 best", "#f2a600", [f"spread-s31best-r{r}-gate" for r in (1, 2, 3)]),
]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def bare_runs() -> list[str]:
    """Every held-back eval of the bare harness on our own GPU."""
    ids = []
    for f in sorted(RUNS.glob("*/gate.json")):
        d = json.loads(f.read_text())
        if d.get("provider") == "self" and d.get("harness_hash") == BARE_HASH:
            ids.append(f.parent.name)
    return ids


def point(run_id: str) -> tuple[float, float]:
    s = json.loads((RUNS / run_id / "gate.json").read_text())["summary"]
    return s["success_rate"], s["mean_action_efficiency"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, colour, ids in GROUPS:
        pts = [point(i) for i in (ids if ids is not None else bare_runs())]
        log.info("%s: %d evals %s", name, len(pts), pts)
        ax.scatter(*zip(*pts), s=48, color=colour, edgecolor="white", linewidth=1.5, label=name, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1),
           xlabel="Held-back success (share of tasks solved)",
           ylabel="Held-back efficiency (optimal ÷ actions, solved tasks)")
    ax.grid(color=GRID, linewidth=0.8, zorder=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(GROUPS), frameon=False,
              handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(OUT, facecolor="white")
    log.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
