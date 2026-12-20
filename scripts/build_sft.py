"""Turn generated runs into fine-tuning data (ADR-0023).

    uv run python scripts/build_sft.py 6ee176a

Reads runs/gen-<commit>-s*/pool.json, swaps in the bare prompt and tools (from `main`'s
harness/, or --base), and writes runs/sft/<commit>/{train,validation}.jsonl plus stats.json.
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from frozen.runner.eval import RUNS  # noqa: E402
from frozen.train.sft import build, jsonl  # noqa: E402

log = logging.getLogger("build_sft")


def show(rev: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commit")
    parser.add_argument("--base", default="main", help="where the bare harness is read from")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    commit = subprocess.run(["git", "rev-parse", "--short", args.commit], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    files = sorted(RUNS.glob(f"gen-{commit}-s*/pool.json"))
    if not files:
        raise SystemExit(f"no runs/gen-{commit}-s*/pool.json")
    bare_prompt = show(args.base, "harness/prompt.md")
    bare_tools = json.loads(show(args.base, "harness/tools.json"))

    def reports():
        for f in files:
            run = json.loads(f.read_text())
            for r in run["results"]:
                if "report" in r:
                    yield run["run_id"], r["id"], r["report"]

    out = build(reports(), bare_prompt, bare_tools)
    dest = RUNS / "sft" / commit
    dest.mkdir(parents=True, exist_ok=True)
    for side in ("train", "validation"):
        (dest / f"{side}.jsonl").write_text(jsonl(out[side]))
    stats = {"runs": [f.parent.name for f in files], "runs_used": out["runs_used"],
             "train": len(out["train"]),
             "validation": len(out["validation"]),
             "tasks": len({e["task"] for e in out["train"] + out["validation"]}),
             "dropped": out["dropped"]}
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))
    log.info("%s\n%s", dest, json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
