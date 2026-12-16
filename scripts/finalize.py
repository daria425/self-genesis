"""Pick a finished session's final best from repeated evals, then score it on held_out.

    uv run python scripts/finalize.py s57
    uv run python scripts/finalize.py s57 --k 3 --reps 3

Needs the Task Runner pod (each rep is a train + held-back eval; ~4.7 pod-hours for k=3,
reps=3). Writes runs/meta/<session>/final.json; rerunning reuses the evals already played.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from frozen.runner.finalize import K, REPS, finalize_session  # noqa: E402

log = logging.getLogger("finalize")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session")
    parser.add_argument("--k", type=int, default=K, help="submits to shortlist")
    parser.add_argument("--reps", type=int, default=REPS, help="evals per shortlisted submit")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")  # the eval subprocesses inherit it; the worktree has no .env
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("finalize", "frozen.runner.finalize", "frozen.runner.improve"):
        logging.getLogger(name).setLevel(logging.INFO)

    final = finalize_session(args.session, ROOT, k=args.k, reps=args.reps)
    log.info("\n%s", json.dumps({"pick": final["pick"], "held_out_mean": final["held_out_mean"],
                                 "candidates": {c["submit"]: [c["train_mean"], c["gate_mean"]]
                                                for c in final["candidates"]}}, indent=2))


if __name__ == "__main__":
    main()
