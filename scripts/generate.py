"""Play a session's harness on the training pool to make fine-tuning data (ADR-0023).

    uv run python scripts/generate.py 6ee176a                 # 4 samples, 40 workers
    uv run python scripts/generate.py 6ee176a --samples 2 --workers 20

Each sample plays every pool task once and writes runs/gen-<commit>-s<n>/pool.json; a sample
already there is skipped, so a stopped run resumes. The harness is the commit's `harness/`,
extracted beside the repo; `frozen/` is today's, so the bypass rule applies as in any eval.
Needs the Task Runner pod.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from frozen.runner.eval import RUNS, run_eval  # noqa: E402
from frozen.tasks.tasks import load_pool  # noqa: E402
from scripts.eval import extract_harness  # noqa: E402

log = logging.getLogger("generate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commit", help="the source harness's commit (a session submit)")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--workers", type=int, default=40,
                        help="episodes at once; each is a container, and the box has 4 GB")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("generate", "frozen.runner.eval"):
        logging.getLogger(name).setLevel(logging.INFO)

    commit = subprocess.run(["git", "rev-parse", "--short", args.commit], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    harness = extract_harness(ROOT, commit)
    pool = load_pool()
    for n in range(1, args.samples + 1):
        run_id = f"gen-{commit}-s{n}"
        if (RUNS / run_id / "pool.json").exists():
            log.info("%s already played, skipping", run_id)
            continue
        out = run_eval("pool", specs=pool, harness_dir=harness, workers=args.workers,
                       run_id=run_id, tags=["generate"])
        s = out["summary"]
        log.info("%s: success %s, statuses %s", run_id, s["success_rate"], s["statuses"])


if __name__ == "__main__":
    main()
