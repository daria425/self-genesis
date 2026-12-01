"""Run the current harness over one bucket of tasks (dev entry point for the eval runner).

    uv run python scripts/eval.py train
    uv run python scripts/eval.py gate --workers 2 --model anthropic/claude-sonnet-5.5

Writes runs/<run_id>/<bucket>.json; traces share the run id as their Langfuse session.
"""

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from frozen.runner.eval import WORKERS, run_eval  # noqa: E402
from frozen.tasks.tasks import BUCKETS  # noqa: E402
from harness.agent import Harness  # noqa: E402

log = logging.getLogger("eval")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bucket", choices=BUCKETS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--model", help="OpenRouter model id (default: harness/config.yaml)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("eval", "frozen.runner.eval", "frozen.runner.episode"):
        logging.getLogger(name).setLevel(logging.INFO)

    harness = Harness.load()
    if args.model:
        harness = replace(harness, config={**harness.config, "model": args.model})
    out = run_eval(args.bucket, harness, workers=args.workers)
    log.info("\n%s", json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
