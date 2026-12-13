"""Run the current harness over one bucket of tasks (dev entry point for the eval runner).

    uv run python scripts/eval.py train
    uv run python scripts/eval.py gate --workers 2 --model anthropic/claude-sonnet-5.5

Writes runs/<run_id>/<bucket>.json; traces share the run id as their Langfuse session
unless `--session` is given. The improvement loop calls this in a subprocess, in the session's
worktree, so the harness played is the one the Meta Agent edited there. Harness code runs in a
container per task (ADR-0022), never in this process.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER  # noqa: E402
from frozen.runner.eval import RUNS, run_eval  # noqa: E402
from frozen.tasks.tasks import BUCKETS  # noqa: E402

log = logging.getLogger("eval")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bucket", choices=BUCKETS)
    parser.add_argument("--workers", type=int, help="default: one per task")
    parser.add_argument("--model", default=TASK_RUNNER_MODEL,
                        help="OpenRouter model id (dev override of the pinned Task Runner model)")
    parser.add_argument("--provider", default=TASK_RUNNER_PROVIDER,
                        help="OpenRouter provider slug, e.g. together (dev override of the pin)")
    parser.add_argument("--run-id", help="default: a UTC timestamp")
    parser.add_argument("--session", help="Langfuse session id (default: the run id)")
    parser.add_argument("--tag", action="append", default=[], help="extra Langfuse tag; repeatable")
    parser.add_argument("--runs", type=Path, default=RUNS,
                        help="where the report goes (an improve session in a worktree passes the main repo's)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("eval", "frozen.runner.eval", "frozen.runner.episode"):
        logging.getLogger(name).setLevel(logging.INFO)

    out = run_eval(args.bucket, workers=args.workers, model=args.model,
                   provider=args.provider,
                   run_id=args.run_id, session_id=args.session, tags=args.tag, out_dir=args.runs)
    log.info("\n%s", json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
