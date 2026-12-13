"""Run the Task Runner once on one target, with any OpenRouter model (dev only).

For quick experiments, e.g. comparing the pinned Task Runner model with a frontier one, without
touching `TASK_RUNNER_MODEL`. It goes through `frozen.runner.episode.run_episode`, so the
run is traced, graded and scored in Langfuse exactly like an eval run.

    uv run python scripts/try_model.py golden_carrot
    uv run python scripts/try_model.py golden_carrot --model anthropic/claude-sonnet-5.5
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langfuse import get_client  # noqa: E402

from frozen.runner.episode import TASK_RUNNER_MODEL, TASK_RUNNER_PROVIDER, run_episode  # noqa: E402
from frozen.runner.play import Task  # noqa: E402

log = logging.getLogger("try_model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="item to make, e.g. golden_carrot")
    parser.add_argument("--model", default=TASK_RUNNER_MODEL,
                        help="OpenRouter model id (dev override of the pinned Task Runner model)")
    parser.add_argument("--provider", default=TASK_RUNNER_PROVIDER,
                        help="OpenRouter provider slug, e.g. together (dev override of the pin)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    log.info("model=%s provider=%s target=%s", args.model, args.provider, args.target)
    ep = run_episode(Task(args.target), model=args.model, provider=args.provider)
    for n, turn in enumerate(ep.run.turns, 1):  # the harness's own record, as dicts
        thought = " ".join((turn.get("reasoning") or "").split())[-120:]
        log.info("%3d. %-40s | ...%s", n, turn.get("action") or turn.get("reply"), thought)
        if turn.get("observation") is not None:
            log.info("       -> %s", str(turn["observation"]).splitlines()[0])
    log.info("\n%s", json.dumps(ep.report["grade"], indent=2))
    get_client().flush()


if __name__ == "__main__":
    main()
