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

from frozen.runner.episode import TASK_RUNNER_MODEL, run_episode  # noqa: E402
from harness.agent import Harness, Task  # noqa: E402

log = logging.getLogger("try_model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="item to make, e.g. golden_carrot")
    parser.add_argument("--model", default=TASK_RUNNER_MODEL,
                        help="OpenRouter model id (dev override of the pinned Task Runner model)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    harness = Harness.load()

    log.info("model=%s target=%s", args.model, args.target)
    ep = run_episode(Task(args.target), harness, model=args.model)
    for n, turn in enumerate(ep.run.turns, 1):
        thought = " ".join((turn.reasoning or "").split())[-120:]
        log.info("%3d. %-40s | ...%s", n, turn.action or turn.reply, thought)
        if turn.observation is not None:
            log.info("       -> %s", turn.observation.splitlines()[0])
    log.info("\n%s", json.dumps(ep.report["grade"], indent=2))
    get_client().flush()


if __name__ == "__main__":
    main()
