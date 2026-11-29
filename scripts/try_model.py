"""Run the Task Runner once on one target, with any OpenRouter model (dev only).

For quick experiments, e.g. comparing the configured model with a frontier one, without
editing harness/config.yaml. It goes through `frozen.runner.episode.run_episode`, so the
run is traced, graded and scored in Langfuse exactly like an eval run.

    uv run python scripts/try_model.py golden_carrot
    uv run python scripts/try_model.py golden_carrot --model anthropic/claude-sonnet-5.5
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
from langfuse import get_client  # noqa: E402

from frozen.runner.episode import run_episode  # noqa: E402
from harness.agent import Harness, Task  # noqa: E402

log = logging.getLogger("try_model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="item to make, e.g. golden_carrot")
    parser.add_argument("--model", help="OpenRouter model id (default: harness/config.yaml)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)

    harness = Harness.load()
    if args.model:
        harness = replace(harness, config={**harness.config, "model": args.model})

    log.info("model=%s target=%s", harness.config["model"], args.target)
    ep = run_episode(Task(args.target), harness)
    for n, turn in enumerate(ep.run.turns, 1):
        try:
            data = json.loads(turn.reply)
            log.info("%3d. %-10s %-25s | %s", n, data["action"], data["arg"], data["thought"])
        except (TypeError, ValueError, KeyError):
            log.info("%3d. RAW %r", n, turn.reply)
        if turn.observation is not None:
            log.info("       -> %s", turn.observation.splitlines()[0])
    log.info("\n%s", json.dumps(ep.report["grade"], indent=2))
    get_client().flush()


if __name__ == "__main__":
    main()
