"""Run the task agent once on one target, with any OpenRouter model.

For quick experiments, e.g. comparing the configured model with a frontier one, without
editing harness/config.yaml. Each run is traced in Langfuse like a normal run.

    uv run python scripts/try_model.py golden_carrot
    uv run python scripts/try_model.py golden_carrot --model anthropic/claude-sonnet-5.5

Not part of the eval: it doesn't grade, and it lives outside harness/ so it can wire in
frozen/ (the sim) directly.
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langfuse import get_client  # noqa: E402
from langfuse.openai import OpenAI  # noqa: E402

from frozen.data.recipes import RecipeBook  # noqa: E402
from frozen.sim.sim import Sim  # noqa: E402
from harness.agent import Harness, Task, run  # noqa: E402

log = logging.getLogger("try_model")

REQUEST_TIMEOUT = 120  # seconds per model call; a timeout ends the run as a model failure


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
    sim = Sim(RecipeBook())
    llm = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=REQUEST_TIMEOUT,
    )

    log.info("model=%s target=%s", harness.config["model"], args.target)
    outcome = run(Task(args.target), sim.do, llm, harness)
    for n, turn in enumerate(outcome.turns, 1):
        try:
            data = json.loads(turn.reply)
            log.info("%3d. %-10s %-25s | %s", n, data["action"], data["arg"], data["thought"])
        except (TypeError, ValueError, KeyError):
            log.info("%3d. RAW %r", n, turn.reply)
        if turn.observation is not None:
            log.info("       -> %s", turn.observation.splitlines()[0])
    log.info(
        "\nstatus=%s steps=%d has_target=%s",
        outcome.status, sim.steps, sim.state.inv.get(args.target, 0) >= 1,
    )
    if outcome.error:
        log.info("error: %s", outcome.error)
    get_client().flush()


if __name__ == "__main__":
    main()
