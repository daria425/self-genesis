"""Run improvement iterations, one after another (ADR-0010).

    uv run python scripts/improve.py                        # one iteration, new session named by UTC time
    uv run python scripts/improve.py --session s1           # next iteration of session s1
    uv run python scripts/improve.py --session s2 -n 3      # three iterations in a row

Needs a clean working tree. Checks out `meta/<session>` and commits there only if the change
is accepted. History, diffs and the Meta Agent's first message: runs/meta/<session>/.
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langfuse import get_client  # noqa: E402

from frozen.runner.improve import improve_once, is_perfect  # noqa: E402

log = logging.getLogger("improve")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--base", default="main",
                        help="branch a new session starts from (ignored once meta/<session> exists)")
    parser.add_argument("-n", "--iterations", type=int, default=1,
                        help="iterations to run in a row; each sees the ones before it. Stops early "
                             "once the harness is perfect on train")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("improve", "frozen.runner.improve", "meta_agent.agent"):
        logging.getLogger(name).setLevel(logging.INFO)

    outcomes = []
    for i in range(1, args.iterations + 1):
        record = improve_once(args.session, base=args.base)  # raises on a runner error: stop
        get_client().flush()
        outcomes.append(f"it{record['iteration']}: {record['outcome']}")
        log.info("\n%s", json.dumps(record, indent=2))
        log.info("iteration %d/%d done: %s", i, args.iterations, record["outcome"])
        if is_perfect(record):
            log.info("train is perfect (success 1, action_efficiency 1, invalid 0): stopping")
            break
    log.info("session %s: %s", args.session, ", ".join(outcomes))


if __name__ == "__main__":
    main()
