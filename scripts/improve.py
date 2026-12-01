"""Run one improvement iteration (ADR-0010).

    uv run python scripts/improve.py                  # new session, named by UTC time
    uv run python scripts/improve.py --session s1     # next iteration of session s1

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

from frozen.runner.improve import improve_once  # noqa: E402

log = logging.getLogger("improve")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--base", default="main",
                        help="branch a new session starts from (ignored once meta/<session> exists)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("improve", "frozen.runner.improve", "meta_agent.agent"):
        logging.getLogger(name).setLevel(logging.INFO)

    record = improve_once(args.session, base=args.base)
    get_client().flush()
    log.info("\n%s", json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
