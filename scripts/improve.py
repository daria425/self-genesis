"""Run one improvement session: one Meta Agent conversation, up to N submits (ADR-0010).

    uv run python scripts/improve.py                        # 1 submit, session named by UTC time
    uv run python scripts/improve.py --session s8 -n 3      # up to 3 submits
    uv run python scripts/improve.py --session s8 -n 3 --resume   # carry on after it stopped early

Needs a clean working tree and a new session name (or --resume). The session runs in its own
worktree beside the repo, so the main checkout stays free. Every submit is committed on
`meta/<session>`; `best/<session>` points at the best. History, diffs, the first message, the
saved conversation and the session summary: runs/meta/<session>/.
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

from frozen.runner.improve import improve_session  # noqa: E402

log = logging.getLogger("improve")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--base", default="main", help="branch the session starts from")
    parser.add_argument("-n", "--submits", type=int, default=1,
                        help="submits in the session (with --resume: in total, counting earlier ones)")
    parser.add_argument("--resume", action="store_true",
                        help="continue a session that ended early (error, crash, out of turns)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for name in ("improve", "frozen.runner.improve", "meta_agent.agent"):
        logging.getLogger(name).setLevel(logging.INFO)

    try:
        summary = improve_session(args.session, args.submits, base=args.base, resume=args.resume)
    finally:
        get_client().flush()
    log.info("\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
