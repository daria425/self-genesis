"""Inside the harness container (ADR-0022): loads `harness/` and plays one task over stdio.

Baked into the image, so it is not in `harness/` and the Meta Agent can't edit it. The
container holds this file, Python, the packages in `requirements.txt` and `harness/`
(read-only at /work/harness). No `frozen/`, no `runs/`, no keys, no network.

    python /opt/runner/entrypoint.py load   # import the harness; print its request params
    python /opt/runner/entrypoint.py play   # play one task, talking to the runner
    python /opt/runner/entrypoint.py pytest # the Meta Agent's own tests in harness/

`play` speaks JSON lines with the runner, one message per line. The runner sends the task
first: `{"target": ..., "start": {...}}`. Then the harness's `act` and `client` are stubs that
send a request and wait for the reply:

    -> {"op": "act", "action": [...]}                 <- {"ok": {ActionResult fields}}
    -> {"op": "chat", "messages": [...], "params": {...}}   <- {"ok": {Completion fields}}
                                                      <- {"bypassed": "<error>"}  (either op)

and the run ends with one of

    -> {"op": "end", "status": ..., "error": ..., "turns": [...]}
    -> {"op": "crash", "error": "NameError: ...", "where": "harness/agent.py:4" | null}
    -> {"op": "bypassed", "error": ...}

The protocol uses a private copy of the process's stdin and stdout; fd 0 and 1 are pointed
at /dev/null and stderr, so a harness that prints or reads doesn't break it. Anything the
harness could write to the protocol it could also ask for through `act` and `client`: the
runner checks every request the same way.

Only the standard library here, so this runs whatever the image holds.
"""

import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WORK = Path("/work")
HARNESS = WORK / "harness"
RUNNER_NAMES = ("Harness", "Task", "Run", "request_params", "run")  # what the runner needs
ME = Path(__file__).resolve()


class Bypassed(BaseException):
    """Raised into the harness when the runner refuses a sim action the model didn't choose
    (ADR-0020, ADR-0021). A BaseException, so `except Exception` doesn't swallow it. Caught
    anyway, the run is still `bypassed`: the runner decides that, not this process."""


@dataclass(frozen=True)
class ActionResult:
    """What `act` returns: the sim's ActionResult, rebuilt from the runner's reply."""

    step: int
    action: str
    args: tuple
    ok: bool
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    """What `client` returns: the client's Completion, rebuilt from the runner's reply."""

    content: str | None = None
    finish_reason: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    reasoning: str | None = None
    error: str | None = None
    error_kind: str | None = None
    provider: str | None = None
    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


def blame(frames: list[tuple[str, int]], harness_dir: Path = HARNESS) -> str | None:
    """Where in the harness an exception came from (`harness/agent.py:123`): the innermost
    frame under `harness_dir`. Frames of this file and of libraries are skipped, so a harness
    that hands `client` something JSON can't hold is blamed for its own call. None when no
    harness frame is involved. Pure."""
    for filename, line in reversed(frames):
        path = Path(filename)
        if path.is_relative_to(harness_dir):
            return f"{path.relative_to(harness_dir.parent)}:{line}"
    return None


def jsonable(value: Any) -> Any:
    """A JSON copy of what the harness returned; anything JSON can't hold is kept as its
    `str`. Used only for the run's own report (status, turns), never for requests. Pure."""
    return json.loads(json.dumps(value, default=str))


def turn_dict(turn: Any) -> dict[str, Any]:
    """One of the harness's turns, as far as it has the bare harness's fields."""
    return jsonable({k: getattr(turn, k, None)
                     for k in ("reply", "action", "observation", "reasoning")})


class Channel:
    """The JSON-lines link to the runner, on private copies of stdin and stdout."""

    def __init__(self) -> None:
        self.inp = os.fdopen(os.dup(0), "r", encoding="utf-8")
        self.out = os.fdopen(os.dup(1), "w", encoding="utf-8")
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.dup2(2, 1)  # print() goes to stderr, which the runner keeps the end of

    def send(self, message: dict[str, Any]) -> None:
        self.out.write(json.dumps(message) + "\n")
        self.out.flush()

    def receive(self) -> dict[str, Any]:
        line = self.inp.readline()
        if not line:
            sys.exit(3)  # the runner is gone
        return json.loads(line)

    def ask(self, message: dict[str, Any]) -> dict[str, Any]:
        """Send a request (TypeError if JSON can't hold it) and return the reply's payload."""
        self.send(message)
        reply = self.receive()
        if "bypassed" in reply:
            raise Bypassed(reply["bypassed"])
        return reply["ok"]


def stubs(channel: Channel) -> tuple[Any, Any]:
    """The `act` and `client` the harness gets: plain functions, each call one request."""

    def act(*action: Any) -> ActionResult:
        r = channel.ask({"op": "act", "action": list(action)})
        return ActionResult(r["step"], r["action"], tuple(r["args"]), r["ok"], r["message"],
                            r.get("data") or {})

    def client(messages: list[dict], **params: Any) -> Completion:
        r = channel.ask({"op": "chat", "messages": messages, "params": params})
        return Completion(**{**r, "tool_calls": tuple(r.get("tool_calls") or ())})

    return act, client


def load() -> int:
    """Import the harness, check the names the runner needs, and print its request params."""
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # what the harness prints on import goes to stderr, not into the answer
    import harness.agent as agent

    missing = [n for n in RUNNER_NAMES if not hasattr(agent, n)]
    if missing:
        sys.exit("harness/agent.py no longer defines " + ", ".join(missing))
    params = agent.request_params(agent.Harness.load())
    out.write(json.dumps({"params": params}) + "\n")
    out.flush()
    return 0


def run_pytest() -> int:
    """pytest on harness/ only: the repo's config isn't here, no cache, nothing written."""
    import pytest

    return pytest.main(["harness", "-q", "-c", os.devnull, "--rootdir", str(WORK),
                        "-p", "no:cacheprovider"])


def play() -> int:
    channel = Channel()
    task = channel.receive()
    try:
        import harness.agent as agent

        act, client = stubs(channel)
        run = agent.run(agent.Task(task["target"], dict(task["start"])), act, client,
                        agent.Harness.load())
    except Bypassed as e:
        channel.send({"op": "bypassed", "error": str(e)})
        return 0
    except Exception as e:
        frames = [(f.filename, f.lineno or 0) for f in traceback.extract_tb(e.__traceback__)]
        traceback.print_exc()  # to stderr, for the runner's log
        channel.send({"op": "crash", "error": f"{type(e).__name__}: {e}", "where": blame(frames)})
        return 0
    channel.send({"op": "end", "status": jsonable(getattr(run, "status", None)),
                  "error": jsonable(getattr(run, "error", None)),
                  "turns": [turn_dict(t) for t in getattr(run, "turns", ()) or ()]})
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(WORK))
    os.chdir(WORK)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "load":
        sys.exit(load())
    if mode == "play":
        sys.exit(play())
    if mode == "pytest":
        sys.exit(run_pytest())
    sys.exit(f"usage: entrypoint.py load|play|pytest, not {mode!r}")
