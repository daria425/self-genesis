"""What the runner and a player of harness code share (ADR-0022).

The runner never imports `harness/`: importing it would run the Meta Agent's code in the
runner's process, next to the sim and the keys. So the task it hands over and the run it gets
back are its own types, and harness code is reached only through a `Player`:
`frozen.runner.container.ContainerPlayer` in every eval, an in-process one in tests.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Task:
    """Make 1 `target`, starting from `start`."""

    target: str
    start: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Run:
    """How the harness says its run ended. Only `status` and `error` reach the grade, through
    the runner's verdict; `turns` are the harness's own record, for dev scripts."""

    status: str
    turns: tuple[dict[str, Any], ...] = ()
    error: str | None = None


class HarnessCrashed(Exception):
    """Harness code failed: it raised, its process died or ran out of time, or it broke the
    protocol. The message says what happened and, when known, the harness line. Graded
    `crashed`."""


class HarnessLoadError(Exception):
    """The harness doesn't import or load. The message is what loading it printed."""


Act = Callable[..., Any]
Chat = Callable[..., Any]


class Player(Protocol):
    """Runs harness code for the runner."""

    def params(self) -> dict[str, Any]:
        """The harness's request parameters (`request_params(Harness.load())`), for the
        preflight. Raises HarnessLoadError."""
        ...

    def __call__(self, task: Task, act: Act, chat: Chat) -> Run:
        """Play `task` with the harness, which reaches the world only through `act` and `chat`.
        Raises HarnessCrashed; an exception from `act` or `chat` (our code) propagates."""
        ...
