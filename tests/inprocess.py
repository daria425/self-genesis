"""A test-only Player that runs harness code in the test's own process (ADR-0022).

Evals always play in a container (`frozen.runner.container.ContainerPlayer`). The episode tests
use this one so they can hand the runner any `run` function and fake client without Docker. It
keeps the container's rules: `Bypassed` ends the run `bypassed`, an exception from the harness
is `HarnessCrashed` with its harness line, and one from the runner's own `act` or `chat`
propagates.
"""

from pathlib import Path
from typing import Any
import traceback

import harness.agent as agent
from frozen.container.entrypoint import blame
from frozen.runner.episode import Bypassed
from frozen.runner.play import HarnessCrashed, Run, Task

HARNESS_DIR = Path(agent.__file__).resolve().parent


class InProcess:
    def __init__(self, run: Any = None, harness: agent.Harness | None = None):
        self.run = run  # None: the real harness's `run`, looked up when playing
        self.harness = harness or agent.Harness.load()

    @property
    def prompt(self) -> str:
        """What the runner exempts as the submitted prompt.md (a container player's file)."""
        return self.harness.prompt

    @property
    def tools(self) -> list[Any]:
        """What the runner exempts as the submitted tools.json (a container player's file)."""
        return self.harness.tools

    def params(self) -> dict[str, Any]:
        return agent.request_params(self.harness)

    def __call__(self, task: Task, act: Any, chat: Any) -> Run:
        ours: list[BaseException] = []

        def wrap(fn: Any) -> Any:
            def call(*args: Any, **kwargs: Any) -> Any:
                try:
                    return fn(*args, **kwargs)
                except Bypassed:
                    raise
                except Exception as e:
                    ours.append(e)
                    raise
            return call

        run = self.run or agent.run
        try:
            out = run(agent.Task(task.target, dict(task.start)), wrap(act), wrap(chat), self.harness)
        except Bypassed as e:
            return Run("bypassed", (), str(e))
        except Exception as e:
            if ours:
                raise ours[0]
            frames = [(f.filename, f.lineno or 0) for f in traceback.extract_tb(e.__traceback__)]
            where = blame(frames, HARNESS_DIR) or "no harness line"
            raise HarnessCrashed(f"{type(e).__name__}: {e} ({where})") from e
        turns = tuple({k: getattr(t, k, None) for k in ("reply", "action", "observation", "reasoning")}
                      for t in getattr(out, "turns", ()) or ())
        return Run(str(out.status), turns, out.error)
