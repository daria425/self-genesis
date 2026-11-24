"""The mini Minecraft engine (see journal/0002 and journal/0006).

Every action call costs 1 step, succeeds or fails deterministically, and is appended
to `Sim.log` as an ActionResult. The grader reads the final inventory and that log.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from frozen.data.recipes import RecipeBook, strip
from frozen.sim.rules import PICKAXE_TIER, STEP_CAP, TOOL_RULES


@dataclass(frozen=True)
class ActionResult:
    step: int  # 1-based step number; 0 if refused by the step cap
    action: str  # "gather", "inventory", ...
    args: tuple
    ok: bool
    message: str  # human/LLM-readable, e.g. "gather iron_ore failed: needs stone_pickaxe or better"
    data: Any = None  # action-specific payload, e.g. an inventory snapshot


class Sim:
    def __init__(self, book: RecipeBook, start: Mapping[str, int] | None = None, step_cap: int = STEP_CAP):
        self.book = book
        self.step_cap = step_cap
        self.steps = 0
        self.log: list[ActionResult] = []
        self._inv: Counter[str] = Counter({strip(k): v for k, v in (start or {}).items() if v > 0})

    # --- bookkeeping ----------------------------------------------------------

    @property
    def capped(self) -> bool:
        return self.steps >= self.step_cap

    def _run(self, action: str, args: tuple, body) -> ActionResult:
        """Charge a step, run `body()` -> (ok, message, data), and log the result."""
        if self.capped:
            result = ActionResult(0, action, args, False, f"{action} refused: step cap of {self.step_cap} reached")
        else:
            self.steps += 1
            ok, message, data = body()
            result = ActionResult(self.steps, action, args, ok, message, data)
        self.log.append(result)
        return result

    def _best_pickaxe_tier(self) -> int:
        return max((tier for tool, tier in PICKAXE_TIER.items() if self._inv[tool] > 0), default=0)

    # --- actions --------------------------------------------------------------

    def inventory(self) -> ActionResult:
        def body():
            snapshot = dict(sorted(self._inv.items()))
            return True, f"inventory: {snapshot or 'empty'}", snapshot

        return self._run("inventory", (), body)

    def gather(self, resource: str) -> ActionResult:
        item = strip(resource)

        def body():
            fail = f"gather {item} failed: "
            if item not in self.book.raw_items:
                if self.book.recipes_for(item):
                    return False, fail + "it is not a raw resource; craft or smelt it instead", None
                return False, fail + "unknown resource", None
            needed = TOOL_RULES.get(item)
            if needed and self._best_pickaxe_tier() < PICKAXE_TIER[needed]:
                return False, fail + f"needs {needed} or better", None
            self._inv[item] += 1
            return True, f"gathered 1 {item}", None

        return self._run("gather", (item,), body)
