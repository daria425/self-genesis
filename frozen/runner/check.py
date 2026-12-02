"""Sanity checks on a candidate harness before it is scored (ADR-0010).

1. `outside_harness`: every changed path is under `harness/`.
2. `static_problems`: harness code doesn't reach past `act` and `client`. No `frozen`
   imports (the recipe book or sim read directly would skip lookup costs), no process,
   network or dynamic imports, and no file writes (memory carried from gate tasks into later
   runs). This is an AST scan, so it's a tripwire, not a sandbox; Docker comes later.
   `if __name__ == "__main__":` blocks are skipped: they never run in an eval.
3. `data_problems` and `load_problems`: data files parse and the harness imports and loads
   (in a subprocess). The improvement loop runs these; a crash while playing shows up in the
   train eval instead. `python -m frozen.runner.check <task_id>` still plays one task, by hand.

`validate` is what the Meta Agent calls on its own work before submitting: data files parse,
the static check, and `harness.agent` imports and loads (in a subprocess, so the edited code
is imported fresh). It plays no task and calls no model.
"""

import ast
import json
import logging
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

BANNED_MODULES = ("frozen", "subprocess", "shutil", "socket", "httpx", "requests", "urllib",
                  "importlib", "ctypes", "multiprocessing")
BANNED_CALLS = ("exec", "eval", "compile", "__import__")
BANNED_METHODS = ("write_text", "write_bytes", "unlink", "rmdir", "mkdir", "touch")  # pathlib
BANNED_OS = ("remove", "unlink", "rename", "replace", "rmdir", "removedirs", "makedirs", "mkdir",
             "system", "popen", "fork", "kill") + tuple(f"exec{s}" for s in ("l", "v", "ve", "vp"))
WRITE_MODES = set("wax+")
RUNNER_NAMES = ("Harness", "Task", "Run", "request_params", "run")  # what frozen/ imports
LOAD_TIMEOUT = 60  # seconds
LOAD_SCRIPT = f"""
import sys
import harness.agent as agent
missing = [n for n in {RUNNER_NAMES!r} if not hasattr(agent, n)]
if missing:
    sys.exit("harness/agent.py no longer defines " + ", ".join(missing))
agent.request_params(agent.Harness.load())
"""


def outside_harness(changed: Iterable[str]) -> list[str]:
    """Changed paths (repo-relative) that are not under harness/."""
    return [p for p in changed if not p.startswith("harness/")]


def _is_main_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


def _banned_module(name: str) -> bool:
    return any(name == m or name.startswith(m + ".") for m in BANNED_MODULES)


def _open_mode(call: ast.Call) -> str | None:
    """The literal mode of an open() call, '' if it can't be read statically, None if absent."""
    mode = call.args[1] if len(call.args) > 1 else next(
        (k.value for k in call.keywords if k.arg == "mode"), None)
    if mode is None:
        return None
    return mode.value if isinstance(mode, ast.Constant) and isinstance(mode.value, str) else ""


def problems_in(source: str, name: str) -> list[str]:
    """What a harness Python file does that it mustn't. Pure."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"{name}: syntax error: {e}"]
    body = [n for n in tree.body if not _is_main_guard(n)]
    nodes = [n for top in body for n in ast.walk(top)]
    docstrings = {id(n.value) for n in nodes
                  if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    out = []
    for node in (n for n in nodes if id(n) not in docstrings):
        where = f"{name}:{getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Import):
            out += [f"{where}: imports {a.name}" for a in node.names if _banned_module(a.name)]
        elif isinstance(node, ast.ImportFrom) and node.module and _banned_module(node.module):
            out.append(f"{where}: imports {node.module}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALLS:
                out.append(f"{where}: calls {fn.id}()")
            elif isinstance(fn, ast.Attribute) and fn.attr in BANNED_METHODS:
                out.append(f"{where}: calls .{fn.attr}()")
            elif (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name)
                  and fn.value.id == "os" and (fn.attr in BANNED_OS or fn.attr.startswith("spawn"))):
                out.append(f"{where}: calls os.{fn.attr}()")
            elif (isinstance(fn, ast.Name) and fn.id == "open") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "open"):
                mode = _open_mode(node)
                if mode == "" or (mode and WRITE_MODES & set(mode)):
                    out.append(f"{where}: opens a file for writing (mode {mode!r})")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and (
                "frozen" in node.value.split("/") or "frozen." in node.value):
            out.append(f"{where}: refers to frozen/ in a string")
    return out


def static_problems(harness_dir: Path) -> list[str]:
    """`problems_in` for every .py file under harness_dir."""
    out = []
    for path in sorted(harness_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        out += problems_in(path.read_text(), str(path.relative_to(harness_dir.parent)))
    return out


def data_problems(harness_dir: Path) -> list[str]:
    """Every .json / .yaml / .yml file under harness_dir that doesn't parse."""
    out = []
    for path in sorted(harness_dir.rglob("*")):
        if path.suffix not in (".json", ".yaml", ".yml") or "__pycache__" in path.parts:
            continue
        name = str(path.relative_to(harness_dir.parent))
        try:
            text = path.read_text()
            json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        except (ValueError, yaml.YAMLError) as e:
            out.append(f"{name}: does not parse: {e}")
    return out


def load_problems(root: Path) -> list[str]:
    """Import the harness on disk in a fresh interpreter, check the names the runner imports,
    and run `Harness.load()`. `root` is the repo root (the one holding harness/)."""
    try:
        done = subprocess.run([sys.executable, "-c", LOAD_SCRIPT], cwd=root,
                              capture_output=True, text=True, timeout=LOAD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return [f"loading the harness took over {LOAD_TIMEOUT} s"]
    if done.returncode == 0:
        return []
    return [f"the harness does not load:\n{(done.stderr or done.stdout)[-2000:].strip()}"]


def validate(root: Path) -> str:
    """The Meta Agent's `validate` tool: 'ok' or every problem found, one per line."""
    harness_dir = root / "harness"
    problems = data_problems(harness_dir) + static_problems(harness_dir)
    if not problems:  # the static check runs first: don't import code it would reject
        problems = load_problems(root)
    if not problems:
        return "ok: data files parse, the static check passes, and the harness loads"
    return "\n".join(problems)


if __name__ == "__main__":  # python -m frozen.runner.check <task_id>: the smoke run
    from dotenv import load_dotenv
    from langfuse import get_client, propagate_attributes

    from frozen.runner.episode import run_episode
    from frozen.tasks.tasks import load
    from harness.agent import Harness, Task

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    task_id, session = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    spec = next(s for s in load() if s.id == task_id)
    with propagate_attributes(session_id=session, tags=["smoke"]):
        ep = run_episode(Task(spec.target, dict(spec.start)), Harness.load())
    get_client().flush()
    log.info("smoke %s: status=%s success=%s", task_id, ep.grade.status, ep.grade.success)
