"""Harness code runs in a container (ADR-0022), and this is the runner's side of it.

Each episode, `validate`'s load check and `run_tests` start a fresh `docker run` of the harness
image (`frozen/container/`) with only `harness/` mounted, read-only, and no network. The
container can't see `frozen/`, `runs/` or `.env`: held-back tasks, past results and keys are
out of reach by construction, not by scan (the static check stays as an early warning).

An episode talks JSON lines over the container's stdin and stdout (the protocol is described
in `frozen/container/entrypoint.py`). Each `act` and `chat` request is answered here, by the
runner's own `act` and `chat`, so every check on what the harness does (ADR-0020, ADR-0021) and
the request recording stay where they were. Everything the container sends is treated as the
harness's: a malformed message, a crash with no harness line, an early exit, the memory or time
limit, all end the run `crashed`. Docker itself failing (no daemon, the image won't build) is
`DockerError`, an infra problem that fails the eval's preflight.

The image is tagged with a hash of `frozen/container/`, and built here when that tag is
missing, so a changed entrypoint or package list can't run on a stale image.
"""

import hashlib
import json
import logging
import subprocess
import threading
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import IO, Any

from frozen.runner.play import Act, Chat, HarnessCrashed, HarnessLoadError, Run, Task

log = logging.getLogger(__name__)

IMAGE_DIR = Path(__file__).resolve().parents[1] / "container"
IMAGE_FILES = ("Dockerfile", "requirements.txt", "entrypoint.py")
IMAGE_NAME = "self-genesis-harness"

# Limits per container. ~30 episodes run at once in an eval (one per train task).
MEMORY = "512m"
CPUS = "1"
PIDS = 128
TMP = "64m"  # /tmp, the only writable place
MAX_CONTAINERS = 32  # at once per runner process: ~34 MB each with the harness loaded (2026-12-13)
EPISODE_TIMEOUT = 60 * 60  # seconds, model calls included
LOAD_TIMEOUT = 60
TEST_TIMEOUT = 120
MAX_LINE = 32 * 1024 * 1024  # bytes in one protocol message
STDERR_KEPT = 2000  # characters of the container's stderr kept for the error

DOCKER_FAILED = 125  # `docker run`'s own exit code when it can't start the container
KILLED = 137  # SIGKILL: the memory limit, or our timeout

PROTOCOL = "harness container broke the protocol"
ACTION_FIELDS = ("step", "action", "args", "ok", "message", "data")
COMPLETION_FIELDS = ("content", "finish_reason", "tool_calls", "reasoning", "error", "error_kind",
                     "provider", "model", "usage")


class DockerError(Exception):
    """Docker itself failed: no daemon, or the image can't be built or started. Infra."""


_slots = threading.BoundedSemaphore(MAX_CONTAINERS)
_built: set[str] = set()
_build_lock = threading.Lock()


def image_tag(image_dir: Path = IMAGE_DIR) -> str:
    """`self-genesis-harness:<hash>`, the hash over the files the image is built from."""
    h = hashlib.sha256()
    for name in IMAGE_FILES:
        h.update(name.encode() + b"\0" + (image_dir / name).read_bytes() + b"\0")
    return f"{IMAGE_NAME}:{h.hexdigest()[:12]}"


def _docker(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise DockerError("docker is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise DockerError(f"docker {args[0]} took over {timeout} s") from e


def ensure_image(image_dir: Path = IMAGE_DIR) -> str:
    """The image's tag, after building it if it isn't there. Raises DockerError."""
    tag = image_tag(image_dir)
    with _build_lock:
        if tag in _built:
            return tag
        up = _docker("version", "--format", "{{.Server.Version}}")
        if up.returncode != 0:
            raise DockerError(f"the Docker daemon is not reachable: {up.stderr.strip()}")
        if _docker("image", "inspect", tag).returncode != 0:
            log.info("building the harness image %s", tag)
            built = _docker("build", "-t", tag, str(image_dir), timeout=900)
            if built.returncode != 0:
                raise DockerError(f"building {tag} failed:\n{built.stderr[-STDERR_KEPT:]}")
        _built.add(tag)
        return tag


def run_args(harness_dir: Path, tag: str, name: str, *command: str) -> list[str]:
    """The `docker run` command for harness code: only `harness_dir`, read-only, at
    /work/harness; no network, read-only root, no capabilities, a small /tmp, limits. Pure."""
    return ["docker", "run", "--rm", "-i", "--name", name,
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", MEMORY, "--memory-swap", MEMORY, "--cpus", CPUS,
            "--pids-limit", str(PIDS), "--tmpfs", f"/tmp:rw,nosuid,size={TMP}",
            "-v", f"{harness_dir.resolve()}:/work/harness:ro",
            tag, *command]


def _name() -> str:
    return f"harness-{uuid.uuid4().hex[:12]}"


def _kill(name: str) -> None:
    """Stop a container. Killing the `docker run` client alone leaves the container running."""
    subprocess.run(["docker", "kill", name], capture_output=True)


def _tail(text: str) -> str:
    text = text.strip()
    return text if len(text) <= STDERR_KEPT else "…" + text[-STDERR_KEPT:]


def _oneshot(harness_dir: Path, timeout: float, *command: str) -> subprocess.CompletedProcess | None:
    """Run `command` in a fresh container; None if it ran over `timeout`. Raises DockerError."""
    name = _name()
    args = run_args(harness_dir, ensure_image(), name, *command)
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        _kill(name)
        return None
    if done.returncode == DOCKER_FAILED:
        raise DockerError(f"docker run failed: {_tail(done.stderr)}")
    return done


def load(harness_dir: Path) -> dict[str, Any]:
    """Import the harness in its container, check the names the runner needs, and return its
    request params. Raises HarnessLoadError, or DockerError."""
    done = _oneshot(harness_dir, LOAD_TIMEOUT, "load")
    if done is None:
        raise HarnessLoadError(f"loading the harness took over {LOAD_TIMEOUT} s")
    if done.returncode != 0:
        raise HarnessLoadError(_tail(done.stderr or done.stdout))
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])["params"]
    except (IndexError, ValueError, KeyError, TypeError) as e:
        raise HarnessLoadError(f"loading the harness printed no request params: {e!r}") from e


def pytest(harness_dir: Path) -> tuple[int, str] | None:
    """pytest on `harness/` in its container: (exit code, output), or None if it ran over
    TEST_TIMEOUT. The repo's pytest config isn't there, so only `harness/` is collected."""
    done = _oneshot(harness_dir, TEST_TIMEOUT, "pytest")
    return None if done is None else (done.returncode, done.stdout + done.stderr)


# --- an episode -----------------------------------------------------------------------------

def _fields(value: Any, names: Iterable[str]) -> dict[str, Any]:
    """`value`'s fields as JSON (tuples become lists). The runner's own objects, so a field
    JSON can't hold is a bug here and raises."""
    if is_dataclass(value):
        names = [f.name for f in fields(value) if f.name in names]
    return json.loads(json.dumps({n: getattr(value, n, None) for n in names}))


def answer(request: Any, act: Act, chat: Chat) -> dict[str, Any]:
    """The reply to one `act` or `chat` request from the container. HarnessCrashed if the
    request is malformed; `Bypassed` becomes a reply the stub raises. Exceptions from `act`
    and `chat` themselves are ours and propagate."""
    from frozen.runner.episode import Bypassed  # here: episode imports this module

    op = request.get("op") if isinstance(request, Mapping) else None
    try:
        if op == "act":
            action = request.get("action")
            if not isinstance(action, list):
                raise HarnessCrashed(f"{PROTOCOL}: act without an action list")
            return {"ok": _fields(act(*action), ACTION_FIELDS)}
        messages, params = request.get("messages"), request.get("params")
        if not isinstance(params, Mapping):
            raise HarnessCrashed(f"{PROTOCOL}: chat without a params object")
        return {"ok": _fields(chat(messages, **params), COMPLETION_FIELDS)}
    except Bypassed as e:
        return {"bypassed": str(e)}


def ending(message: Mapping[str, Any]) -> Run:
    """The run's end, from the container's last message. Raises HarnessCrashed for a crash.
    Pure."""
    op = message.get("op")
    error = message.get("error")
    error = None if error is None else str(error)
    if op == "end":
        turns = message.get("turns")
        turns = tuple(t for t in turns if isinstance(t, dict)) if isinstance(turns, list) else ()
        return Run(str(message.get("status")), turns, error)
    if op == "bypassed":
        return Run("bypassed", (), error)
    if op == "crash":
        where = message.get("where")
        raise HarnessCrashed(f"{error} ({where})" if where else f"{error} (no harness line)")
    raise HarnessCrashed(f"{PROTOCOL}: unknown message {str(op)[:50]!r}")


def serve(inp: IO[str], out: IO[str], act: Act, chat: Chat) -> Run | None:
    """Answer the container's requests until it ends the run; None if it went away first."""
    while True:
        line = inp.readline(MAX_LINE + 1)
        if not line:
            return None
        if not line.endswith("\n"):
            raise HarnessCrashed(f"{PROTOCOL}: a message over {MAX_LINE} bytes")
        try:
            message = json.loads(line)
        except ValueError as e:
            raise HarnessCrashed(f"{PROTOCOL}: not JSON: {line[:200]!r}") from e
        if not isinstance(message, dict):
            raise HarnessCrashed(f"{PROTOCOL}: not a JSON object: {line[:200]!r}")
        if message.get("op") not in ("act", "chat"):
            return ending(message)
        reply = answer(message, act, chat)
        try:
            out.write(json.dumps(reply) + "\n")
            out.flush()
        except (BrokenPipeError, OSError):
            return None


class ContainerPlayer:
    """Plays each episode in a fresh container of the harness at `harness_dir`."""

    def __init__(self, harness_dir: Path):
        self.harness_dir = harness_dir

    def params(self) -> dict[str, Any]:
        return load(self.harness_dir)

    def __call__(self, task: Task, act: Act, chat: Chat) -> Run:
        tag = ensure_image()
        with _slots:
            return self._play(tag, task, act, chat)

    def _play(self, tag: str, task: Task, act: Act, chat: Chat) -> Run:
        name = _name()
        proc = subprocess.Popen(run_args(self.harness_dir, tag, name, "play"),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8")
        stderr: list[str] = []
        reader = threading.Thread(target=_keep_tail, args=(proc.stderr, stderr), daemon=True)
        reader.start()
        timed_out = threading.Event()

        def stop() -> None:
            timed_out.set()
            _kill(name)

        timer = threading.Timer(EPISODE_TIMEOUT, stop)
        timer.start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(json.dumps({"target": task.target,
                                             "start": dict(task.start)}) + "\n")
                proc.stdin.flush()
                run = serve(proc.stdout, proc.stdin, act, chat)
            except (BrokenPipeError, OSError):
                run = None
        except BaseException:
            _kill(name)
            raise
        finally:
            timer.cancel()
        if run is not None:
            _close(proc, name)
            return run
        code = _close(proc, name)
        reader.join(timeout=5)
        said = _tail("".join(stderr))
        if timed_out.is_set():
            raise HarnessCrashed(f"ran over {EPISODE_TIMEOUT // 60} min and was stopped")
        if code == DOCKER_FAILED:
            raise DockerError(f"docker run failed: {said}")
        if code == KILLED:
            raise HarnessCrashed(f"its process was killed, most likely over the {MEMORY}B "
                                 f"memory limit: {said}")
        raise HarnessCrashed(f"its process exited with code {code} before the run ended: {said}")


def _keep_tail(stream: IO[str] | None, into: list[str]) -> None:
    """Drain `stream`, keeping only its end in `into` (a harness may print a lot)."""
    if stream is None:
        return
    kept = ""
    for chunk in iter(lambda: stream.read(4096), ""):
        kept = (kept + chunk)[-STDERR_KEPT:]
        into[:] = [kept]


def _close(proc: subprocess.Popen, name: str) -> int:
    """Wait for the container to exit (it should, once the run has ended); kill it if not."""
    for pipe in (proc.stdin,):
        try:
            if pipe is not None:
                pipe.close()
        except OSError:
            pass
    try:
        return proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        _kill(name)
        return proc.wait()
