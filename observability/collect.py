"""What the dashboard shows, read from `runs/`, the improve logs, the box and the pod.

Parsers are pure (unit tested); the `read_*`/`probe_*` functions do the I/O around them.
Nothing here writes anywhere, and no secret leaves this process: the browser only sees the
dicts these functions return.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
META = RUNS / "meta"
WORKTREES = Path.home() / "self-genesis-sessions"

STALL_MINUTES = 15           # an improve process whose log is quiet this long is "stalled"
DISK_WARN = 0.7              # cleanup worth doing past this share of the disk
DOCKER_RECLAIM_WARN = 1e9    # or this many reclaimable Docker bytes

SAFE = re.compile(r"^[\w.:-]+$")   # run ids, task ids, session names


# ---------------------------------------------------------------- pure parsers

def natural_key(name: str) -> list[Any]:
    """`s9` before `s10`. Pure."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def _num(cell: str) -> float | None:
    try:
        return float(cell)
    except ValueError:
        return None


def _sei(cell: str) -> dict[str, float | None] | None:
    """'0.967 / 0.671 / 5.2' -> success, efficiency, invalid. '–' -> None. Pure."""
    parts = [p.strip() for p in cell.split("/")]
    if len(parts) != 3:
        return None
    s, e, i = (_num(p) for p in parts)
    return {"success": s, "action_efficiency": e, "invalid": i}


def parse_progress(text: str) -> dict[str, Any]:
    """`progress.md` -> submit rows and event rows (ended/paused/resumed/out of turns). Pure."""
    rows: list[dict[str, Any]] = []
    events: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.startswith("|") or line.startswith("| ---") or line.startswith("| submit"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6:
            continue
        submit, at, outcome, train, held, note = cells[:6]
        if submit == "":
            events.append({"at": at, "text": outcome})
            continue
        rows.append({"submit": int(submit), "at": at, "outcome": outcome,
                     "train": _sei(train), "held_back": _sei(held), "note": note})
    return {"rows": rows, "events": events}


def session_state(progress: Mapping[str, Any], running: bool) -> str:
    """running | ended | paused | died. The last event wins; a session with no closing event
    and no live process died (killed, crashed, box restarted). Pure."""
    if running:
        return "running"
    for ev in reversed(progress["events"]):
        word = ev["text"].split(":")[0]
        if word in ("ended", "paused"):
            return word
        if word == "resumed":
            break
    return "died"


def session_summary(name: str, progress: Mapping[str, Any], running: bool) -> dict[str, Any]:
    """One overview row: baseline, best (highest train success, ties to the later submit,
    as the gate picks), submits so far, state. Pure."""
    rows = progress["rows"]
    baseline = next((r for r in rows if r["outcome"] == "baseline"), None)
    bests = [r for r in rows if r["outcome"] == "new_best"]
    best = bests[-1] if bests else None
    submits = [r for r in rows if r["submit"] > 0]
    last_event = progress["events"][-1] if progress["events"] else None
    return {
        "session": name,
        "state": session_state(progress, running),
        "started": baseline["at"] if baseline else (rows[0]["at"] if rows else None),
        "submits": len(submits),
        "baseline": baseline,
        "best": best,
        "last_event": last_event["text"] if last_event else None,
    }


EPISODE = re.compile(r"^episode (\S+): status=(\S+) success=(\S+) steps=(\d+)/(\d+)")
EVAL_START = re.compile(r"^eval (\S+): (\d+) (\w+) tasks")
EVAL_QUEUED = re.compile(r"^eval (train|gate) \((\S+)\)")
SUBMIT = re.compile(r"^meta agent submit (\d+)")


def parse_log(lines: list[str]) -> dict[str, Any]:
    """Where an improve log is now. Episodes of train and gate interleave and their lines
    don't say which eval they belong to, so progress counts every episode since the last
    `eval train|gate (…)` line against the tasks of the evals started since. Pure."""
    phase = "starting"
    session = None
    submit = 0
    evals: list[str] = []
    expected = 0
    episodes: list[dict[str, Any]] = []
    last_meta = None
    for raw in lines:
        line = raw.rstrip("\n")
        if line.startswith("session "):
            session = line.split()[1].rstrip(":")
        elif m := SUBMIT.match(line):
            submit = int(m.group(1))
        elif line.startswith("meta agent "):
            if phase == "eval":       # first Meta Agent line after an eval: a new round
                evals, expected, episodes = [], 0, []
            phase = "meta"
            last_meta = line[len("meta agent "):][:200]
        elif m := EVAL_QUEUED.match(line):
            if phase != "eval":
                evals, expected, episodes = [], 0, []
            phase = "eval"
            evals.append(m.group(2))
        elif m := EVAL_START.match(line):
            expected += int(m.group(2))
        elif m := EPISODE.match(line):
            episodes.append({"task": m.group(1), "status": m.group(2),
                             "success": m.group(3) == "True",
                             "steps": int(m.group(4)), "optimal": int(m.group(5))})
    done = len(episodes)
    return {
        "session": session,
        "phase": phase,
        "submit": submit,
        "evals": evals,
        "episodes_done": done,
        "episodes_expected": expected,
        "successes": sum(e["success"] for e in episodes),
        "statuses": _count(e["status"] for e in episodes),
        "last_meta": last_meta,
    }


def _count(items: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


POD_URL = re.compile(r"https://([a-z0-9]+)-\d+\.proxy\.runpod\.net")


def pod_id(url: str | None) -> str | None:
    """`https://<pod id>-8000.proxy.runpod.net/v1` -> pod id. Pure."""
    m = POD_URL.match(url or "")
    return m.group(1) if m else None


def cleanup_reasons(box: Mapping[str, Any]) -> list[str]:
    """Why a cleanup is worth doing now, from a `read_box` dict. Empty: nothing to do. Pure."""
    out = []
    disk = box.get("disk") or {}
    if disk.get("total") and disk["used"] / disk["total"] > DISK_WARN:
        out.append(f"disk {disk['used'] / disk['total']:.0%} full")
    reclaim = (box.get("docker") or {}).get("reclaimable", 0)
    if reclaim > DOCKER_RECLAIM_WARN:
        out.append(f"{reclaim / 1e9:.1f} GB of Docker reclaimable")
    done = [w["name"] for w in box.get("worktrees", []) if w.get("finished")]
    if done:
        out.append(f"finished session worktrees: {', '.join(done)}")
    return out


def episode_row(result: Mapping[str, Any]) -> dict[str, Any]:
    """One row of an eval's episode list. Pure."""
    rep = result.get("report") or {}
    g = rep.get("grade") or {}
    usage = rep.get("usage") or {}
    return {
        "id": result.get("id"),
        "tags": result.get("tags", []),
        "success": g.get("success"),
        "status": g.get("status"),
        "steps": g.get("steps"),
        "action_steps": g.get("action_steps"),
        "optimal_steps": g.get("optimal_steps"),
        "efficiency": g.get("action_efficiency"),
        "invalid": g.get("invalid_actions"),
        "waste": g.get("waste"),
        "error": g.get("error"),
        "model_calls": usage.get("model_calls"),
        "cost": usage.get("cost"),
    }


def episode_detail(result: Mapping[str, Any]) -> dict[str, Any]:
    """Everything one episode recorded, with model calls in step order between the actions
    (`actions_before`). Requests stay compact: each call carries only the messages that
    changed since the call before (`same_as_previous` kept). Pure."""
    rep = result.get("report") or {}
    calls = rep.get("model_calls") or []
    timeline: list[dict[str, Any]] = []
    actions = rep.get("log") or []
    ci = 0
    for a in actions:
        while ci < len(calls) and calls[ci].get("actions_before", 0) < a.get("step", 0):
            timeline.append({"kind": "call", "index": ci, **calls[ci]})
            ci += 1
        timeline.append({"kind": "action", **a})
    for k in range(ci, len(calls)):
        timeline.append({"kind": "call", "index": k, **calls[k]})
    return {
        "id": result.get("id"),
        "tags": result.get("tags", []),
        "task": rep.get("task"),
        "grade": rep.get("grade"),
        "plan": rep.get("plan"),
        "harness_status": rep.get("harness_status"),
        "usage": rep.get("usage"),
        "timeline": timeline,
    }


# ---------------------------------------------------------------- I/O

def _run(cmd: list[str], timeout: float = 10) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def running_sessions() -> list[str]:
    """Session names of live `scripts/improve.py` processes."""
    out = _run(["pgrep", "-af", "scripts/improve.py"]) or ""
    return sorted({m.group(1) for m in re.finditer(r"--session (\S+)", out)}, key=natural_key)


def read_sessions(running: list[str]) -> list[dict[str, Any]]:
    out = []
    if not META.is_dir():
        return out
    for d in sorted(META.iterdir(), key=lambda p: natural_key(p.name)):
        p = d / "progress.md"
        if p.is_file():
            out.append(session_summary(d.name, parse_progress(p.read_text()), d.name in running))
    return out


def read_session(name: str) -> dict[str, Any] | None:
    d = META / name
    if not SAFE.match(name) or not d.is_dir():
        return None
    progress = parse_progress((d / "progress.md").read_text()) if (d / "progress.md").is_file() else {"rows": [], "events": []}
    history = []
    if (d / "history.jsonl").is_file():
        history = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines() if x.strip()]
    session = json.loads((d / "session.json").read_text()) if (d / "session.json").is_file() else None
    baseline = json.loads((d / "baseline.json").read_text()) if (d / "baseline.json").is_file() else None
    diffs = sorted((p.name for p in d.glob("*.diff")), key=natural_key)
    return {"session": name, "summary": session_summary(name, progress, name in running_sessions()),
            "progress": progress, "history": history, "session_json": session,
            "baseline_runs": baseline, "diffs": diffs}


def read_diff(name: str, diff: str) -> str | None:
    p = META / name / diff
    if not SAFE.match(name) or not SAFE.match(diff) or not diff.endswith(".diff") or not p.is_file():
        return None
    return p.read_text()


def _tail_lines(path: Path, max_bytes: int = 4_000_000) -> list[str]:
    """The log's lines, minus Langfuse's 'No active span' noise; at most the last few MB."""
    size = path.stat().st_size
    with path.open("rb") as f:
        f.seek(max(0, size - max_bytes))
        text = f.read().decode("utf-8", "replace")
    return [x for x in text.splitlines() if not x.startswith("Context error:")]


def read_lane(running: list[str]) -> dict[str, Any]:
    """The newest improve log and what it says, whether its process lives, and tmux."""
    logs = sorted(RUNS.glob("improve-*.log"), key=lambda p: p.stat().st_mtime)
    tmux = [x.split(":")[0] for x in (_run(["tmux", "ls"]) or "").splitlines() if ":" in x]
    out: dict[str, Any] = {"running": running, "tmux": tmux, "log": None}
    if not logs:
        return out
    newest = logs[-1]
    lines = _tail_lines(newest)
    age = time.time() - newest.stat().st_mtime
    state = parse_log(lines)
    alive = (state["session"] or newest.stem.removeprefix("improve-")) in running
    out["log"] = {
        "file": newest.name,
        "age_s": round(age),
        "alive": alive,
        "stalled": alive and age > STALL_MINUTES * 60,
        "tail": lines[-15:],
        **state,
    }
    return out


def read_box() -> dict[str, Any]:
    total, used, free = shutil.disk_usage("/")
    mem: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    docker: dict[str, Any] = {}
    df = _run(["docker", "system", "df", "--format", "{{json .}}"])
    if df:
        rows = [json.loads(x) for x in df.splitlines() if x.strip()]
        docker["rows"] = [{k: r.get(k) for k in ("Type", "TotalCount", "Active", "Size", "Reclaimable")} for r in rows]
        docker["reclaimable"] = sum(_bytes(r.get("Reclaimable", "0B").split()[0]) for r in rows)
    ps = _run(["docker", "ps", "-q"])
    docker["running"] = len(ps.split()) if ps else 0
    worktrees = []
    states = {s["session"]: s["state"] for s in read_sessions(running_sessions())}
    if WORKTREES.is_dir():
        for w in sorted(WORKTREES.iterdir(), key=lambda p: natural_key(p.name)):
            if w.is_dir():
                st = states.get(w.name)
                worktrees.append({"name": w.name, "state": st, "finished": st in ("ended",)})
    return {
        "host": os.uname().nodename,
        "disk": {"total": total, "used": used, "free": free},
        "mem": {"total": mem.get("MemTotal"), "available": mem.get("MemAvailable")},
        "load": os.getloadavg(),
        "cpus": os.cpu_count(),
        "uptime_s": _uptime(),
        "docker": docker,
        "worktrees": worktrees,
    }


def _uptime() -> float | None:
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except OSError:
        return None


UNITS = {"B": 1, "kB": 1e3, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}


def _bytes(s: str) -> float:
    """'90.81MB' -> 90810000.0. Pure."""
    m = re.match(r"([\d.]+)\s*([A-Za-z]+)", s)
    return float(m.group(1)) * UNITS.get(m.group(2), 1) if m else 0.0


def read_runs_size() -> dict[str, Any]:
    """Size of `runs/` (slow on a few GB: the server caches it)."""
    out = _run(["du", "-sb", str(RUNS)], timeout=60) or ""
    count = sum(1 for _ in RUNS.iterdir()) if RUNS.is_dir() else 0
    return {"bytes": int(out.split()[0]) if out.split() else None, "entries": count}


def env() -> dict[str, str | None]:
    """`.env` read fresh each time, so a new pod's URL shows up without a restart."""
    return {**dotenv_values(ROOT / ".env")}


def _http_json(url: str, headers: Mapping[str, str] | None = None, data: bytes | None = None,
               timeout: float = 8) -> tuple[int | None, Any]:
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "observability", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        log.info("GET %s failed: %s", url.split("?")[0], e)
        return None, None


RUNPOD_QUERY = """query { myself { clientBalance currentSpendPerHr
  pods { id name desiredStatus costPerHr lastStartedAt
         runtime { uptimeInSeconds } machine { gpuDisplayName } } } }"""


def probe_gpu() -> dict[str, Any]:
    """The Task Runner endpoint from `.env`, whether vLLM answers, and the RunPod account."""
    e = env()
    url = e.get("TASK_RUNNER_URL")
    pid = pod_id(url)
    out: dict[str, Any] = {"pod_id": pid, "endpoint": bool(url)}
    if url:
        t0 = time.time()
        code, body = _http_json(url.rstrip("/") + "/models",
                                {"Authorization": f"Bearer {e.get('TASK_RUNNER_KEY') or ''}"})
        out["vllm"] = {"http": code, "ms": round((time.time() - t0) * 1000),
                       "models": [m.get("id") for m in (body or {}).get("data", [])] if code == 200 else []}
    key = e.get("RUNPOD_API_KEY")
    if not key:
        out["runpod"] = {"error": "no RUNPOD_API_KEY in .env"}
        return out
    code, body = _http_json("https://api.runpod.io/graphql",
                            {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                            json.dumps({"query": RUNPOD_QUERY}).encode())
    me = ((body or {}).get("data") or {}).get("myself") if code == 200 else None
    if not me:
        out["runpod"] = {"error": f"RunPod API answered {code}"
                         + (f": {body['errors'][0].get('message')}" if body and body.get("errors") else "")}
        return out
    pods = [{"id": p["id"], "name": p.get("name"), "status": p.get("desiredStatus"),
             "cost_per_hr": p.get("costPerHr"), "gpu": (p.get("machine") or {}).get("gpuDisplayName"),
             "uptime_s": (p.get("runtime") or {}).get("uptimeInSeconds"),
             "is_task_runner": p["id"] == pid} for p in me.get("pods") or []]
    spend = me.get("currentSpendPerHr") or 0
    balance = me.get("clientBalance")
    out["runpod"] = {"balance": balance, "spend_per_hr": spend, "pods": pods,
                     "hours_left": round(balance / spend, 1) if balance is not None and spend else None}
    return out


def probe_openrouter() -> dict[str, Any]:
    key = env().get("OPENROUTER_API_KEY")
    if not key:
        return {"error": "no OPENROUTER_API_KEY"}
    code, body = _http_json("https://openrouter.ai/api/v1/credits", {"Authorization": f"Bearer {key}"})
    d = (body or {}).get("data") if code == 200 else None
    if not d:
        return {"error": f"OpenRouter answered {code}"}
    return {"total": d.get("total_credits"), "used": d.get("total_usage"),
            "left": round((d.get("total_credits") or 0) - (d.get("total_usage") or 0), 2)}


# ---------------------------------------------------------------- eval reports

def _report_path(run_id: str) -> Path | None:
    if not SAFE.match(run_id):
        return None
    d = RUNS / run_id
    if not d.is_dir():
        return None
    files = [p for p in d.glob("*.json")]
    return files[0] if len(files) == 1 else None


_cache: dict[Path, tuple[float, Any]] = {}


def load_report(run_id: str) -> Any | None:
    """An eval report, cached by mtime (they're ~10 MB)."""
    p = _report_path(run_id)
    if p is None:
        return None
    mt = p.stat().st_mtime
    hit = _cache.get(p)
    if hit and hit[0] == mt:
        return hit[1]
    data = json.loads(p.read_text())
    if len(_cache) > 8:
        _cache.pop(next(iter(_cache)))
    _cache[p] = (mt, data)
    return data


def read_eval(run_id: str) -> dict[str, Any] | None:
    d = load_report(run_id)
    if d is None:
        return None
    return {k: d.get(k) for k in ("run_id", "bucket", "model", "provider", "harness_hash",
                                  "world_hash", "session_id", "summary", "rerun")} | {
        "episodes": [episode_row(r) for r in d.get("results", [])]}


def read_episode(run_id: str, task: str) -> dict[str, Any] | None:
    d = load_report(run_id)
    if d is None:
        return None
    for r in d.get("results", []):
        if r.get("id") == task:
            return episode_detail(r)
    return None
