"""The dashboard: one page and a JSON API over `collect`. Binds to localhost only; reach it
with `ssh -L 8765:localhost:8765 genesis@<box>` and open http://localhost:8765.

    uv run python -m observability.server [--port 8765]
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

from observability import collect

log = logging.getLogger("observability")
PAGE = Path(__file__).with_name("index.html")


class TTL:
    """Cache one slow reading for `seconds`; one caller refreshes at a time."""

    def __init__(self, fn: Callable[[], Any], seconds: float):
        self.fn, self.seconds = fn, seconds
        self.at, self.value = 0.0, None
        self.lock = threading.Lock()

    def get(self) -> Any:
        with self.lock:
            if time.time() - self.at > self.seconds:
                try:
                    self.value = self.fn()
                except Exception as e:  # a broken probe shows as an error, never a 500
                    log.exception("probe failed")
                    self.value = {"error": f"{type(e).__name__}: {e}"}
                self.at = time.time()
            return self.value


GPU = TTL(collect.probe_gpu, 60)
CREDIT = TTL(collect.probe_openrouter, 300)
RUNS_SIZE = TTL(collect.read_runs_size, 600)


def recent_runs(n: int = 25) -> list[dict[str, Any]]:
    dirs = [d for d in collect.RUNS.iterdir() if d.is_dir() and d.name != "meta"] if collect.RUNS.is_dir() else []
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return [{"run_id": d.name, "at": d.stat().st_mtime} for d in dirs[:n]]


def status() -> dict[str, Any]:
    running = collect.running_sessions()
    box = collect.read_box()
    box["runs"] = RUNS_SIZE.get()
    box["cleanup"] = collect.cleanup_reasons(box)
    return {
        "now": time.time(),
        "lane": collect.read_lane(running),
        "sessions": collect.read_sessions(running),
        "box": box,
        "gpu": GPU.get(),
        "openrouter": CREDIT.get(),
        "recent_runs": recent_runs(),
    }


def route(path: str) -> tuple[int, Any]:
    parts = [unquote(p) for p in path.strip("/").split("/")][1:]  # drop "api"
    match parts:
        case ["status"]:
            return 200, status()
        case ["session", name]:
            body = collect.read_session(name)
        case ["session", name, "diff", diff]:
            body = collect.read_diff(name, diff)
        case ["eval", run_id]:
            body = collect.read_eval(run_id)
        case ["episode", run_id, task]:
            body = collect.read_episode(run_id, task)
        case _:
            body = None
    return (200, body) if body is not None else (404, {"error": "not found"})


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if path.startswith("/api/"):
            try:
                code, body = route(path)
            except Exception as e:
                log.exception("api %s", path)
                code, body = 500, {"error": f"{type(e).__name__}: {e}"}
            self._send(code, json.dumps(body, default=str).encode(), "application/json")
            return
        self._send(404, b"not found", "text/plain")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        log.debug(fmt, *args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("dashboard on http://%s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
