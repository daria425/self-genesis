"""v0 Meta Agent: one attempt at improving the harness (ADR-0010).

A tool loop: the model reads the first message (history + digest), looks at `harness/`
through file tools, edits it, and calls `submit(note)`. Every file tool is confined to the
harness directory; nothing else on disk can be read or written through them.

This directory is ours, not the Meta Agent's: it can't edit its own prompt, tools or config.
The model client is injected (the frozen OpenRouter client in real runs), so this module
doesn't import `frozen/`.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from langfuse import observe

META_DIR = Path(__file__).parent
MAX_FILE_CHARS = 200_000

log = logging.getLogger(__name__)


class PathError(ValueError):
    """A path the file tools refuse: outside the harness, absolute, or a cache."""


class FileTools:
    """list / read / write / delete, confined to `root`."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def resolve(self, rel: str) -> Path:
        """`rel` as a path inside root. Symlinks are followed before the check, so one that
        points outside is refused too."""
        if not isinstance(rel, str) or not rel.strip():
            raise PathError("path is empty")
        if Path(rel).is_absolute() or Path(rel).parts[:1] == ("harness",):
            raise PathError(f"{rel}: use a path relative to harness/, e.g. agent.py")
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise PathError(f"{rel}: outside harness/")
        if "__pycache__" in path.relative_to(self.root).parts:
            raise PathError(f"{rel}: caches are off limits")
        return path

    def list_files(self) -> str:
        files = sorted(p for p in self.root.rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts)
        return "\n".join(f"{p.relative_to(self.root)} ({p.stat().st_size} bytes)" for p in files)

    def read_file(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise PathError(f"{path}: no such file")
        return target.read_text()

    def write_file(self, path: str, content: str) -> str:
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if len(content) > MAX_FILE_CHARS:
            raise ValueError(f"content is {len(content)} chars; the limit is {MAX_FILE_CHARS}")
        target = self.resolve(path)
        if target == self.root:
            raise PathError(f"{path}: is the harness directory itself")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"wrote {target.relative_to(self.root)} ({len(content)} chars)"

    def delete_file(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise PathError(f"{path}: no such file")
        target.unlink()
        return f"deleted {target.relative_to(self.root)}"


def _fn(name: str, description: str, **params: str) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(params),
                       "properties": {k: {"type": "string", "description": v}
                                      for k, v in params.items()}}}}


TOOLS = [
    _fn("list_files", "List every file in harness/ with its size."),
    _fn("read_file", "Read a file in harness/.", path="Path relative to harness/, e.g. prompt.md"),
    _fn("write_file", "Create or overwrite a file in harness/ with the full new content.",
        path="Path relative to harness/", content="The complete file content"),
    _fn("delete_file", "Delete a file in harness/.", path="Path relative to harness/"),
    _fn("validate", "Check harness/ as it is now, without playing a task: .json and .yaml "
        "files parse, the code passes the static check, and agent.py imports and loads. "
        "Returns 'ok' or every problem found. Call it before submit."),
    _fn("submit", "Finish this attempt. Call it once your change is written.",
        note="What you changed, which pattern in the digest it addresses (name a few tasks), "
             "and which metric you expect to move. A few sentences."),
]


@dataclass(frozen=True)
class Config:
    model: str
    provider: str  # OpenRouter provider slug, pinned
    temperature: float
    reasoning_effort: str
    max_turns: int

    @classmethod
    def load(cls, path: Path = META_DIR / "config.yaml") -> "Config":
        return cls(**yaml.safe_load(path.read_text()))

    def params(self) -> dict[str, Any]:
        return {"model": self.model, "provider": self.provider,
                "temperature": self.temperature, "tools": TOOLS,
                "reasoning": {"effort": self.reasoning_effort}}


@dataclass(frozen=True)
class Submission:
    """How the attempt ended. `note` is set only when the model submitted."""

    status: Literal["submitted", "no_submit", "error"]
    note: str | None
    turns: int
    error: str | None = None


Chat = Callable[..., Any]  # chat(messages, **params) -> Completion (frozen.llm.client)
Validate = Callable[[], str]  # checks harness/ as it is on disk (frozen.runner.check.validate)

NUDGE = "Use the tools to inspect and edit harness/. When your change is written, call submit(note)."
NUDGE_LENGTH = ("Your last reply ran out of tokens before it said or did anything. "
                "Think less and act: write your change, then call submit(note).")


def _call_tool(files: FileTools, validate: Validate | None, name: str, args: dict[str, Any]) -> str:
    try:
        if name == "validate":
            return validate() if validate else "error: validate is not available"
        if name == "list_files":
            return files.list_files()
        if name == "read_file":
            return files.read_file(args["path"])
        if name == "write_file":
            return files.write_file(args["path"], args["content"])
        if name == "delete_file":
            return files.delete_file(args["path"])
        return f"error: unknown tool {name!r}"
    except KeyError as e:
        return f"error: missing argument {e}"
    except (PathError, ValueError, OSError) as e:
        return f"error: {e}"


@observe(name="meta-agent", as_type="agent")
def run(first_message: str, client: Chat, files: FileTools, config: Config,
        prompt: str | None = None, validate: Validate | None = None) -> Submission:
    """Play one attempt until the model submits, runs out of turns, or the client fails.

    `validate` is injected (like the client) so this module doesn't import `frozen/`."""
    prompt = prompt if prompt is not None else (META_DIR / "prompt.md").read_text()
    messages: list[dict[str, Any]] = [{"role": "system", "content": prompt},
                                      {"role": "user", "content": first_message}]
    params = config.params()
    for turn in range(1, config.max_turns + 1):
        completion = client(messages, **params)
        if completion.error_kind is not None:
            return Submission("error", None, turn, completion.error)
        calls = list(completion.tool_calls)
        if completion.content or calls:  # an empty assistant turn is rejected by some providers
            messages.append({"role": "assistant", "content": completion.content,
                             **({"tool_calls": calls} if calls else {})})
        if not calls:
            ran_out = completion.finish_reason == "length"
            messages.append({"role": "user", "content": NUDGE_LENGTH if ran_out else NUDGE})
            continue
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments are not an object")
            except ValueError as e:
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": f"error: unreadable arguments: {e}"})
                continue
            if name == "submit":
                note = str(args.get("note") or "").strip()
                if note:
                    log.info("meta agent submitted after %d turns", turn)
                    return Submission("submitted", note, turn)
                result = "error: submit needs a note"
            else:
                result = _call_tool(files, validate, name, args)
            log.info("meta agent %s(%s) -> %s", name, args.get("path", ""), result.splitlines()[0][:80]
                     if result else "")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return Submission("no_submit", None, config.max_turns)
