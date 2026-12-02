"""Meta Agent: file tools stay inside harness/, and the loop ends the right way."""

import json
from types import SimpleNamespace

import pytest

from meta_agent.agent import Config, FileTools, PathError, run

CONFIG = Config(model="m", provider="p", temperature=0, reasoning_effort="high", max_turns=4)


@pytest.fixture
def files(tmp_path):
    root = tmp_path / "harness"
    root.mkdir()
    (root / "prompt.md").write_text("play well")
    (tmp_path / "secret.txt").write_text("gate tasks")
    return FileTools(root)


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/passwd", "a/../../secret.txt", "", "  ",
                                  "__pycache__/x.pyc",
                                  "harness/agent.py"])  # s3 it4: never loaded
def test_paths_outside_harness_are_refused(files, path):
    with pytest.raises(PathError):
        files.resolve(path)


def test_symlink_pointing_outside_is_refused(files):
    (files.root / "link").symlink_to(files.root.parent / "secret.txt")
    with pytest.raises(PathError):
        files.read_file("link")


def test_write_read_list_delete(files):
    files.write_file("skills/pickaxe.md", "craft it")
    assert files.read_file("skills/pickaxe.md") == "craft it"
    assert "skills/pickaxe.md (8 bytes)" in files.list_files().splitlines()
    files.delete_file("skills/pickaxe.md")
    assert "skills/pickaxe.md" not in files.list_files()


def test_writing_the_directory_itself_is_refused(files):
    with pytest.raises(PathError):
        files.write_file(".", "x")


def call(name, **args):
    return {"id": f"c-{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class Script:
    """Fake client: one reply per call; records the messages it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def __call__(self, messages, **params):
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if reply == "fail":
            return SimpleNamespace(error_kind="infra", error="502", tool_calls=(), content=None)
        if reply == "length":  # all tokens spent on reasoning: no content, no tool calls
            return SimpleNamespace(error_kind=None, error=None, content=None, tool_calls=(),
                                   finish_reason="length")
        return SimpleNamespace(error_kind=None, error=None, content=None, tool_calls=tuple(reply),
                               finish_reason="tool_calls" if reply else "stop")


def test_edits_then_submits(files):
    client = Script([call("read_file", path="prompt.md")],
                    [call("write_file", path="prompt.md", content="play better")],
                    [call("submit", note="Sharper prompt; torch, lantern; fewer invalid actions.")])
    sub = run("digest", client, files, CONFIG, prompt="SYSTEM")
    assert sub.status == "submitted" and sub.turns == 3
    assert sub.note.startswith("Sharper prompt")
    assert files.read_file("prompt.md") == "play better"
    tool_results = [m["content"] for m in client.seen[1] if m["role"] == "tool"]
    assert tool_results == ["play well"]


def test_tool_errors_go_back_to_the_model_and_the_loop_continues(files):
    client = Script([call("read_file", path="../secret.txt"), call("read_file", path="nope.md")],
                    [call("submit", note="")], [call("submit", note="done")])
    sub = run("digest", client, files, CONFIG, prompt="SYSTEM")
    assert sub.status == "submitted"
    results = [m["content"] for m in client.seen[1] if m["role"] == "tool"]
    assert results[0].startswith("error:") and "outside harness/" in results[0]
    assert results[1] == "error: nope.md: no such file"
    assert client.seen[2][-1]["content"] == "error: submit needs a note"


def test_a_reply_without_tool_calls_gets_a_nudge(files):
    client = Script([], [call("submit", note="ok")])
    assert run("digest", client, files, CONFIG, prompt="SYSTEM").status == "submitted"
    assert client.seen[1][-1]["role"] == "user" and "submit(note)" in client.seen[1][-1]["content"]


def test_an_empty_reply_is_not_sent_back_and_running_out_of_tokens_is_named(files):
    # s3 it6: an empty assistant turn went back to the provider, which answered HTTP 400
    client = Script([call("list_files")], "length", [call("submit", note="ok")])
    assert run("digest", client, files, CONFIG, prompt="SYSTEM").status == "submitted"
    sent = client.seen[2]
    assert all(m.get("content") or m.get("tool_calls") for m in sent if m["role"] == "assistant")
    assert sent[-1]["role"] == "user" and "ran out of tokens" in sent[-1]["content"]


def test_validate_reports_back_to_the_model(files):
    client = Script([call("validate")], [call("submit", note="ok")])
    sub = run("digest", client, files, CONFIG, prompt="SYSTEM", validate=lambda: "tools.json: bad")
    assert sub.status == "submitted"
    assert client.seen[1][-1] == {"role": "tool", "tool_call_id": "c-validate",
                                  "content": "tools.json: bad"}


def test_running_out_of_turns_is_no_submit(files):
    client = Script(*[[call("list_files")]] * 4)
    sub = run("digest", client, files, CONFIG, prompt="SYSTEM")
    assert sub.status == "no_submit" and sub.note is None and sub.turns == 4


def test_failed_model_call_ends_the_attempt(files):
    sub = run("digest", Script("fail"), files, CONFIG, prompt="SYSTEM")
    assert sub.status == "error" and sub.error == "502"
