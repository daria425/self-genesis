"""Meta Agent: file tools stay inside harness/, and the session loop ends the right way."""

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
                                  "__pycache__/x.pyc", "harness/../secret.txt"])
def test_paths_outside_harness_are_refused(files, path):
    with pytest.raises(PathError):
        files.resolve(path)


def test_a_leading_harness_prefix_is_stripped(files):
    # s7: lfm wrote harness/agent.py every time and read the refusal as relative already
    files.write_file("harness/prompt.md", "x")
    assert files.read_file("prompt.md") == "x"
    assert not (files.root / "harness").exists()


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
        if isinstance(reply, SimpleNamespace):  # a whole completion, as given
            return reply
        if reply == "fail":
            return SimpleNamespace(error_kind="infra", error="502", tool_calls=(), content=None)
        if reply == "length":  # all tokens spent on reasoning: no content, no tool calls
            return SimpleNamespace(error_kind=None, error=None, content=None, tool_calls=(),
                                   finish_reason="length")
        return SimpleNamespace(error_kind=None, error=None, content=None, tool_calls=tuple(reply),
                               finish_reason="tool_calls" if reply else "stop")


EDIT = call("write_file", path="prompt.md", content="edited")  # a submit needs an edit before it


def play(client, files, max_submits=1, on_submit=lambda note: ("scored", False, True), **kw):
    return run("digest", client, files, CONFIG, on_submit, max_submits, prompt="SYSTEM", **kw)


def test_edits_then_submits(files):
    client = Script([call("read_file", path="prompt.md")],
                    [call("write_file", path="prompt.md", content="play better")],
                    [call("submit", note="Sharper prompt; torch, lantern; fewer invalid actions.")])
    sub = play(client, files)
    assert sub.status == "done" and sub.turns == 3
    assert sub.notes[0].startswith("Sharper prompt")
    assert files.read_file("prompt.md") == "play better"
    tool_results = [m["content"] for m in client.seen[1] if m["role"] == "tool"]
    assert tool_results == ["play well"]


def test_each_submit_is_scored_and_the_session_continues_on_the_same_files(files):
    scored = []

    def on_submit(note):
        scored.append((note, files.read_file("prompt.md")))
        return f"result {len(scored)}", False, True

    client = Script([call("write_file", path="prompt.md", content="v1")],
                    [call("submit", note="first")],
                    [call("write_file", path="prompt.md", content="v2")],
                    [call("submit", note="second")])
    sub = play(client, files, max_submits=2, on_submit=on_submit)
    assert sub.status == "done" and sub.notes == ("first", "second") and sub.turns == 4
    assert scored == [("first", "v1"), ("second", "v2")]
    assert client.seen[2][-1] == {"role": "tool", "tool_call_id": "c-submit", "content": "result 1"}


def test_a_submit_the_runner_did_not_count_leaves_the_budget(files):
    answers = iter([("nothing changed", False, False), ("scored", False, True)])
    client = Script([EDIT, call("submit", note="same")], [EDIT, call("submit", note="real")])
    sub = play(client, files, max_submits=1, on_submit=lambda note: next(answers))
    assert sub.status == "done" and sub.notes == ("real",) and sub.turns == 2


def test_tool_errors_go_back_to_the_model_and_the_loop_continues(files):
    client = Script([call("read_file", path="../secret.txt"), call("read_file", path="nope.md")],
                    [EDIT, call("submit", note="")], [EDIT, call("submit", note="done")])
    sub = play(client, files)
    assert sub.status == "done" and sub.notes == ("done",)
    results = [m["content"] for m in client.seen[1] if m["role"] == "tool"]
    assert results[0].startswith("error:") and "outside harness/" in results[0]
    assert results[1] == "error: nope.md: no such file"
    assert client.seen[2][-1]["content"] == "error: submit needs a note"


def test_a_reply_without_tool_calls_gets_a_nudge(files):
    client = Script([], [EDIT, call("submit", note="ok")])
    assert play(client, files).status == "done"
    assert client.seen[1][-1]["role"] == "user" and "submit(note)" in client.seen[1][-1]["content"]


def test_an_empty_reply_is_not_sent_back_and_running_out_of_tokens_is_named(files):
    # s3 it6: an empty assistant turn went back to the provider, which answered HTTP 400
    client = Script([call("list_files")], "length", [EDIT, call("submit", note="ok")])
    assert play(client, files).status == "done"
    sent = client.seen[2]
    assert all(m.get("content") or m.get("tool_calls") for m in sent if m["role"] == "assistant")
    assert sent[-1]["role"] == "user" and "ran out of tokens" in sent[-1]["content"]


def test_validate_reports_back_to_the_model(files):
    client = Script([call("validate")], [EDIT, call("submit", note="ok")])
    sub = play(client, files, validate=lambda: "tools.json: bad")
    assert sub.status == "done"
    assert client.seen[1][-1] == {"role": "tool", "tool_call_id": "c-validate",
                                  "content": "tools.json: bad"}


def test_run_tests_reports_back_to_the_model(files):
    client = Script([call("run_tests")], [EDIT, call("submit", note="ok")])
    play(client, files, run_tests=lambda: "tests failed\n1 failed")
    assert client.seen[1][-1]["content"] == "tests failed\n1 failed"


def test_read_task_reports_back_to_the_model(files):
    client = Script([call("read_task", task="torch")], [EDIT, call("submit", note="ok")])
    play(client, files, read_task=lambda task: f"run of {task}")
    assert client.seen[1][-1]["content"] == "run of torch"


def test_on_submit_can_stop_the_session_early(files):
    client = Script([EDIT, call("submit", note="a")])
    sub = play(client, files, max_submits=5, on_submit=lambda note: ("perfect", True, True))
    assert sub.status == "stopped" and sub.notes == ("a",)


def test_the_turn_budget_counts_from_the_last_submit(files):
    # max_turns 4: 3 turns + submit, then 4 more turns without one ends the session
    client = Script(*[[call("list_files")]] * 3, [EDIT, call("submit", note="a")],
                    *[[call("list_files")]] * 4)
    sub = play(client, files, max_submits=3)
    assert sub.status == "out_of_turns" and sub.notes == ("a",) and sub.turns == 8


def test_failed_model_call_ends_the_session_and_keeps_earlier_submits(files):
    sub = play(Script([EDIT, call("submit", note="a")], "fail"), files, max_submits=2)
    assert sub.status == "error" and sub.error == "502" and sub.notes == ("a",)


def test_a_submit_without_an_edit_is_refused_and_not_counted(files):
    # s9: after its first result lfm submitted notes describing edits it never wrote
    scored = []
    client = Script([call("submit", note="nothing written")],
                    [call("write_file", path="prompt.md", content="v1"), call("submit", note="a")],
                    [call("write_file", path="nope/../../x", content="y"), call("submit", note="b")],
                    [EDIT, call("submit", note="c")])
    sub = play(client, files, max_submits=2,
               on_submit=lambda note: (scored.append(note) or "scored", False, True))
    assert sub.status == "done" and sub.notes == ("a", "c") and scored == ["a", "c"]
    refused = [client.seen[1][-1]["content"], client.seen[3][-1]["content"]]
    assert all(r.startswith("error: nothing submitted") for r in refused)


def test_refused_submits_do_not_reset_the_turn_budget(files):
    client = Script(*[[call("submit", note="empty")]] * 4)
    sub = play(client, files, max_submits=1)
    assert sub.status == "out_of_turns" and sub.notes == () and sub.turns == 4


def test_edit_file_replaces_exactly_one_occurrence(files):
    files.write_file("prompt.md", "gather logs\ncraft planks\ncraft planks\n")
    with pytest.raises(ValueError, match="found 2 times.*more of the text"):
        files.edit_file("prompt.md", "craft planks", "craft sticks")
    with pytest.raises(ValueError, match="found 0 times"):
        files.edit_file("prompt.md", "smelt", "x")
    with pytest.raises(ValueError, match="old is empty"):
        files.edit_file("prompt.md", "", "x")
    assert files.edit_file("prompt.md", "logs\ncraft planks\ncraft", "logs\ncraft planks\nskip") \
        == "edited prompt.md (37 chars)"
    assert files.read_file("prompt.md") == "gather logs\ncraft planks\nskip planks\n"
    with pytest.raises(PathError):
        files.edit_file("../secret.txt", "gate", "x")


def test_an_edit_counts_as_a_change_for_submit_and_a_failed_one_does_not(files):
    client = Script([call("edit_file", path="prompt.md", old="nope", new="x"),
                     call("submit", note="a")],
                    [call("edit_file", path="prompt.md", old="well", new="better"),
                     call("submit", note="b")])
    sub = play(client, files)
    assert sub.status == "done" and sub.notes == ("b",)
    assert files.read_file("prompt.md") == "play better"


def test_running_out_of_turns_resets_and_continues_until_resets_run_out(files):
    # max_turns 4: four turns without a submit -> reset (told so), fresh budget, edits needed again
    stuck = []

    def on_stuck():
        stuck.append(len(stuck) + 1)
        return f"reset {len(stuck)}"

    client = Script(*[[EDIT]] * 4,                                  # stuck once
                    [call("submit", note="too early")],             # refused: the reset undid the edit
                    [EDIT, call("submit", note="a")],               # fresh budget: scored
                    *[[call("list_files")]] * 4,                    # stuck again
                    *[[call("list_files")]] * 4)                    # and again: no reset left
    sub = play(client, files, max_submits=3, on_stuck=on_stuck, max_resets=2)
    assert sub.status == "out_of_turns" and sub.notes == ("a",) and sub.resets == 2
    assert stuck == [1, 2]
    told = [m["content"] for m in client.seen[-1] if m["role"] == "user"]
    assert told[-2:] == ["reset 1", "reset 2"]


def test_saved_messages_resume_the_conversation(files):
    saved = []
    sub = play(Script([EDIT, call("submit", note="a")], "fail"), files, max_submits=3,
               on_turn=lambda messages: saved.append([dict(m) for m in messages]))
    assert sub.status == "error" and len(saved) == 1  # saved after the turn that submitted

    resumed = saved[-1] + [{"role": "user", "content": "resumed"}]
    client = Script([call("submit", note="b")])
    sub = play(client, files, max_submits=1, messages=resumed, edited=True)  # submits left
    assert sub.status == "done" and sub.notes == ("b",)
    assert client.seen[0][0]["content"] == "SYSTEM" and client.seen[0][-1]["content"] == "resumed"
    assert [m.get("content") for m in client.seen[0] if m["role"] == "tool"][-1] == "scored"


def test_a_prompt_past_max_context_ends_the_session(files):
    big = SimpleNamespace(error_kind=None, error=None, content=None, finish_reason="tool_calls",
                          tool_calls=(call("list_files"),), usage={"prompt_tokens": 701})
    client = Script([EDIT, call("submit", note="a")], big)
    config = Config(model="m", provider="p", temperature=0, reasoning_effort="high", max_turns=4,
                    max_context=700)
    sub = run("digest", client, files, config, lambda note: ("scored", False, True), 3, prompt="SYSTEM")
    assert sub.status == "context_full" and sub.notes == ("a",) and "701" in sub.error


def test_params_leave_out_temperature_and_add_cache_control_when_configured():
    opus = Config(model="m", provider="p", temperature=None, reasoning_effort="medium",
                  max_turns=4, cache_ttl="1h").params()
    assert "temperature" not in opus
    assert opus["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    qwen = CONFIG.params()
    assert qwen["temperature"] == 0 and "cache_control" not in qwen


def test_reasoning_summary_is_requested_only_when_configured():
    sol = Config(model="m", provider="p", temperature=None, reasoning_effort="medium",
                 max_turns=4, reasoning_summary="detailed").params()
    assert sol["reasoning"] == {"effort": "medium", "summary": "detailed"}
    assert CONFIG.params()["reasoning"] == {"effort": "high"}


def test_reasoning_goes_to_on_reasoning_and_is_never_sent_back(files):
    thought = SimpleNamespace(error_kind=None, error=None, content=None, finish_reason="tool_calls",
                              tool_calls=(EDIT,), reasoning="Considering dependency orders.",
                              usage={"completion_tokens_details": {"reasoning_tokens": 944}})
    client = Script(thought, [call("submit", note="a")])
    got = []
    play(client, files, on_reasoning=lambda *a: got.append(a))
    assert got == [(1, "Considering dependency orders.", 944), (2, None, None)]
    assert "Considering" not in json.dumps(client.seen[-1])


def test_the_checked_in_config_passes_preflight_on_its_pinned_endpoint():
    # supported_parameters of GPT-6.2-sol on `openai`, read from OpenRouter 2026-12-10
    from frozen.llm.client import missing_parameters, required_parameters
    openai = {"tag": "openai", "supported_parameters": [
        "include_reasoning", "max_tokens", "reasoning", "reasoning_effort", "response_format",
        "seed", "structured_outputs", "tool_choice", "tools", "verbosity"]}
    config = Config.load()
    assert config.provider == "openai"
    assert missing_parameters(required_parameters(config.params()), [openai]) is None
