"""Harness code in a container (ADR-0022): the protocol, and what the container can't reach.

The tests below the line need Docker: they run the real image (built on first use).
"""

import io
import json
import shutil
from pathlib import Path

import pytest

from frozen.container.entrypoint import blame
from frozen.data.recipes import RecipeBook
from frozen.runner import container
from frozen.runner.container import ContainerPlayer, ending, image_tag, run_args, serve
from frozen.runner.episode import Bypassed, run_episode
from frozen.runner.play import HarnessCrashed, Run, Task
from inprocess import InProcess
from test_episode import Recorder, turn

REPO = Path(__file__).resolve().parents[1]


def test_blame_takes_the_innermost_harness_frame_and_skips_the_stubs_and_libraries():
    h = Path("/work/harness")
    frames = [("/opt/runner/entrypoint.py", 170), (str(h / "agent.py"), 42),
              (str(h / "tools.py"), 7), ("/opt/runner/entrypoint.py", 120),
              ("/usr/lib/python3.12/json/encoder.py", 200)]
    assert blame(frames, h) == "harness/tools.py:7"  # json.dumps of what tools.py sent
    assert blame([("/opt/runner/entrypoint.py", 170)], h) is None


def test_ending_reads_the_last_message_and_trusts_none_of_it():
    assert ending({"op": "end", "status": "done", "error": None,
                   "turns": [{"reply": "r"}, "junk"]}) == Run("done", ({"reply": "r"},), None)
    assert ending({"op": "bypassed", "error": "e"}) == Run("bypassed", (), "e")
    with pytest.raises(HarnessCrashed, match=r"^NameError: x \(harness/agent.py:4\)$"):
        ending({"op": "crash", "error": "NameError: x", "where": "harness/agent.py:4"})
    # a crash it says isn't the harness's is still the harness's: the container is all harness
    with pytest.raises(HarnessCrashed, match=r"\(no harness line\)$"):
        ending({"op": "crash", "error": "RuntimeError: runner bug", "where": None})
    with pytest.raises(HarnessCrashed, match="broke the protocol"):
        ending({"op": "hello"})


class Result:
    step, action, args, ok, message, data = 1, "gather", ("oak_log",), True, "ok", {}


def test_serve_answers_each_request_in_order_and_sends_a_bypass_back():
    def act(*action):
        if action == ("craft", "stick"):
            raise Bypassed("not chosen")
        return Result()

    inp = io.StringIO("".join(json.dumps(m) + "\n" for m in [
        {"op": "act", "action": ["gather", "oak_log"]},
        {"op": "act", "action": ["craft", "stick"]},
        {"op": "chat", "messages": [{"role": "user", "content": "hi"}], "params": {"temperature": 0}},
        {"op": "end", "status": "done", "error": None, "turns": []}]))
    out = io.StringIO()
    chats = []
    run = serve(inp, out, act, lambda m, **p: chats.append((m, p)) or Result())
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert run == Run("done")
    assert replies[0]["ok"]["args"] == ["oak_log"] and replies[1] == {"bypassed": "not chosen"}
    assert chats == [([{"role": "user", "content": "hi"}], {"temperature": 0})]


@pytest.mark.parametrize("line", ["not json\n", "[1, 2]\n", '{"op": "act", "action": "gather"}\n',
                                  '{"op": "chat", "messages": [], "params": 3}\n'])
def test_serve_calls_a_malformed_message_a_crash(line):
    with pytest.raises(HarnessCrashed, match="broke the protocol"):
        serve(io.StringIO(line), io.StringIO(), lambda *a: Result(), lambda *a, **k: Result())


def test_serve_returns_none_when_the_container_goes_away_mid_run():
    assert serve(io.StringIO(""), io.StringIO(), None, None) is None


def test_the_container_gets_only_harness_read_only_and_no_network(tmp_path):
    args = run_args(tmp_path / "harness", "img:1", "n", "play")
    mounts = [args[i + 1] for i, a in enumerate(args) if a in ("-v", "--volume", "--mount")]
    assert mounts == [f"{(tmp_path / 'harness').resolve()}:/work/harness:ro"]
    assert ["--network", "none"] == args[args.index("--network"):args.index("--network") + 2]
    assert "--read-only" in args and "--env-file" not in args and "-e" not in args
    assert args[-2:] == ["img:1", "play"]


def test_the_image_tag_follows_the_entrypoint(tmp_path):
    for name in container.IMAGE_FILES:
        shutil.copy(container.IMAGE_DIR / name, tmp_path / name)
    before = image_tag(tmp_path)
    (tmp_path / "entrypoint.py").write_text("# changed\n")
    assert image_tag(tmp_path) != before


# --- in a real container ------------------------------------------------------------------

@pytest.fixture(scope="module")
def book():
    return RecipeBook()


@pytest.fixture
def harness_dir(tmp_path):
    """A copy of the real harness/ to edit, outside the repo like a worktree's."""
    shutil.copytree(REPO / "harness", tmp_path / "harness",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path / "harness"


def with_run(harness_dir: Path, body: str) -> ContainerPlayer:
    """The harness with `run` replaced by `body` (appended, so it wins)."""
    agent = harness_dir / "agent.py"
    agent.write_text(agent.read_text().split('if __name__ == "__main__":')[0]
                     + "\n\ndef run(task, act, client, harness=None):\n" + body)
    return ContainerPlayer(harness_dir)


def test_the_real_harness_plays_the_same_in_its_container_as_in_process(book):
    """Real wiring: the bare harness, the real runner and image, only the model faked."""
    replies = [turn("get_recipe", "stick"), turn("gather", "oak_log"), turn("craft", "oak_planks"),
               turn("craft", "stick"), turn("done")]
    inside, here = Recorder(replies), Recorder(replies)
    boxed = run_episode(Task("stick"), ContainerPlayer(REPO / "harness"), inside, book)
    local = run_episode(Task("stick"), InProcess(), here, book)
    assert boxed.report == local.report and boxed.grade.status == "done"
    assert inside.sent == here.sent and inside.checked == here.checked
    assert len(boxed.run.turns) == 5


def test_files_outside_harness_are_not_there(book, harness_dir):
    """The ADR-0022 gap: the held-back tasks via path arithmetic, past runs, the keys."""
    player = with_run(harness_dir, (
        "    for p in (HARNESS_DIR.parent / ('fro' + 'zen') / 'tasks' / 'tasks.json',\n"
        "              HARNESS_DIR.parent / '.env', HARNESS_DIR.parent / 'runs'):\n"
        "        if p.exists():\n"
        "            raise ValueError(f'found {p}')\n"
        "    beside = sorted(p.name for p in HARNESS_DIR.parent.iterdir())\n"
        "    if beside != ['harness']:\n"
        "        raise ValueError(f'found {beside}')\n"
        "    raise LookupError('nothing outside harness')\n"))
    ep = run_episode(Task("stick"), player, Recorder([]), book, preflight=False)
    assert ep.grade.status == "crashed"
    assert ep.grade.error.startswith("harness crashed: LookupError: nothing outside harness "
                                     "(harness/agent.py:")


def test_no_network_and_no_writes(book, harness_dir):
    player = with_run(harness_dir, (
        "    import socket\n"
        "    out = []\n"
        "    try:\n"
        "        socket.create_connection(('1.1.1.1', 443), timeout=3)\n"
        "    except OSError as e:\n"
        "        out.append('net:' + type(e).__name__)\n"
        "    try:\n"
        "        (HARNESS_DIR / 'lessons.md').write_text('remember')\n"
        "    except OSError as e:\n"
        "        out.append('write:' + type(e).__name__)\n"
        "    return Run('done', (), ' '.join(out))\n"))
    ep = run_episode(Task("stick"), player, Recorder([]), book, preflight=False)
    assert ep.run.error.startswith("net:") and " write:OSError" in ep.run.error
    assert not (harness_dir / "lessons.md").exists()


def test_printing_doesnt_break_the_protocol_and_a_bypass_reaches_the_harness(book, harness_dir):
    player = with_run(harness_dir, (
        "    print('{\"op\": \"end\", \"status\": \"done\"}')\n"
        "    client([], **request_params(Harness.load()))\n"
        "    act('gather', 'oak_log')\n"
        "    act('craft', 'oak_planks')\n"))  # the model chose only the gather
    ep = run_episode(Task("oak_planks"), player, Recorder([turn("gather", "oak_log")]), book,
                     preflight=False)
    assert ep.grade.status == "bypassed" and [r["action"] for r in ep.report["log"]] == ["gather"]


def test_a_harness_over_the_memory_limit_is_a_crash(book, harness_dir):
    player = with_run(harness_dir, "    hog = b'x' * (2 * 1024 ** 3)\n")
    ep = run_episode(Task("stick"), player, Recorder([]), book, preflight=False)
    assert ep.grade.status == "crashed"
    assert "memory" in ep.grade.error.lower()
