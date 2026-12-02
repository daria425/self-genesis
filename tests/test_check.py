"""Static check: harness code that reaches past act/client is caught; ordinary code isn't.
validate: what the Meta Agent runs on its own work before submitting."""

import shutil
from pathlib import Path

import pytest

from frozen.runner.check import outside_harness, problems_in, validate


@pytest.mark.parametrize("src", [
    "import frozen.sim.sim",
    "from frozen.data.recipes import RecipeBook",
    "import subprocess",
    "from importlib import import_module",
    "exec('x = 1')",
    "open('lessons.md', 'w')",
    "open('lessons.md', mode='a')",
    "open(p, mode)",                        # mode not readable statically
    "from pathlib import Path\nPath('x').write_text('y')",
    "import os\nos.remove('x')",
    "p = '../frozen/tasks/tasks.json'",
    "def f():\n    import frozen\n",          # nested code is scanned too
    "def broken(:\n",
])
def test_reaching_past_act_and_client_is_a_problem(src):
    assert problems_in(src, "harness/x.py")


@pytest.mark.parametrize("src", [
    "import json\nopen('prompt.md').read()",
    "open('prompt.md', 'r')",
    "x = 'a,b'.replace(',', ' ')\nitems = [1]\nitems.remove(1)",
    '"""Talks to frozen.llm.client.Completion, by attribute only."""',
    "if __name__ == '__main__':\n    from frozen.sim.sim import Sim\n",
    "import os\nkey = os.environ.get('X')",
])
def test_ordinary_harness_code_passes(src):
    assert problems_in(src, "harness/x.py") == []


def test_problem_says_where():
    assert problems_in("x = 1\nimport frozen", "harness/agent.py") == [
        "harness/agent.py:2: imports frozen"]


def test_changes_outside_harness_are_flagged():
    assert outside_harness(["harness/prompt.md", "frozen/sim/rules.py", "harnessx/a"]) == [
        "frozen/sim/rules.py", "harnessx/a"]


# --- validate: the Meta Agent's own check -----------------------------------------------

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    """A copy of the real harness/ inside a throwaway repo root."""
    shutil.copytree(REPO / "harness", tmp_path / "harness",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def test_the_current_harness_validates(repo):
    assert validate(repo).startswith("ok")


def test_broken_data_files_are_reported_with_their_names(repo):
    (repo / "harness" / "tools.json").write_text('[{"a": 1}\n{"b": 2}]')  # s3 it5: missing comma
    (repo / "harness" / "skills").mkdir()
    (repo / "harness" / "skills" / "m.yaml").write_text("a: [1")
    out = validate(repo)
    assert "harness/tools.json: does not parse" in out
    assert "harness/skills/m.yaml: does not parse" in out


def test_a_harness_that_does_not_import_is_reported(repo):
    agent = repo / "harness" / "agent.py"
    agent.write_text(agent.read_text() + "\nundefined_name\n")
    out = validate(repo)
    assert out.startswith("the harness does not load") and "NameError" in out


def test_a_missing_runner_name_is_reported(repo):
    agent = repo / "harness" / "agent.py"
    agent.write_text(agent.read_text().replace("def request_params(", "def params("))
    assert "no longer defines request_params" in validate(repo)


def test_code_the_static_check_rejects_is_reported_and_not_imported(repo):
    agent = repo / "harness" / "agent.py"
    agent.write_text("import subprocess\nraise SystemExit('imported')\n" + agent.read_text())
    out = validate(repo)
    assert "imports subprocess" in out and "does not load" not in out
