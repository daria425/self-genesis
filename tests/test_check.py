"""Static check: harness code that reaches past act/client is caught; ordinary code isn't.
validate: what the Meta Agent runs on its own work before submitting."""

import shutil
from pathlib import Path

import pytest

from frozen.runner.check import (TEST_SHOWN, names_in, outside_harness, problems_in, pytest_report,
                                 run_tests, training_names, validate)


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
    # introspection that could reach the sim behind `act` (ADR-0021)
    "sim = act.__closure__[0].cell_contents",
    "f = getattr\nf(act, 'x')",
    "vars(act)",
    "import sys\nsys._getframe()",
    "from inspect import getclosurevars",
    "'{0.__self__}'.format(act)",
    "import operator\noperator.attrgetter('__self__')(act)",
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
    "class Plan(list):\n    def __init__(self):\n        super().__init__()",
])
def test_ordinary_harness_code_passes(src):
    assert problems_in(src, "harness/x.py") == []


def test_problem_says_where():
    assert problems_in("x = 1\nimport frozen", "harness/agent.py") == [
        "harness/agent.py:2: imports frozen"]


def test_names_in_finds_whole_training_names_per_line():
    names = frozenset({"torch", "lead"})
    text = "Light a torch first.\nRedstone_torch is fine, so is leader.\nTORCH or lead"
    assert names_in(text, "harness/prompt.md", names) == [
        "harness/prompt.md:1: names the training item torch",
        "harness/prompt.md:3: names the training item lead",
        "harness/prompt.md:3: names the training item torch"]


def test_training_names_are_the_train_targets_without_general_items():
    names = training_names()
    assert "glowstone" in names and "arrow" not in names  # arrow is held back
    assert not any(n.endswith("_pickaxe") or n in ("crafting_table", "furnace") for n in names)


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


def test_a_lessons_file_naming_a_training_item_fails_validate(repo):
    (repo / "harness" / "lessons.md").write_text("For glowstone, gather glowstone_dust first.\n")
    assert validate(repo) == "harness/lessons.md:1: names the training item glowstone"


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


# --- run_tests: pytest on the Meta Agent's own tests ------------------------------------

TRIM = """
def trim(messages):
    pairs = [(messages[i], messages[i + 1]) for i in range(2, len(messages) - 1, 2)]
    out = messages[:2]
    out.extend(pairs[-4:])  # s18 submit 2: adds the tuples, not the messages
    return out
"""

TRIM_TEST = """
from harness.trim import trim

def test_trim_keeps_only_messages():
    history = [{"role": "system"}, {"role": "user"}] + [{"role": "x"}] * 12
    assert all(isinstance(m, dict) for m in trim(history))
"""


def test_run_tests_reports_a_failing_test_of_a_harness_helper(repo):
    (repo / "harness" / "trim.py").write_text(TRIM)
    (repo / "harness" / "test_trim.py").write_text(TRIM_TEST)
    out = run_tests(repo)
    assert out.startswith("tests failed") and "test_trim_keeps_only_messages" in out
    (repo / "harness" / "trim.py").write_text(TRIM.replace(
        "out.extend(pairs[-4:])", "out.extend(m for p in pairs[-4:] for m in p)"))
    assert run_tests(repo).startswith("ok: all tests pass")
    assert not (repo / ".pytest_cache").exists()


def test_run_tests_collects_only_harness(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_ours.py").write_text("def test_ours():\n    assert False\n")
    assert run_tests(repo).startswith("no tests found")


def test_run_tests_does_not_run_code_the_static_check_rejects(repo):
    (repo / "harness" / "test_peek.py").write_text("import frozen.sim\ndef test_x():\n    pass\n")
    out = run_tests(repo)
    assert out.startswith("not run") and "imports frozen.sim" in out


def test_pytest_report_keeps_the_end_of_long_output():
    out = pytest_report(1, "x" * (TEST_SHOWN + 50) + "1 failed")
    assert out.startswith("tests failed\n…") and out.endswith("1 failed")
    assert len(out) < TEST_SHOWN + 30
