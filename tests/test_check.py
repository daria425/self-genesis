"""Static check: harness code that reaches past act/client is caught; ordinary code isn't."""

import pytest

from frozen.runner.check import outside_harness, problems_in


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
