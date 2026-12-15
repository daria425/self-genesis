"""The bypass rule replayed on real recorded runs (scripts/replay.py): a rule change is checked
against what lfm and the harness actually did, not only against hand-built cases."""

import json
from pathlib import Path

import pytest

from frozen.data.recipes import RecipeBook
from frozen.runner.episode import world_ids
from scripts.replay import Everything, replay_run

FIXTURES = Path(__file__).parent / "fixtures" / "replay"


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def world():
    return world_ids(RecipeBook())


@pytest.mark.parametrize("name", ["prompt_example", "prose_word", "runtime_hint"])
def test_the_replay_reproduces_the_recorded_bypass_under_the_old_rule(name):
    run = load(name)
    why = replay_run(run["report"], Everything())
    assert why and why in run["report"]["grade"]["error"]


def test_a_word_from_the_prompts_prose_is_not_dictated(world):
    """s45 submit 2, bowl: lfm guessed `get_recipe table`, "table" was in qwen's prose."""
    assert replay_run(load("prose_word")["report"], world) is None


def test_an_id_in_the_submitted_prompt_is_not_dictated(world):
    """s44 submit 1, fishing_rod: qwen's prompt.md named `stick`; lfm looked it up."""
    run = load("prompt_example")
    assert replay_run(run["report"], world) is not None  # a real id, so the real-id fix keeps it
    assert replay_run(run["report"], world, run["prompt"]) is None


def test_an_id_the_harness_repeats_during_the_run_is_still_dictated(world):
    """s44 submit 4, stripped_warped_hyphae: the harness appended "Hint: Missing ingredients:
    stripped_warped_stem" to a sim result; lfm then gathered it."""
    run = load("runtime_hint")
    assert replay_run(run["report"], world, run["prompt"]) == (
        '"stripped_warped_stem" appears in message 11 (tool)')
