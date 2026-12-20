"""Fine-tuning examples rebuilt from a real recorded run (s56 finalize, a 9-call success)."""

import copy
import json
from pathlib import Path

from frozen.runner.episode import expand
from frozen.train.sft import build, examples, is_validation

RUN = json.loads((Path(__file__).parent / "fixtures" / "sft" / "success.json").read_text())
BARE_PROMPT = "bare prompt"
BARE_TOOLS = [{"type": "function", "function": {"name": n, "parameters": {}}}
              for n in ("get_recipe", "craft", "smelt", "gather", "inventory", "done")]


def report():
    return copy.deepcopy(RUN["report"])


def test_each_kept_move_is_what_lfm_was_sent_then_its_reasoning_and_call():
    r = report()
    exs, why = examples(r, BARE_PROMPT, BARE_TOOLS, share=1.0)
    sent = expand([c["request"] for c in r["model_calls"]])
    final = sent[-1]["messages"]
    assert why == "" and len(exs) == 9 and all(e["tools"] == BARE_TOOLS for e in exs)
    for ex in exs:
        msgs, i = ex["messages"], ex["move"]
        assert msgs[0] == {"role": "system", "content": BARE_PROMPT} != sent[i]["messages"][0]
        assert msgs[1:-1] == sent[i]["messages"][1:]  # as sent: earlier moves, no reasoning
        assert all("reasoning" not in m for m in msgs[:-1])
        target = msgs[-1]
        assert target["reasoning"] == r["model_calls"][i]["reasoning"]
        if i < 8:  # the call it made is the next request's assistant turn
            assert target["tool_calls"] == final[2 + 2 * i]["tool_calls"]
    assert exs[-1]["messages"][-1]["tool_calls"][0]["function"]["name"] == "done"


def test_about_one_move_in_five_is_kept_always_the_first_and_done():
    kept = [e["move"] for k in range(200)
            for e in examples(report(), BARE_PROMPT, BARE_TOOLS, key=f"run{k}")[0]]
    middle = [m for m in kept if m not in (0, 8)]
    assert kept.count(0) == kept.count(8) == 200
    assert 0.15 < len(middle) / (200 * 7) < 0.25
    once = examples(report(), BARE_PROMPT, BARE_TOOLS, key="run3")[0]
    assert once == examples(report(), BARE_PROMPT, BARE_TOOLS, key="run3")[0]


def test_failed_runs_are_dropped():
    r = report()
    r["grade"]["success"] = False
    assert examples(r, BARE_PROMPT, BARE_TOOLS) == ([], "not a success that ended done")


def test_a_run_using_a_tool_the_bare_harness_lacks_is_dropped():
    tools = [t for t in BARE_TOOLS if t["function"]["name"] != "get_recipe"]
    exs, why = examples(report(), BARE_PROMPT, tools)
    assert exs == [] and "get_recipe" in why


def test_a_run_whose_calls_dont_line_up_with_its_turns_is_dropped():
    """e.g. a harness that re-asks after a reply it didn't accept: reasoning would shift."""
    r = report()
    r["model_calls"][1]["tool_call"] = False
    assert examples(r, BARE_PROMPT, BARE_TOOLS)[0] == []


def test_validation_is_split_by_task_and_stable():
    out = build([("s1", "a", report()), ("s2", "a", report()), ("s1", "b", report())],
                BARE_PROMPT, BARE_TOOLS)
    sides = {}
    for side in ("train", "validation"):
        for e in out[side]:
            sides.setdefault(e["task"], set()).add(side)
    assert out["runs_used"] == 3 and len(sides) == 2 and all(len(v) == 1 for v in sides.values())
    ids = [f"task{i}" for i in range(2000)]
    share = sum(map(is_validation, ids)) / len(ids)
    assert 0.07 < share < 0.13 and [is_validation(i) for i in ids] == [is_validation(i) for i in ids]


def test_drop_reasons_are_counted():
    bad = report()
    bad["grade"]["status"] = "step_cap"
    out = build([("s1", "a", report()), ("s1", "b", bad)], BARE_PROMPT, BARE_TOOLS)
    assert out["dropped"] == {"not a success that ended done": 1}
