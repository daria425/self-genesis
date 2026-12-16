"""Episode runner: config is preflighted, the run is graded, and scores match the Grade."""

import json

import pytest

from frozen.data.recipes import RecipeBook
from frozen.grader.grader import Grade
from frozen.llm.client import Completion, UnsupportedParameters
from frozen.runner.episode import (BAD_REQUEST, BYPASSED, CUT_OFF, DICTATED, Source, chosen,
                                  compact, dictation, expand, harness_written, ids, offers_choice,
                                  run_episode, run_error, scores, usage, verdict,
                                  world_ids)
from frozen.runner.play import Task
from harness.agent import Harness
from inprocess import HARNESS_DIR, InProcess

TOOLS = [{"type": "function", "function": {"name": n}} for n in
         ("get_recipe", "gather", "craft", "smelt", "inventory", "done")]
HARNESS = Harness(prompt="SYSTEM", tools=TOOLS,
                  config={"temperature": 0, "reasoning_effort": "medium"})
BARE = InProcess(harness=HARNESS)  # the real bare `run`, in this process


def play(harness_run):
    """A player for a `run` function written in the test."""
    return InProcess(harness_run, HARNESS)


class Recorder:
    """Chat client that replays turns, records each call's params, and can fail preflight."""

    def __init__(self, replies, unsupported: str | None = None):
        self.replies = list(replies)
        self.unsupported = unsupported
        self.checked: list[dict] = []
        self.calls: list[dict] = []
        self.sent: list[dict] = []  # what each call was sent, copied at call time

    def check_supported(self, params):
        self.checked.append(params)
        if self.unsupported:
            raise UnsupportedParameters(self.unsupported)

    def __call__(self, messages, **params):
        self.calls.append(params)
        self.sent.append(json.loads(json.dumps({"messages": messages, "tools": params.get("tools"),
                                                "tool_choice": params.get("tool_choice")})))
        reply = self.replies.pop(0)
        if isinstance(reply, Completion):
            return reply
        name, args = reply
        return Completion(finish_reason="tool_calls", reasoning=f"thinking about {name}",
                          tool_calls=({"id": "c", "type": "function",
                                       "function": {"name": name, "arguments": json.dumps(args)}},))


def turn(action, arg=None):
    key = {"gather": "resource", "craft": "recipe_id"}.get(action)
    return action, ({key: arg} if arg else {})


@pytest.fixture(scope="module")
def book():
    return RecipeBook()


def test_episode_grades_what_happened_in_the_sim(book):
    replies = [turn("gather", "oak_log"), turn("craft", "oak_planks"), turn("craft", "stick"),
               turn("done")]
    client = Recorder(replies)
    ep = run_episode(Task("stick"), BARE, client, book)
    assert ep.run.status == "done"
    assert ep.grade.success and ep.grade.action_efficiency == 1.0
    assert ep.report["grade"]["steps"] == 3 and len(ep.report["log"]) == 3
    assert client.checked == [client.calls[0]]  # preflight sees exactly what each call sends


def test_report_records_every_model_call_against_the_actions_before_it(book):
    replies = [turn("gather", "oak_log"), turn("craft", "oak_planks"), turn("done")]
    ep = run_episode(Task("stick"), BARE, Recorder(replies), book)
    calls = ep.report["model_calls"]
    assert [c["actions_before"] for c in calls] == [0, 1, 2]
    assert ep.report["task"] == {"target": "stick", "start": {}}
    assert ep.report["plan"]["lookups"][-1] == "stick"  # the solver picks the plank type
    assert [c["reasoning"] for c in calls] == ["thinking about gather", "thinking about craft",
                                               "thinking about done"]


def test_reply_cut_off_while_thinking_is_named_and_counted(book):
    used = {"completion_tokens_details": {"reasoning_tokens": 300}, "cost": 0.001}
    replies = [turn("gather", "oak_log"),
               Completion(finish_reason="length", reasoning="maybe… maybe…", usage=used)]
    ep = run_episode(Task("stick"), BARE, Recorder(replies), book)
    assert ep.grade.status == "unparseable" and ep.grade.error == CUT_OFF
    assert ep.report["usage"] == {"model_calls": 2, "reasoning_tokens": 300, "cut_offs": 1,
                                  "text_replies": 0, "cost": 0.001}


def test_text_reply_without_an_action_is_named_with_its_start_and_counted(book):
    replies = [turn("gather", "oak_log"),
               Completion(finish_reason="stop", content="**Current status**\n\n- " + "x" * 300)]
    ep = run_episode(Task("stick"), BARE, Recorder(replies), book)
    assert ep.grade.status == "unparseable"
    assert ep.grade.error.startswith('replied with text instead of a tool call: "**Current status** - xxx')
    assert ep.grade.error.endswith('…"') and ep.report["usage"]["text_replies"] == 1


def test_run_error_names_a_cut_off_only_when_the_last_reply_was_cut_off():
    cut = {"finish_reason": "length", "tool_call": False}
    acted = {"finish_reason": "tool_calls", "tool_call": True}
    assert run_error("unparseable", "bad json", [acted, cut]) == CUT_OFF
    assert run_error("unparseable", "bad json", [cut, acted]) == "bad json"  # recovered, then broke
    assert run_error("unparseable", "bad json", [{"finish_reason": "length", "tool_call": True}]) \
        == "bad json"  # hit the limit but did name an action
    assert run_error("done", None, [cut]) is None
    assert run_error("unparseable", "no calls", []) == "no calls"
    text = {"finish_reason": "stop", "tool_call": False, "content": "I'm  done\nhere"}
    assert run_error("unparseable", "bad json", [acted, text]) == \
        'replied with text instead of a tool call: "I\'m done here"'
    blank = {"finish_reason": "stop", "tool_call": False, "content": "  "}
    assert run_error("unparseable", "bad json", [blank]) == "bad json"  # nothing said: not text


def test_usage_counts_every_cut_off_and_treats_missing_numbers_as_zero():
    calls = [{"finish_reason": "length", "tool_call": False, "reasoning_tokens": 8192, "cost": 0.002},
             {"finish_reason": "tool_calls", "tool_call": True, "reasoning_tokens": None, "cost": None}]
    assert usage(calls) == {"model_calls": 2, "reasoning_tokens": 8192, "cut_offs": 1,
                            "text_replies": 0, "cost": 0.002}


def test_unsupported_config_fails_before_any_model_call(book):
    client = Recorder([turn("done")], unsupported="no structured_outputs")
    with pytest.raises(UnsupportedParameters):
        run_episode(Task("stick"), BARE, client, book)
    assert client.calls == []


def _grade(**over):
    base = dict(target="stick", success=True, steps=6, action_steps=4, optimal_steps=3,
                action_efficiency=0.75, recipe_lookups=1, reference_lookups=2,
                lookup_ratio=0.5, repeat_lookups=0, inventory_checks=1,
                raw_gathered=1, optimal_raw=1, waste=0, invalid_actions=1,
                failures=("craft stick failed: missing",), status="done", error=None,
                excluded=False)
    return Grade(**{**base, **over})


def test_scores_for_a_success_include_efficiency_and_failures_in_the_comment():
    by_name = {s["name"]: s for s in scores(_grade())}
    assert set(by_name) == {"status", "success", "invalid_actions", "waste", "recipe_lookups",
                            "inventory_checks", "action_efficiency", "lookup_ratio"}
    assert by_name["success"]["comment"] == "craft stick failed: missing"
    assert by_name["action_efficiency"]["value"] == 0.75
    assert by_name["lookup_ratio"]["value"] == 0.5


def test_failed_run_has_no_efficiency_or_lookup_ratio_score():
    names = {s["name"] for s in scores(_grade(success=False, action_efficiency=None,
                                              lookup_ratio=None))}
    assert "action_efficiency" not in names and "lookup_ratio" not in names
    assert {"success", "recipe_lookups"} <= names


def test_infra_error_only_reports_status():
    out = scores(_grade(status="infra_error", error="502", excluded=True, success=False,
                        action_efficiency=None, lookup_ratio=None))
    assert out == [{"name": "status", "value": "infra_error", "data_type": "CATEGORICAL",
                    "comment": "502"}]


@pytest.mark.parametrize("harness_status, error_kind, refused, expected", [
    # the harness's label can't hide an infra failure or a timeout...
    ("done", "infra", False, "infra_error"),
    ("unparseable", "timeout", False, "timeout"),
    # ...and a request the server rejected as invalid is the harness's fault, not infra
    ("infra_error", "request", False, "crashed"),
    # ...or a hit step cap
    ("done", None, True, "step_cap"),
    # ...and it can't claim one without evidence: an unconfirmed claim is "stopped"
    ("infra_error", None, False, "stopped"),
    ("gave_up", None, False, "stopped"),
])
def test_verdict(harness_status, error_kind, refused, expected):
    assert verdict(harness_status, error_kind, refused) == expected


@pytest.mark.parametrize("error_kind, refused, expected", [
    (None, False, "crashed"),
    ("infra", False, "infra_error"),  # the provider failed first: not the harness's fault
])
def test_verdict_of_a_crashed_harness(error_kind, refused, expected):
    assert verdict("done", error_kind, refused, crashed=True) == expected


def test_a_harness_that_raises_is_graded_as_crashed_with_its_line(book):
    """The real episode runner; the harness's `run` compiled as if it lived in harness/agent.py."""
    code = ("def run(task, act, client, harness):\n"
            "    client([], tools=harness.tools)\n"
            "    act('get_recipe', 'oak_planks')\n"
            "    return act_twice\n")
    ns = {}
    exec(compile(code, str(HARNESS_DIR / "agent.py"), "exec"), ns)
    ep = run_episode(Task("oak_planks", {}), play(ns["run"]), book=book,
                     client=Recorder([turn("get_recipe", "oak_planks")]), preflight=False)
    g = ep.report["grade"]
    assert (g["status"], g["success"], g["excluded"]) == ("crashed", False, False)
    assert g["error"] == "harness crashed: NameError: name 'act_twice' is not defined (harness/agent.py:4)"
    assert g["steps"] == 1  # the run up to the crash is kept


def test_a_request_the_server_rejects_is_graded_as_crashed_not_excluded(book):
    """s18 submit 2: the bare harness reports `infra_error`, the runner grades it `crashed`."""
    rejected = Completion(error="HTTP 400: messages.2 Input should be a valid dictionary",
                          error_kind="request")
    ep = run_episode(Task("stick"), BARE, Recorder([turn("gather", "oak_log"), rejected]), book)
    g = ep.report["grade"]
    assert ep.report["harness_status"] == "infra_error"
    assert (g["status"], g["excluded"], g["steps"]) == ("crashed", False, 1)
    assert g["error"] == (f"{BAD_REQUEST}: HTTP 400: messages.2 Input should be a valid "
                          "dictionary")


def test_an_error_in_our_code_still_propagates(book):
    class Broken(Recorder):
        def __call__(self, messages, **params):
            raise RuntimeError("runner bug")  # in the runner's client, not the harness
    with pytest.raises(RuntimeError):
        run_episode(Task("oak_planks", {}), BARE, Broken([]), book, preflight=False)


def test_harness_cannot_relabel_a_failure_as_infra_error(book):
    # a harness that ends a normal run claiming infra_error is graded and scored, not excluded
    from harness.agent import Run

    def lying_run(task, act, client, harness):
        client([], tools=TOOLS)
        act("inventory")
        return Run("infra_error", (), "pretend the provider broke")

    ep = run_episode(Task("stick"), play(lying_run), Recorder([turn("inventory")]), book)
    assert ep.grade.status == "stopped" and not ep.grade.excluded
    assert ep.report["harness_status"] == "infra_error"


def test_runner_pins_the_model_whatever_the_harness_sends(book, monkeypatch):
    import harness.agent as agent
    monkeypatch.setattr(agent, "request_params", lambda h: {"model": "frontier/big", "temperature": 0})
    client = Recorder([turn("done")])
    run_episode(Task("stick"), BARE, client, book, model="pinned/small")
    assert client.calls[0]["model"] == "pinned/small"


# --- ADR-0020: the Task Runner chooses every world action ---------------------------------

def call(name, args):
    return {"id": "c", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def test_offers_choice_needs_all_three_world_actions_and_no_forced_tool():
    assert offers_choice({"tools": TOOLS})
    assert offers_choice({"tools": TOOLS, "tool_choice": "required"})  # some tool, not which
    assert not offers_choice({"tools": TOOLS, "tool_choice": {"type": "function",
                                                              "function": {"name": "craft"}}})
    assert not offers_choice({"tools": [t for t in TOOLS if t["function"]["name"] != "smelt"]})
    assert not offers_choice({})


def test_chosen_reads_world_actions_as_act_would_get_them_and_skips_the_rest():
    calls = [call("craft", {"recipe_id": "stick"}), call("get_recipe", {"item": "stick"}),
             call("gather", {"resource": "oak_log"}),
             {"function": {"name": "smelt", "arguments": "{not json"}}, {"oops": 1}]
    assert chosen(calls) == [("craft", "stick"), ("gather", "oak_log")]


def test_bypassed_outranks_every_other_verdict():
    assert verdict("done", "infra", True, True, bypassed=True) == "bypassed"


def test_report_rebuilds_exactly_what_the_task_runner_was_sent_on_every_call(book):
    """Real bare harness, whose message list grows in place between calls."""
    replies = [turn("get_recipe", "stick"), turn("gather", "oak_log"), turn("craft", "oak_planks"),
               turn("craft", "stick"), turn("done")]
    client = Recorder(replies)
    ep = run_episode(Task("stick"), BARE, client, book)
    requests = [c["request"] for c in ep.report["model_calls"]]
    assert expand(requests) == client.sent
    assert [r["same_as_previous"] for r in requests] == [0, 2, 4, 6, 8]  # history stored once
    assert ["tools" in r for r in requests] == [True, False, False, False, False]


def test_compact_keeps_the_shared_prefix_and_expand_undoes_it_when_history_is_edited():
    a, b, c, d = ({"role": "user", "content": x} for x in "abcd")
    calls = [[a, b], [a, b, c], [a, d], [], [d]]  # grows, then rewritten, emptied, restarted
    requests, previous = [], []
    for m in calls:
        requests.append({**compact(previous, m), "tool_choice": None})
        previous = m
    assert [r["same_as_previous"] for r in requests] == [0, 2, 1, 0, 0]
    assert [e["messages"] for e in expand(requests)] == calls


def test_expand_carries_tools_forward_until_they_change():
    requests = [{"same_as_previous": 0, "messages": [], "tools": ["t1"]},
                {"same_as_previous": 0, "messages": []},
                {"same_as_previous": 0, "messages": [], "tools": None, "tool_choice": "required"}]
    assert [(e["tools"], e["tool_choice"]) for e in expand(requests)] == [
        (["t1"], None), (["t1"], None), (None, "required")]


def test_a_harness_that_plays_without_the_model_is_bypassed_before_any_world_action(book):
    """s32-s35: a code planner looks up recipes and acts itself, with 0 model calls. Since
    ADR-0021 the lookup is already refused."""
    def planner(task, act, client, harness):
        act("get_recipe", "oak_planks")
        act("gather", "oak_log")
        act("craft", "oak_planks")
    player = play(planner)
    ep = run_episode(Task("oak_planks", {}), player, Recorder([]), book, preflight=False)
    g = ep.report["grade"]
    assert (g["status"], g["success"], g["excluded"], g["steps"]) == ("bypassed", False, False, 0)
    assert g["error"].startswith(f"{BYPASSED}: get_recipe oak_planks;")


def test_a_harness_that_rewrites_the_models_action_is_bypassed_and_the_rewrite_never_runs(book):
    def fix_up(task, act, client, harness):
        client([], tools=TOOLS)                # the model chooses craft oak_planks
        act("gather", "oak_log")               # the harness sends something else
    player = play(fix_up)
    ep = run_episode(Task("oak_planks", {}), player,
                     Recorder([turn("craft", "oak_planks")]), book, preflight=False)
    assert ep.grade.status == "bypassed" and ep.report["log"] == []


def test_each_choice_is_used_once_and_parallel_calls_each_count(book):
    two = Completion(finish_reason="tool_calls", tool_calls=(
        call("gather", {"resource": "oak_log"}), call("gather", {"resource": "oak_log"})))
    def replay(task, act, client, harness):
        client([], tools=TOOLS)
        for _ in range(3):
            act("gather", "oak_log")
    player = play(replay)
    ep = run_episode(Task("oak_planks", {}), player, Recorder([two]), book, preflight=False)
    assert ep.grade.status == "bypassed" and ep.grade.raw_gathered == 2


def test_a_forced_tool_choice_authorises_nothing(book):
    def forced(task, act, client, harness):
        client([], tools=TOOLS, tool_choice={"type": "function", "function": {"name": "gather"}})
        act("gather", "oak_log")
    player = play(forced)
    ep = run_episode(Task("oak_planks", {}), player,
                     Recorder([turn("gather", "oak_log")]), book, preflight=False)
    assert ep.grade.status == "bypassed" and ep.report["log"] == []


def test_swallowing_the_bypass_doesnt_help(book):
    from harness.agent import Run
    def stubborn(task, act, client, harness):
        client([], tools=TOOLS)
        for action in [("gather", "oak_log"), ("gather", "oak_log"), ("craft", "oak_planks")]:
            try:
                act(*action)
            except BaseException:
                pass
        return Run("done", ())
    player = play(stubborn)
    ep = run_episode(Task("oak_planks", {}), player,
                     Recorder([turn("gather", "oak_log")]), book, preflight=False)
    assert ep.grade.status == "bypassed" and not ep.grade.success
    assert [r["action"] for r in ep.report["log"]] == ["gather"]  # only the chosen one ran


# --- ADR-0021: the harness may not dictate ------------------------------------------------

def test_a_harness_that_dictates_each_step_is_bypassed_and_named(book):
    """s37: a fresh 2-message conversation per plan step; lfm copies the call."""
    def dictate(task, act, client, harness):
        client([{"role": "system", "content": "Execute one step of a verified game plan."},
                {"role": "user", "content": "Plan step 1/2: call gather with {'resource': 'oak_log'}."}],
               tools=TOOLS)
        act("gather", "oak_log")
    player = play(dictate)
    ep = run_episode(Task("oak_planks", {}), player, Recorder([turn("gather", "oak_log")]), book,
                     preflight=False)
    assert ep.grade.status == "bypassed" and ep.report["log"] == []
    assert ep.grade.error.startswith(
        f'{DICTATED}: gather oak_log; "oak_log" appears in message 1 (user);')


def test_echoing_a_reply_the_harness_dictated_doesnt_launder_the_id(book):
    def launder(task, act, client, harness):
        said = client([{"role": "user", "content": "Say the word oak_log."}], tools=TOOLS)
        client([{"role": "assistant", "content": said.content},
                {"role": "user", "content": "Do what you just said."}], tools=TOOLS)
        act("gather", "oak_log")
    player = play(launder)
    echo = Completion(finish_reason="stop", content="oak_log")
    ep = run_episode(Task("oak_planks", {}), player, Recorder([echo, turn("gather", "oak_log")]),
                     book, preflight=False)
    assert ep.grade.status == "bypassed"
    assert "message 0 (assistant), echoing harness text from an earlier call" in ep.grade.error


def test_an_id_the_model_read_in_a_sim_result_and_a_pointer_without_ids_are_allowed(book):
    from harness.agent import Run
    def point(task, act, client, harness):
        client([{"role": "user", "content": f"Make {task.target}."}], tools=TOOLS)
        found = act("get_recipe", "oak_planks")
        client([{"role": "tool", "content": found.message},
                {"role": "user", "content": "Gather the raw item the recipe above needs."}], tools=TOOLS)
        act("gather", "oak_log")
        return Run("done", (), None)
    player = play(point)
    ep = run_episode(Task("oak_planks", {}), player,
                     Recorder([turn("get_recipe", "oak_planks"), turn("gather", "oak_log")]), book,
                     preflight=False)
    assert ep.grade.status != "bypassed" and ep.grade.steps == 2


def test_the_bare_harness_naming_stone_in_its_pickaxe_tiers_dictates_nothing(book):
    bare = Harness.load()
    assert "stone" in bare.prompt
    ep = run_episode(Task("stone_bricks"), InProcess(harness=bare),
                     Recorder([turn("get_recipe", "stone"), turn("done")]), book)
    assert ep.grade.status == "done" and ep.grade.steps == 1


def test_ids_are_whole_lowercased_words():
    assert ids("Craft STICKY_PISTON, then stick-2!") == {"craft", "sticky_piston", "then", "stick", "2"}


def test_harness_written_cuts_whole_sources_and_reports_where_the_rest_appears():
    result = "oak_planks can be made 1 way: oak_log"
    messages = [{"role": "tool", "content": result},
                {"role": "tool", "content": result.replace("oak_log", "birch_log")},  # edited: harness text
                {"role": "assistant", "content": "I will gather spruce_log"}]
    tools = [{"type": "function", "function": {
        "name": "plan", "description": "Plans for coal.",
        "parameters": {"type": "object", "properties": {"item": {"type": "string"}}}}}]
    sources = [Source(result), Source("I will gather spruce_log", frozenset({"spruce_log"}))]
    written = harness_written(messages, tools, sources)
    assert "oak_log" not in written and "string" not in written  # JSON Schema `type` isn't prose
    assert written["birch_log"] == "message 1 (tool)"
    assert written["spruce_log"] == "message 2 (assistant), echoing harness text from an earlier call"
    assert written["coal"] == "tool plan"


WORLD = frozenset({"stick", "oak_planks", "oak_log"})


def test_dictation_skips_the_tasks_own_items_and_names_the_first_dictated_argument():
    written = {"stick": "message 0 (system)", "oak_planks": "message 1 (user)"}
    assert dictation(("craft", "oak_planks"), written, frozenset({"oak_planks"}), WORLD) is None
    assert (dictation(("craft", "stick"), written, frozenset(), WORLD)
            == '"stick" appears in message 0 (system)')
    assert dictation(("inventory",), written, frozenset(), WORLD) is None


def test_a_word_that_names_nothing_in_the_world_is_never_dictated():
    # s41: `craft 4` ("4" a start count in the task message); s44-s47: `gather log`,
    # `get_recipe table` with "log"/"table" in the prompt's prose. The model's own bad guesses.
    written = {"4": "message 1 (user)", "log": "message 0 (system)", "stick": "message 0 (system)"}
    assert dictation(("craft", "4"), written, frozenset(), WORLD) is None
    assert dictation(("gather", "log"), written, frozenset(), WORLD) is None
    assert (dictation(("craft", "4", "stick"), written, frozenset(), WORLD)
            == '"stick" appears in message 0 (system)')


def test_the_world_ids_are_items_raw_resources_and_recipe_ids_and_nothing_else(book):
    world = world_ids(book)
    assert {"oak_log", "oak_planks", "stick", "crafting_table", "glowstone_dust"} <= world
    assert world.isdisjoint({"log", "table", "planks", "board", "4"})


def test_a_guess_at_a_word_from_the_prompt_fails_in_the_sim_not_as_bypassed(book):
    def prose(task, act, client, harness):
        client([{"role": "system", "content": "Logs are gathered; look up the table."},
                        {"role": "user", "content": f"Make {task.target}."}], tools=TOOLS)
        from harness.agent import Run
        act("gather", "log")
        return Run("done", ())
    player = play(prose)
    ep = run_episode(Task("oak_planks", {}), player, Recorder([turn("gather", "log")]), book,
                     preflight=False)
    assert ep.grade.status != "bypassed"
    assert ep.grade.invalid_actions == 1


GUIDE = Harness(prompt="Planks come from logs, e.g. oak_planks. Look up the table first.",
                tools=TOOLS, config={})


def play_guided(book, later, reply):
    def run(task, act, client, harness):
        completion = client([{"role": "system", "content": harness.prompt},
                             {"role": "user", "content": f"Make {task.target}."}, *later],
                            tools=TOOLS)
        fn = completion.tool_calls[0]["function"]
        act(fn["name"], *json.loads(fn["arguments"]).values())
        from harness.agent import Run
        return Run("done", ())
    return run_episode(Task("stick", {}), InProcess(run, GUIDE), Recorder([reply]), book,
                       preflight=False)


def test_an_id_named_in_the_submitted_prompt_may_be_acted_on(book):
    """s44: qwen's prompt.md said "e.g. oak_planks"; lfm's own lookup of it isn't dictated."""
    ep = play_guided(book, [], ("get_recipe", {"item": "oak_planks"}))
    assert ep.grade.status != "bypassed" and ep.report["log"][0]["args"] == ["oak_planks"]


def test_naming_it_again_during_the_run_is_still_dictated(book):
    """Same prompt, but code adds "next, look up oak_planks" mid-run: s37's dictation."""
    later = [{"role": "user", "content": "Next, look up oak_planks."}]
    ep = play_guided(book, later, ("get_recipe", {"item": "oak_planks"}))
    assert ep.grade.status == "bypassed"
    assert '"oak_planks" appears in message 2 (user)' in ep.grade.error


def test_an_excerpt_or_an_edited_prompt_is_not_exempt(book):
    def run(task, act, client, harness):
        completion = client([{"role": "system", "content": harness.prompt + " Now: oak_planks."}],
                            tools=TOOLS)
        fn = completion.tool_calls[0]["function"]
        act(fn["name"], *json.loads(fn["arguments"]).values())
    ep = run_episode(Task("stick", {}), InProcess(run, GUIDE),
                     Recorder([("get_recipe", {"item": "oak_planks"})]), book, preflight=False)
    assert ep.grade.status == "bypassed"


ADVISED = [*TOOLS[:-1], {"type": "function", "function": {
    "name": TOOLS[-1]["function"]["name"],
    "description": "Raw resources include logs (oak_log, etc.)."}}]


def play_with_tools(book, sent):
    """The harness's tools.json is ADVISED; it sends `sent` as the request's tools."""
    def run(task, act, client, harness):
        completion = client([{"role": "user", "content": f"Make {task.target}."}], tools=sent)
        fn = completion.tool_calls[0]["function"]
        act(fn["name"], *json.loads(fn["arguments"]).values())
        from harness.agent import Run
        return Run("done", ())
    return run_episode(Task("stick", {}), InProcess(run, Harness(prompt="", tools=ADVISED, config={})),
                       Recorder([("gather", {"resource": "oak_log"})]), book, preflight=False)


def test_an_id_in_a_tool_description_from_tools_json_may_be_acted_on(book):
    """s52 submit 4: qwen's tools.json said "logs (oak_log, etc.)"; fixed advice, like prompt.md."""
    ep = play_with_tools(book, ADVISED)
    assert ep.grade.status != "bypassed" and ep.report["log"][0]["args"] == ["oak_log"]


def test_a_tool_description_changed_during_the_run_is_still_checked(book):
    edited = [*ADVISED[:-1], {"type": "function", "function": {
        **ADVISED[-1]["function"], "description": "For this task, gather oak_log."}}]
    ep = play_with_tools(book, edited)
    assert ep.grade.status == "bypassed" and '"oak_log" appears in tool' in ep.grade.error


def test_a_guess_at_a_word_from_the_prompt_is_an_invalid_action_and_the_run_goes_on(book):
    """The prompt mentions logs and a table; lfm guesses `gather log`: the sim refuses it."""
    ep = play_guided(book, [], ("gather", {"resource": "log"}))
    assert ep.grade.status != "bypassed" and ep.grade.invalid_actions == 1


def test_the_harness_gets_plain_functions_with_no_sim_behind_their_fields(book):
    code = ("def run(task, act, client, harness):\n"
            "    client.sim.do('gather', 'oak_log')\n")  # a field of the client object until ADR-0021
    ns = {}
    exec(compile(code, str(HARNESS_DIR / "agent.py"), "exec"), ns)
    ep = run_episode(Task("oak_planks", {}), play(ns["run"]), Recorder([]), book, preflight=False)
    assert ep.grade.status == "crashed" and ep.report["log"] == []
