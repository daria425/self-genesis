"""Training examples as token ids: only what lfm should write is trained on."""

import json

import pytest

from frozen.train.encode import encode, lr_scale


class CharTokenizer:
    """One token per character, with a template shaped like lfm's (reasoning only on the last
    turn, a newline after the end-of-turn mark, arguments must be parsed)."""

    def __init__(self, think="<think>"):
        self.think = think

    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt=False):
        text = f"{len(tools)} tools\n"
        for m in messages:
            text += f"[{m['role']}]"
            if m["role"] == "assistant":
                call = m["tool_calls"][0]["function"]
                assert isinstance(call["arguments"], dict)
                text += f"<think>{m.get('reasoning') or ''}</think>{call['name']}{call['arguments']}"
            else:
                text += m["content"]
            text += "[end]\n"
        return text + (f"[assistant]{self.think}" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens  # the template writes them itself
        return {"input_ids": [ord(c) for c in text]}


def turn(name, arguments, **extra):
    return {"role": "assistant", "content": None, **extra,
            "tool_calls": [{"id": "x", "function": {"name": name, "arguments": arguments}}]}


def example():
    return {"task": "t", "move": 1, "tools": [{}], "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "Target: stick"},
        turn("get_recipe", '{"item": "stick"}'), {"role": "tool", "content": "2 planks"},
        turn("inventory", "", reasoning="look first")]}


def text(ids):
    return "".join(map(chr, ids))


def test_the_target_is_the_last_turn_only_and_ends_at_the_end_of_turn():
    ids, n = encode(example(), CharTokenizer())
    assert text(ids[-n:]) == "look first</think>inventory{}[end]"
    assert text(ids[:-n]).endswith("2 planks[end]\n[assistant]<think>")
    assert "get_recipe{'item': 'stick'}" in text(ids[:-n])


def test_a_move_without_reasoning_still_closes_its_thinking():
    ex = example()
    ex["messages"][-1]["reasoning"] = None
    ids, n = encode(ex, CharTokenizer())
    assert text(ids[-n:]) == "</think>inventory{}[end]"


def test_the_example_is_left_as_it_was():
    ex = example()
    before = json.dumps(ex)
    encode(ex, CharTokenizer())
    assert json.dumps(ex) == before


def test_a_template_whose_prompt_differs_from_the_turn_is_refused():
    with pytest.raises(ValueError, match="t move 1"):
        encode(example(), CharTokenizer(think="<thinking>"))


def test_learning_rate_warms_up_then_falls_towards_zero():
    scales = [lr_scale(s, 100, 5) for s in range(100)]
    assert scales[:5] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert scales[5] == 1.0 and scales[5:] == sorted(scales[5:], reverse=True)
    assert 0 < scales[-1] < 0.001
