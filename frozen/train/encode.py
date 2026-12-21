"""Training examples as token ids, and the learning-rate schedule (ADR-0023). Pure.

The tokenizer is passed in, so nothing here needs the training libraries (they live on the pod).
"""

import json
import math
from collections.abc import Mapping
from typing import Any


def renderable(messages: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The messages with tool arguments parsed: lfm's chat template refuses JSON text (vLLM
    parses them the same way before rendering)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**c, "function": {**c["function"],
                                   "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                for c in m["tool_calls"]]
        out.append(m)
    return out


def encode(example: Mapping[str, Any], tokenizer: Any) -> tuple[list[int], int]:
    """(token ids, how many at the end are the target). The input part is what vLLM feeds lfm for
    this move, up to and including the opening `<think>`; the target is what lfm should write:
    reasoning, tool call, end-of-turn token. Only the target is trained on. The two are tokenized
    apart, since at inference lfm starts writing after an already tokenized prompt."""
    messages = renderable(example["messages"])

    def render(msgs: list[dict[str, Any]], **kw: Any) -> str:
        return tokenizer.apply_chat_template(msgs, tools=example["tools"], tokenize=False, **kw)

    prompt = render(messages[:-1], add_generation_prompt=True)
    full = render(messages)
    if not full.startswith(prompt):
        raise ValueError(f"{example.get('task')} move {example.get('move')}: the target doesn't "
                         "continue the prompt")
    # the template puts a newline after the end-of-turn token; lfm stops before writing it
    target = full[len(prompt):].removesuffix("\n")
    ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in (prompt, target)]
    return ids[0] + ids[1], len(ids[1])


def lr_scale(step: int, total: int, warmup: int) -> float:
    """Share of the peak learning rate at `step` (from 0): a linear warm-up, then a cosine fall
    towards 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
