"""Renaming a layer in a saved adapter: names change, weights don't."""

import json
import struct

import pytest

from frozen.train.adapter import rename_tensors


def make(names, data):
    n = len(data) // len(names)
    header = {"__metadata__": {"format": "pt"}} | {
        name: {"dtype": "U8", "shape": [n], "data_offsets": [i * n, (i + 1) * n]}
        for i, name in enumerate(names)}
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + data


def read(blob):
    size = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8:8 + size])
    data = blob[8 + size:]
    return size, {k: data[slice(*v["data_offsets"])] for k, v in header.items() if k != "__metadata__"}


def test_only_the_named_layer_changes_and_every_tensor_keeps_its_data():
    blob = make(["l.0.g_proj.lora_A.weight", "l.0.kg_proj.lora_A.weight", "l.0.q_proj.lora_A.weight"],
                b"aabbcc")
    out, changed = rename_tensors(blob, "g_proj", "gate_proj")
    size, tensors = read(out)
    assert changed == 1
    assert size % 8 == 0
    assert tensors == {"l.0.gate_proj.lora_A.weight": b"aa", "l.0.kg_proj.lora_A.weight": b"bb",
                       "l.0.q_proj.lora_A.weight": b"cc"}


def test_a_rename_onto_an_existing_name_is_refused():
    with pytest.raises(ValueError, match="share a name"):
        rename_tensors(make(["l.g_proj.w", "l.gate_proj.w"], b"ab"), "g_proj", "gate_proj")
