"""Names in a saved LoRA adapter, made to match what vLLM expects (ADR-0023). Pure.

A safetensors file is an 8-byte header length, a JSON header (each tensor's name, type, shape and
place in the data), then the data. Renaming touches only the header, so the weights stay byte for byte.
"""

import json
import struct


def rename_tensors(blob: bytes, old: str, new: str) -> tuple[bytes, int]:
    """(the file with the name part `old` replaced by `new` in every tensor name, how many changed).
    A name part is what stands between dots, so `g_proj` never matches inside `kg_proj`."""
    size = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8:8 + size])
    renamed = {".".join(new if part == old else part for part in name.split(".")): entry
               for name, entry in header.items()}
    if len(renamed) != len(header):
        raise ValueError(f"renaming {old} to {new} makes two tensors share a name")
    changed = len(set(renamed) - set(header))
    text = json.dumps(renamed, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)  # the format keeps the data 8-byte aligned
    return struct.pack("<Q", len(text)) + text + blob[8 + size:], changed
