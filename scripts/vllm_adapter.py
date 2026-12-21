"""Copy a trained adapter with its layer names as vLLM knows them (ADR-0023).

    uv run python scripts/vllm_adapter.py runs/lora/024fc8f/epoch-2     # writes epoch-2-vllm beside it

transformers renames lfm's `gate_proj` to `g_proj` when it loads the model, so the adapter is saved
with `g_proj`. vLLM keeps the original name and refuses an adapter with a layer it doesn't know.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from frozen.train.adapter import rename_tensors  # noqa: E402

OLD, NEW = "g_proj", "gate_proj"
log = logging.getLogger("vllm_adapter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = json.loads((args.adapter / "adapter_config.json").read_text())
    config["target_modules"] = sorted(NEW if m == OLD else m for m in config["target_modules"])
    blob, changed = rename_tensors((args.adapter / "adapter_model.safetensors").read_bytes(), OLD, NEW)
    if not changed:
        raise SystemExit(f"no {OLD} in {args.adapter}, nothing to rename")

    out = args.adapter.with_name(args.adapter.name + "-vllm")
    out.mkdir(exist_ok=True)
    (out / "adapter_model.safetensors").write_bytes(blob)
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    log.info("%s: %d tensors renamed %s -> %s", out, changed, OLD, NEW)


if __name__ == "__main__":
    main()
