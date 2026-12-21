"""Fine-tune lfm on a harness's successful moves (ADR-0023). Runs on the GPU pod.

    pip install transformers==5.27.1 peft==0.22.0
    python scripts/train_lora.py runs/sft/024fc8f --out runs/lora/024fc8f --time-test 5
    python scripts/train_lora.py runs/sft/024fc8f --out runs/lora/024fc8f

LoRA: lfm's own weights stay frozen and a small add-on (the adapter) is trained. Reads
train.jsonl and validation.jsonl, trains only on each example's last turn, and saves the adapter
after every epoch to <out>/epoch-<n>/. <out>/log.jsonl gets the training loss as it goes, and the
validation loss before training and after each epoch. --time-test N trains for N minutes on
random examples, reports the speed and the full run's hours, and saves nothing.

One example at a time on the GPU, gradients summed over --batch of them: no padding, and lengths
vary a lot (~4k tokens typical, 12k at most in a sample of 400).
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from frozen.train.encode import encode, lr_scale  # noqa: E402

log = logging.getLogger("train_lora")

MODEL = "LiquidAI/LFM3-1.7B"
REVISION = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
SEED = 23


def load(path: Path, tokenizer) -> list[tuple[list[int], int]]:
    with path.open() as f:
        return [encode(json.loads(line), tokenizer) for line in f]


def fix_positions(model) -> None:
    """transformers 5.27.1 ignores lfm's `partial_rotary_factor`: its full-attention layers should
    give positions to only the first half of each head's frequencies. Set the rest to 0, as Liquid's
    own code and vLLM do. Without this, training sees a slightly different lfm than the one that
    plays, and more so the longer the input (validation loss 0.82 instead of vLLM's 0.49)."""
    rotary = model.model.rotary_emb
    for layer_type in rotary.layer_types:
        share = model.config.rope_parameters[layer_type].get("partial_rotary_factor", 1.0)
        for name in ("inv_freq", "original_inv_freq"):
            freqs = getattr(rotary, f"{layer_type}_{name}")
            freqs[int(share * len(freqs)):] = 0


def summed_loss(model, ids: list[int], n_target: int) -> torch.Tensor:
    """Cross-entropy summed over the target tokens. Only their logits are computed: the whole
    sequence's would be several GB (128k vocabulary)."""
    x = torch.tensor([ids], device=model.device)
    logits = model(input_ids=x, logits_to_keep=n_target + 1, use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0, :-1].float(), x[0, -n_target:],
                                             reduction="sum")


@torch.no_grad()
def mean_loss(model, examples) -> float:
    model.eval()
    total = sum(summed_loss(model, ids, n).item() for ids, n in examples)
    model.train()
    return total / sum(n for _, n in examples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path, help="folder with train.jsonl and validation.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=16, help="examples per weight update")
    parser.add_argument("--val-examples", type=int, default=300)
    parser.add_argument("--time-test", type=float, metavar="MINUTES")
    parser.add_argument("--model", default=MODEL, help="Hugging Face id, or a local folder")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not args.time_test and any(args.out.glob("epoch-*")):
        raise SystemExit(f"{args.out} already holds adapters; pick another --out")

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    revision = REVISION if args.model == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    train, val = (load(args.data / f"{side}.jsonl", tokenizer) for side in ("train", "validation"))
    val = rng.sample(val, min(args.val_examples, len(val)))
    epoch_tokens = sum(len(ids) for ids, _ in train)
    log.info("%d training examples, %.1fM tokens an epoch (%.1fM trained on); %d validation",
             len(train), epoch_tokens / 1e6, sum(n for _, n in train) / 1e6, len(val))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision,
                                                 dtype=torch.bfloat16).to(device)
    fix_positions(model)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable()  # recompute activations: less memory, somewhat slower
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    log.info("training %.1fM adapter weights", sum(p.numel() for p in params) / 1e6)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    per_epoch = -(-len(train) // args.batch)
    total, step = per_epoch * args.epochs, 0
    warmup = max(1, total // 20)
    if not args.time_test:
        args.out.mkdir(parents=True, exist_ok=True)

    def record(**row) -> None:
        log.info("%s", row)
        if not args.time_test:
            with (args.out / "log.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")

    if not args.time_test:
        record(step=0, val_loss=mean_loss(model, val))
    else:  # the longest example first: if memory runs out, find out now
        summed_loss(model, *max(train, key=lambda e: len(e[0]))).backward()
        optimizer.zero_grad()
    start, seen = time.monotonic(), 0
    for epoch in range(1, args.epochs + 1):
        order = rng.sample(train, len(train))
        for i in range(0, len(order), args.batch):
            batch = order[i:i + args.batch]
            n_target, loss = sum(n for _, n in batch), 0.0
            for ids, n in batch:
                part = summed_loss(model, ids, n) / n_target
                part.backward()
                loss += part.item()
                seen += len(ids)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_scale(step, total, warmup)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            speed = seen / (time.monotonic() - start)
            if step % 10 == 0:
                record(step=step, of=total, loss=round(loss, 4), grad_norm=round(norm, 3),
                       tokens_per_s=round(speed),
                       hours_left=round((epoch_tokens * args.epochs - seen) / speed / 3600, 2))
            if args.time_test and time.monotonic() - start > args.time_test * 60:
                peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
                log.info("TIME TEST: %.0f tokens/s, peak %.1f GB; %d epochs ≈ %.1f h, plus "
                         "validation", speed, peak, args.epochs,
                         epoch_tokens * args.epochs / speed / 3600)
                return
        model.save_pretrained(args.out / f"epoch-{epoch}")
        record(step=step, epoch=epoch, val_loss=mean_loss(model, val))


if __name__ == "__main__":
    main()
