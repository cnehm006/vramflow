"""Compare an all-GPU Transformers cache with synchronous VRAMFlow offload."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import DynamicCache, LlamaForCausalLM

from tools.bench import environment, gpu_snapshot
from .adapter import stream_logits
from .model import check_files, DIRECTORY, MODEL, REVISION

STEPS = 8
BLOCK = 256
PREFILL = 1024
ATOL = 0.002
CASES = [(255, 2), (2048, 1), (4096, 1), (8184, 1)]


def inputs(tokenizer, length, batch):
    """Build equal, unpadded lengths from distinct, deterministic lab notes."""
    texts = (
        "Night {}. The telescope tracked a star for {} minutes before dawn.\n",
        "Day {}. The river gauge rose by {} millimeters after the storm.\n",
    )
    rows = []
    for template in texts[:batch]:
        text = "".join(template.format(i, 1 + i * 17 % 113) for i in range(1, 1025))
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:length]
        if len(ids) != length:
            raise RuntimeError("short test input")
        rows.append(ids)
    return torch.tensor(rows, device="cuda")


def reference_logits(model, ids):
    """Standard Transformers SDPA with a single, unsplit prefill."""
    cache = DynamicCache(config=model.config)
    scores = []
    for _ in range(STEPS):
        logits = model(ids, use_cache=True, past_key_values=cache,
                       logits_to_keep=1).logits[:, -1]
        scores.append(logits.cpu())
        ids = logits.argmax(dim=-1, keepdim=True)
    return torch.stack(scores)


def compare(reference, offload, batch, vocab):
    if reference.shape != (STEPS, batch, vocab) or reference.shape != offload.shape:
        raise ValueError("unexpected logit shape")
    if not (reference.isfinite().all() and offload.isfinite().all()):
        raise ValueError("non-finite logits")
    errors = (reference - offload).abs()
    return [
        {
            "step": step, "sequence": seq,
            "reference_id": reference[step, seq].argmax().item(),
            "offload_id": offload[step, seq].argmax().item(),
            "max_abs_error": errors[step, seq].max().item(),
            "mean_abs_error": errors[step, seq].double().mean().item(),
        }
        for step in range(STEPS) for seq in range(batch)
    ]


@torch.inference_mode()
def run(args):
    check_files()
    if torch.cuda.current_device() != 0:
        raise RuntimeError("select device 0 for this experiment")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("highest")
    report = {
        **environment(), "started_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(), "gpu_before": gpu_snapshot(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": version("transformers"), "tokenizers": version("tokenizers"),
        "model": MODEL, "revision": REVISION, "dtype": "float32", "seed": 17,
        "reference": "sdpa + DynamicCache", "offload": "synchronous HostPool",
        "suite": args.suite, "atol": ATOL, "steps": STEPS, "block_tokens": BLOCK,
        "prefill_tokens": PREFILL, "status": "failed", "cases": [],
    }
    try:
        tokenizer = Tokenizer.from_file(str(DIRECTORY / "tokenizer.json"))
        model = LlamaForCausalLM.from_pretrained(
            DIRECTORY, local_files_only=True, use_safetensors=True,
            dtype=torch.float32, attn_implementation="sdpa",
        ).eval().cuda()
        config = model.config
        report["vocab_size"] = config.vocab_size
        for length, batch in (CASES if args.suite == "full" else CASES[:1]):
            print(f"Checking {batch} × {length} tokens", flush=True)
            ids = inputs(tokenizer, length, batch)
            expected = reference_logits(model, ids)
            actual, stats = stream_logits(
                model, ids, steps=STEPS, block_tokens=BLOCK, prefill_tokens=PREFILL,
            )
            rows = compare(expected, actual, batch, config.vocab_size)
            report["cases"].append({
                "prompt_tokens": length, "batch": batch, **asdict(stats), "predictions": rows,
            })
            worst = max(row["max_abs_error"] for row in rows)
            matches = sum(row["reference_id"] == row["offload_id"] for row in rows)
            print(f"{matches}/{len(rows)} tokens match, max error {worst:.6g}, "
                  f"{stats.blocks_written} writes, {stats.blocks_read} reads", flush=True)
            if not stats.blocks_written or not stats.blocks_read:
                raise RuntimeError("case did not exercise host offload")
            if matches != len(rows) or worst > ATOL:
                raise ValueError("output differs from the all-GPU reference")
        report["status"] = "passed"
    finally:
        report["gpu_after"] = gpu_snapshot()
        path = args.out / "validation.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new result directory")
    parser.add_argument("--suite", choices=("short", "full"), default="short")
    run(parser.parse_args())
