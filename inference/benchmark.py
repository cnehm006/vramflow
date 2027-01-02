"""Compare fresh cache requests with the same model, prefill size and greedy loop."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import torch
from tokenizers import Tokenizer
from transformers import DynamicCache, LlamaForCausalLM

from tools.bench import check_binary, recording
from .adapter import _generate, stream_logits
from .layer import layer_logits
from .model import DIRECTORY, MODEL, REVISION, check_files
from .validate import ATOL, BLOCK, CASES, PREFILL, STEPS, compare, inputs, reference_logits


MODES = ("blocks", "layer", "gpu")


def request(mode, model, ids, on_token=None):
    if mode == "gpu":
        cache = DynamicCache(config=model.config)
        scores = _generate(model, ids, STEPS, PREFILL, cache, on_token=on_token)
        return scores, None
    path = {"blocks": stream_logits, "layer": layer_logits}[mode]
    result, traffic = path(model, ids, steps=STEPS, block_tokens=BLOCK,
                           prefill_tokens=PREFILL, on_token=on_token)
    return result, asdict(traffic)


def time_request(mode, model, ids, expected_ids, traffic):
    arrivals = []

    def arrived():
        arrivals.append(perf_counter_ns())

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    actual, measured = request(mode, model, ids, on_token=arrived)
    torch.cuda.synchronize()
    end = perf_counter_ns()
    if len(arrivals) != STEPS or not torch.equal(actual, expected_ids) or measured != traffic:
        raise ValueError("timed request differs from validation replay")
    return {
        "mode": mode, "request_ns": end - start, "first_token_ns": arrivals[0] - start,
        "decode_ns": [b - a for a, b in zip(arrivals, arrivals[1:])],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "ids": actual.tolist(),
    }


@torch.inference_mode()
def run(args):
    import _vramflow

    check_files()
    if torch.cuda.current_device() != 0:
        raise RuntimeError("select device 0 for this experiment")
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("highest")
    binary = Path(_vramflow.__file__)
    with recording(
        args.out, binary, args.power_note, model=MODEL, revision=REVISION,
        dtype="float32", seed=17, atol=ATOL, steps=STEPS, block_tokens=BLOCK,
        prefill_tokens=PREFILL, torch=torch.__version__, cuda=torch.version.cuda,
        transformers=version("transformers"), tokenizers=version("tokenizers"),
        gpu=torch.cuda.get_device_name(), suite=args.suite, cases=[],
        reference="unsplit SDPA + DynamicCache", binary_name="loaded _vramflow module",
        warmup_requests=1, trials=6,
    ) as report:
        tokenizer = Tokenizer.from_file(str(DIRECTORY / "tokenizer.json"))
        model = LlamaForCausalLM.from_pretrained(
            DIRECTORY, local_files_only=True, use_safetensors=True,
            dtype=torch.float32, attn_implementation="sdpa",
        ).eval().cuda()
        for length, batch in (CASES if args.suite == "full" else CASES[:1]):
            print(f"Checking {batch} × {length}", flush=True)
            ids = inputs(tokenizer, length, batch)
            expected = reference_logits(model, ids)
            expected_ids = expected.argmax(-1)
            checks, trials = {}, []
            report["cases"].append(dict(prompt_tokens=length, batch=batch, reference_ids=expected_ids.tolist(),
                                        validation=checks, trials=trials))
            for mode in MODES:
                scores, traffic = request(mode, model, ids)
                rows = compare(expected, scores, batch, model.config.vocab_size)
                worst = max(row["max_abs_error"] for row in rows)
                checks[mode] = dict(traffic=traffic, max_abs_error=worst,
                                    ids=scores.argmax(-1).tolist())
                if worst > ATOL or not torch.equal(scores.argmax(-1), expected_ids):
                    raise ValueError(f"{mode} differs from reference")
                # Warm up the ID-only path as well as the full-logit validation.
                time_request(mode, model, ids, expected_ids, traffic)
            # Each mode occupies every position twice, with a fresh cache each time.
            for order in permutations(MODES):
                trial = [time_request(m, model, ids, expected_ids, checks[m]["traffic"])
                         for m in order]
                trials.append(trial)
                print(length, *(f"{r['mode']} {r['request_ns'] / 1e6:.2f} ms"
                                for r in trial), flush=True)
        check_binary(binary, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--suite", choices=("short", "full"), default="short")
    parser.add_argument("--power-note", default="unspecified", help="power conditions, no identifiers")
    run(parser.parse_args())
