"""Capture one full ID-only request, excluding model loading and warm-up."""

import argparse

import torch
from torch.cuda.profiler import profile
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

from inference.benchmark import request
from inference.model import DIRECTORY, check_files
from inference.validate import inputs, reference_logits


@torch.inference_mode()
def capture(mode):
    check_files()
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("highest")
    tokenizer = Tokenizer.from_file(str(DIRECTORY / "tokenizer.json"))
    ids = inputs(tokenizer, 8184, 1)
    model = LlamaForCausalLM.from_pretrained(
        DIRECTORY, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation="sdpa",
    ).eval().cuda()
    expected = reference_logits(model, ids).argmax(-1)
    warm, _ = request(mode, model, ids, on_token=lambda: None)
    torch.cuda.synchronize()
    with profile():
        actual, counts = request(mode, model, ids, on_token=lambda: None)
        torch.cuda.synchronize()
    if not torch.equal(actual, expected) or not torch.equal(warm, expected):
        raise ValueError("profiled request or warm-up changed a greedy decision")
    print(mode, "matched all eight decisions", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("blocks", "layer"))
    capture(parser.parse_args().mode)
