# SmolLM2 with a host-resident KV cache

All 40 greedy decisions matched Transformers' GPU-only DynamicCache. The
largest absolute difference in the 1,966,080 next-token scores was 0.000228.
The [threshold set before this run](../../docs/decisions.md#check-the-model-before-tuning-transfers)
was 0.002 for every score, with identical token choices required separately.

| Input tokens per sequence | Batch | Matching choices | Largest absolute error | GPU to RAM (MiB) | RAM to GPU (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 255 | 2 | 16 / 16 | 0.00002861 | 22.5 | 157.5 |
| 2,048 | 1 | 8 / 8 | 0.00004101 | 90 | 765 |
| 4,096 | 1 | 8 / 8 | 0.00008297 | 180 | 1,710 |
| 8,184 | 1 | 8 / 8 | 0.00022793 | 348.75 | 4,050 |

The [per-step record](validation.json) includes both token IDs, error summaries,
copy counts and software versions. Each path ran its own greedy loop with
eight decisions. In the two-sequence case the first prediction in each row
happens before any block is full. The next input fills the first block and
forces the first offload. All four batches used fresh caches.

## Where the traffic comes from

A 256-token block in one layer of this FP32 model occupies 384 KiB per
sequence. At the last decode step, 31 complete blocks per layer across 30
layers occupy 348.75 MiB in pinned RAM. The remaining 255 tokens per layer
stay on the GPU. This is the size of the saved prefix, **not** a measured
reduction in peak GPU memory.

The copy columns count bytes requested through the native pool across all
prefill and decode calls. A completed block moves to RAM once. Every forward
call reads all completed blocks, including any it just sealed. The longest
request therefore reads 4,050 MiB from RAM in total. That repeated traffic
is what a scheduler would need to account for.

## Reproduce

Use the [setup and commands](../../docs/inference.md) at
[the tested commit](https://github.com/cnehm006/vramflow/tree/db2af9fd0ba750271ecd7fcd3785a8ab5057a345).
Run `python -m inference.validate --suite full --out runs/phase3-official`
from the repository root with the environment active and the build directory
on `PYTHONPATH`. The archive test recomputes expected transfer counts and
checks the saved per-step summaries. Rerun the model to recompute the logits.

This validates one small checkpoint on an RTX 4090 Laptop GPU under WSL2.
Inputs are synthetic. The full cache fits on the GPU. The comparison does not
measure speed, memory savings, or behavior beyond the model's context limit.
