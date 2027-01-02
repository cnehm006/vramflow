# Staging a layer for SmolLM2-135M

On one RTX 4090 Laptop GPU, an 8,184-token prompt and eight greedy
decisions took a median of **8.14 seconds** with the original offload
path and **1.12 seconds** with layer staging. Keeping the cache on the
GPU was fastest at **0.95 seconds** and used more GPU memory.

## Whole request

| Tokens × batch | Blocks (ms) | Layer (ms) | GPU (ms) | Blocks / layer |
| --- | ---: | ---: | ---: | ---: |
| 255 × 2 | 754.12 | 487.89 | 444.19 | 1.55× |
| 2,048 × 1 | 1,971.80 | 506.57 | 472.78 | 3.89× |
| 4,096 × 1 | 3,795.03 | 717.07 | 601.47 | 5.29× |
| 8,184 × 1 | 8,140.51 | 1,116.03 | 952.73 | 7.29× |

Each entry is the median of six fresh requests. For the longest input,
all six layer requests finished in 1.10–1.16 seconds. The original took
7.81–8.63 seconds. We timed every ordering of the three modes once.
Request setup and teardown count toward elapsed time. Model loading and
input preparation were outside the timer.

## Where the time went at 8,184 tokens

| Cache layout | First token (ms) | Median interval (ms) | p95 interval (ms) | Peak allocated (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Original block stream | 3,596.74 | 633.52 | 703.49 | 568.30 |
| Staged layer | 729.11 | 53.92 | 66.10 | 654.29 |
| GPU DynamicCache | 604.08 | 48.94 | 56.46 | 981.08 |

First-token time is the median of six host arrivals. Decode statistics
pool the seven subsequent intervals from each request, 42 per mode.
The median interval fell by a factor of **11.75**. The nearest-rank p95
is observation 40 of 42, a coarse estimate from one session.

Peak memory is the largest live allocation total reported by PyTorch on
CUDA during any timed request, including weights. Pinned RAM, allocator
reserves, driver overhead and external allocations are excluded. Layer
staging cost 86 MiB more than the original and saved 327 MiB relative to
the GPU cache. All three modes fit. This test cannot establish the
maximum context on a memory-constrained device.

## What changed

- **Blocks** uses the native host pool and computes online softmax one
  256-token block at a time. Every copy waits for completion.
- **Layer** stages a layer's contiguous history, appends the resident tail
  and current input, and lets Transformers SDPA compute attention. Ordering
  copies on the compute stream protects the workspace. The 930 blocks
  sealed during the request stay available for attention on that call,
  cutting logical reads from 10,800 to 9,870. This saves 348.75 MiB of
  uploads out of 4,050 MiB. Both paths still upload 348.75 MiB per
  subsequent decode step at this length.
- **GPU** uses Transformers SDPA and a device-resident DynamicCache.

The comparison changes attention implementation, transfer granularity,
workspace and memory allocation together. PyTorch can reuse cached pinned
allocations after warm-up. The native pool allocates and frees pinned
memory for each request. These effects contribute to request times.
The [CPU eviction benchmark](../eviction-01/) exercises a separate path.
Neither offload mode selects LRU victims during this model run.

## Where the waits went

In two separate Nsight Systems 2025.6.1 captures of the 8,184-token case,
the runtime made [11,741 stream synchronization calls](blocks-sync.csv)
with blocks and [10 calls](layer-sync.csv) with layer staging. That is a
**1,174× reduction in calls**. Some waits can return immediately. The
number of calls cannot tell us how much wall time they consumed.

The counts match the code. The original does 10,800 reads and 930 writes
with one wait each, then drains two streams at shutdown. Both modes check
the input IDs once and return eight predictions to the CPU. The layer path
drains one stream at shutdown. Both captures include one final device-wide
synchronization. All eight decisions matched the reference in each capture.
These instrumented requests are excluded from the timing table.

## Accuracy and reproduction

The [raw run](metadata.json) contains 72 timed requests with 720 token
decisions. Every ID matched the original unsplit GPU reference. Untimed
validation compared all 49,152 logits per decision per mode. The largest
absolute error was 0.000250, below the 0.002 limit. The [archive test](../../tests/test_inference_results.py)
checks IDs against the [earlier reference](../inference-01/), trial order,
timing consistency and transfer counts.

Use the [inference setup](../../docs/inference.md) at
[01e6776](https://github.com/cnehm006/vramflow/tree/01e67765168e35ddd2b89953db330ece544136fb).
The precision was FP32, split prefill was 1,024 tokens for all timed modes
and one ID-only request warmed each case and mode after validation.
We used WSL2, driver 591.86 and unlocked clocks. Adjust the power note.

```bash
PYTHONPATH=build/phase3 OMP_NUM_THREADS=2 python -m inference.benchmark \
  --suite full --out runs/speed-01 --power-note "AC, Windows Balanced. WSL2, clocks not locked."
```

These synthetic requests test cache layouts. An adaptive scheduler would
need a separate comparison under equal memory limits.

For the diagnostic runs, use the current checkout with the same adapter,
[profile wrapper](profile_request.py), Nsight Systems 2025.6.1 and SQLite.
The [query](sync.sql) counts CUDA runtime calls in a single marked range
after one warm-up. Raw profiles may contain machine identifiers. Keep them
in the ignored build directory.

```bash
export PYTHONPATH="$PWD/build/phase3:$PWD" OMP_NUM_THREADS=2
for mode in blocks layer; do
  nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
    --output="build/$mode" python results/speed-01/profile_request.py "$mode"
  sqlite3 -header -csv "build/$mode.sqlite" < results/speed-01/sync.sql
done
```
