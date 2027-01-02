# VRAMFlow

VRAMFlow is an experiment in running longer contexts on a single GPU. Moving part of a transformer's key/value (KV) cache into system RAM frees up GPU memory. The catch is that the next token may need those same keys and values again.

The C++ runtime moves fixed-size blocks between GPU memory and pinned RAM. A Python adapter streams a real transformer's cache through one reusable GPU buffer. The transfer and eviction benchmarks can also run without installing PyTorch.

[Prior art](docs/prior-art.md) · [Design notes](docs/decisions.md) · [How the benchmark works](docs/measurements.md)

## Does offloading change what the model generates?

On an RTX 4090 Laptop GPU, [all 40 greedy token choices matched](results/inference-01/). The largest absolute difference across 1,966,080 next-token scores in that check was 0.000228.

[Set up the inference check](docs/inference.md) to run SmolLM2-135M on a single NVIDIA GPU. Compare every next-token score with an all-GPU Transformers reference. The quick check starts two sequences just before a block fills. The full check goes up to 8,184 input tokens plus eight generated tokens.

```bash
PYTHONPATH=build/phase3 python -m inference.validate --out runs/quick
```

## How fast is the model?

For 8,184 input tokens and eight greedy decisions, staging one layer at a
time cut median request time from **8.14 s to 1.12 s**. The GPU-only
cache was fastest when it fit. [All four workloads and raw timings](results/speed-01/)
include the same split prefill and verify every generated token.

| SmolLM2-135M, FP32 | Time between tokens, median | Peak PyTorch CUDA allocations |
| --- | ---: | ---: |
| One block at a time | 633.52 ms | 568 MiB |
| One layer at a time | 53.92 ms | 654 MiB |
| GPU-only cache | 48.94 ms | 981 MiB |

The [layer adapter](inference/layer.py) uses more workspace than the
block adapter. Both offload completed blocks into pinned RAM. In separate
[GPU profiles](results/speed-01/#where-the-waits-went), the same request
went from 11,741 stream synchronization calls to 10.
Run the [three-way benchmark](docs/inference.md#time-the-same-request-with-three-cache-layouts)
to compare the tradeoff on your hardware.

## What happens when the cache fills up?

Start with blocks 0 and 1 on the GPU and blocks 2 and 3 in RAM. Read block 0, then request block 2. Block 1 is now the least recently used (LRU), so it moves out while block 2 moves in. The asynchronous path can queue both copies before waiting. Both versions must keep the same data and evict the same blocks.

At 384 KiB, the size of a full SmolLM2-135M layer block in our check, queuing both copies reduced median time per miss by **30.2% and 22.9%** in [two synthetic runs](results/kv-block-01/). A separate GPU trace showed no overlap in 15 copy pairs. These measurements cover block replacement alone. [Earlier 1 MiB runs](results/audit-01/) used the same verification protocol.

After [building the CUDA targets](#run-the-transfer-benchmark), run the eight-request trace from the repository root.

```bash
python3 tools/block_trace.py --out runs/blocks --bytes 393216 --trials 24 --warmup 4
```

Look in `runs/blocks/raw.csv` for each hit, victim and transfer time. The [replay protocol](docs/measurements.md#block-replacement-trace) explains the staging space and the all-resident control. To test the [ownership rules](docs/decisions.md#when-a-slot-can-be-reused) without CUDA, configure CMake with `-DVRAMFLOW_CUDA=OFF`.

## How much does choosing a victim cost?

Updating recency and choosing the next victim used to scan both pools.
At 4,096 slots per tier, a [CPU benchmark](results/eviction-01/) measured
about 11 µs for the scan and 67 ns with the new index. That was **167× and
166× faster** in two runs. At two slots there was little difference. This
loop moves no data. The model's host-only pool never calls the victim selector.

## How long does a 16 MiB copy take?

On an RTX 4090 Laptop GPU under WSL2, `cudaMemcpyAsync` returned in **16–19 µs** when copying 16 MiB of pinned RAM to the GPU in the original two runs. Including the wait in `cudaStreamSynchronize`, the CPU observed completion after **1.38–1.41 ms**. [Two later runs](results/audit-01/) put the same medians at **21–22 µs** and **1.44 ms**.

That gap matters for the allocator. The CPU can start other work as soon as the call returns, but reusing the source buffer then could overwrite data the GPU is still reading.

| 16 MiB host to GPU | Median GB/s, run A | Median GB/s, clean rebuild |
| --- | ---: | ---: |
| Pageable, synchronous | 8.17 | 8.22 |
| Pageable, asynchronous | 8.13 | 8.08 |
| Pinned, synchronous | 11.87 | 11.86 |
| Pinned, asynchronous | 11.94 | 12.12 |

Pinning the host buffer made the biggest difference to throughput. With pinned memory, both APIs moved about 12 GB/s. The next question is how much of that copy time can overlap with attention. These runs measured copies in isolation.

[See both runs, including raw samples and smaller transfers](results/transfer-01/)

## Estimate the cache size

The calculator and CPU tests use Python 3.10+ and the standard library.

```bash
python3 tools/kv_budget.py --vram-gib 12 --weights-gib 6 --workspace-gib 1 --headroom-gib 1
python3 -m unittest discover -s tests -v
```

This example leaves 4 GiB for the cache. With 32 layers, 8 KV heads and 128 elements per head at two bytes each, the keys and values take 128 KiB per token. That works out to 32,768 tokens for one sequence before allocator overhead. Run `python3 tools/kv_budget.py --help` to change the model dimensions.

For a pool that reserves whole blocks, add `--block-tokens 256`. With 1 GiB and three equal sequences, the raw limit is 2,730 tokens each. Ten whole blocks per sequence fit, so the usable limit is 2,560. Include temporary copy buffers in `--workspace-gib`. The estimate covers a fully resident cache and excludes allocator metadata.

## Run the transfer benchmark

Use Linux or WSL2 with a compatible NVIDIA driver, C++20 compiler, CMake 3.22+, Python 3.10+, curl, tar and xz. Check `nvidia-smi` first. On [WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), the Windows driver supplies GPU access.

Run these commands from the repository root. On Linux x86-64, `fetch-cuda.sh` downloads the runtime and compiler components from [NVIDIA's CUDA 12.9.1 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json), checks their SHA-256 digests and unpacks them under `build/deps`. It needs no root access and leaves the driver alone. NVIDIA's [CUDA license](https://docs.nvidia.com/cuda/eula/index.html) applies to those components.

```bash
bash scripts/fetch-cuda.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVRAMFLOW_LOCAL_CUDA=ON -DVRAMFLOW_GPU_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
python3 tools/bench.py --out runs/first --sizes 4096 1048576 16777216 --warmup 4 --trials 20
```

With an installed CUDA Toolkit, skip the download and set `-DVRAMFLOW_LOCAL_CUDA=OFF`. Without a GPU, leave `VRAMFLOW_GPU_TESTS` off and skip the benchmark. Without CUDA, skip the download and configure with `-DVRAMFLOW_CUDA=OFF` for the allocator and payload tests.

Choose a fresh output directory on each run. Look at `summary.csv` for latency, variation and effective throughput. Keep `raw.csv` and `metadata.json` together to check the results. Use `--power-note` to document the power source and profile without personal identifiers. For a single size, try `./build/vramflow-transfer --bytes 65537 --warmup 1 --trials 2`.

## Check GPU memory use

On Linux x86-64 or WSL2, add `--with-sanitizer` to the download command above.
After building, run `bash scripts/check-cuda.sh`. It runs the store and both
benchmarks under [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
and checks each benchmark's output. Each run writes logs under `runs/`.
Keep these timings separate from performance measurements. If the driver
blocks instrumentation, the check fails even if the application exited cleanly.

## What comes next?

Fetching one layer ahead works well if the copy finishes while the GPU is still computing the current layer. If it runs late, decoding stalls. Fetching further ahead might help, but every extra layer needs space on the GPU.

The plan is to compare one-layer prefetching with a scheduler that adjusts how far ahead it fetches based on measured copy and compute times. Both runs will use the same memory limit, model, precision and inputs. Before comparing token latency, we'll check the logits against a reference.
