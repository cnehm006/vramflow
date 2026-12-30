# VRAMFlow

Can an inference engine fit a longer context on a single GPU by moving key/value cache blocks to host RAM, without making each new token unacceptably slow?

**Phase 1 · transfer measurements.** The current code measures host-to-GPU and GPU-to-host copies and estimates the space needed by a transformer cache. Model inference and adaptive scheduling are planned. No model speedup has been measured.

[Release checklist](docs/checklist.md) · [Prior art](docs/prior-art.md) · [Engineering decisions](docs/decisions.md) · [Measurement protocol](docs/measurements.md)

## First result

On an RTX 4090 Laptop GPU under WSL2, a 16 MiB asynchronous host-to-device copy from pinned RAM returned control to the CPU in about **16–19 µs**. The data took **1.38–1.41 ms** to arrive, measured through stream synchronization. These ranges span two run medians.

| 16 MiB host to GPU | Median GB/s, run A | Median GB/s, clean rebuild |
| --- | ---: | ---: |
| Pageable, synchronous | 8.17 | 8.22 |
| Pageable, asynchronous | 8.13 | 8.08 |
| Pinned, synchronous | 11.87 | 11.86 |
| Pinned, asynchronous | 11.94 | 12.12 |

Pinning helped these large copies. The main benefit of asynchronous submission here was that the CPU could return to other work earlier. Whether a model can use that time effectively remains open. [Results, raw samples and reproduction steps](results/transfer-01/)

## Estimate the cache size

The calculator and CPU tests use Python 3.10+ and the standard library.

```bash
python3 tools/kv_budget.py --vram-gib 12 --weights-gib 6 --workspace-gib 1 --headroom-gib 1
python3 -m unittest discover -s tests -v
```

The default example uses 32 layers, 8 KV heads and 128 elements per head at two bytes each. Keys and values together use 128 KiB per token. One sequence of 32,768 tokens would take 4 GiB before allocator overhead. Change the shape with `--help` as a guide.

## Run the transfer benchmark

Use Linux or WSL2 with a compatible NVIDIA driver, C++20 compiler, CMake 3.22+, Python 3.10+, curl, tar and xz. Check `nvidia-smi` first. On [WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), the Windows driver supplies GPU access.

From the repository root, the following downloads the runtime and compiler components listed in [NVIDIA's CUDA 12.9.1 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json), checks their SHA-256 digests and unpacks them under `build/deps`. The helper targets Linux x86-64, requires no root access and leaves the driver alone. NVIDIA's [CUDA license](https://docs.nvidia.com/cuda/eula/index.html) applies to those components.

```bash
bash scripts/fetch-cuda.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVRAMFLOW_LOCAL_CUDA=ON -DVRAMFLOW_GPU_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
python3 tools/bench.py --out runs/first --sizes 4096 1048576 16777216 --warmup 4 --trials 20
```

With an installed CUDA Toolkit, skip the download and set `-DVRAMFLOW_LOCAL_CUDA=OFF`. For a CPU-only build leave `VRAMFLOW_GPU_TESTS` off and skip the final benchmark command. The public CI job builds the executable and runs the CPU checks. GPU measurements run locally.

Choose a fresh output directory on each run. Look at `summary.csv` for latency, variation and effective throughput. Keep `raw.csv` and `metadata.json` together to check the results. Use `--power-note` to document the power source and profile without personal identifiers. For a single size, try `./build/vramflow-transfer --bytes 65537 --warmup 1 --trials 2`.

## Why measure copies first?

Dense attention needs old tokens again on every decoding step. If fetching the next layer takes longer than the current layer's compute, decoding can stall. We will compare a fixed one-layer prefetch against a lookahead based on observed copy and compute times. The comparison must keep the memory limit, model, precision and inputs fixed and check generated logits against a reference.
