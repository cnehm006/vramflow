# Transfer measurement protocol

## One row, two passes

Each payload size runs in a fresh process on visible CUDA device 0. Each round exercises all eight combinations of direction (host to device or device to host), memory (ordinary pageable or page-locked) and API (`cudaMemcpy` or `cudaMemcpyAsync`). The starting combination rotates across rounds.

For each combination, two independent transfers supply the timings in a single CSV row. Their order alternates each round. The first configured rounds count as warm-up and are checked but excluded from the CSV.

| Field | How it is measured | How to use it |
| --- | --- | --- |
| `call_us` | Monotonic host clock around the API call | How soon can the calling thread do other work? |
| `completion_us` | Same start, ending after `cudaStreamSynchronize` | Host-observed cost including synchronization. Use this for effective one-way bandwidth. |
| `event_us` | CUDA events bracket a **separate** copy on the same stream, synchronized on the stop event | Stream interval. Can include submission gaps. Do not subtract it from host time to infer overhead. |
| `verified` | Both round trips matched the independent expected byte array | Any mismatch aborts the run. |

The synchronous call uses the default stream. The asynchronous call uses a nonblocking stream. Allocation, touching pages, poisoning destinations, the other leg of the round trip, and byte comparison happen outside timing. Every destination starts filled with `0xff`, which the test pattern excludes. For device-to-host trials the source is loaded before timing. For host-to-device trials a blocking copy returns the data for verification afterward. Each copy completes before any buffer is reused.

**Why measure return and completion separately?** The host can return after staging a pageable transfer. An asynchronous API may also block while the driver prepares a copy. The timing split captures what happened on this machine. See [CUDA synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html) and [NVIDIA's timing guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing).

## Read the results

- `h2d` moves bytes from host RAM to GPU memory. `d2h` reverses that direction.
- For each sample, decimal GB/s equals one-way bytes divided by completion microseconds and then by 1,000. Report the median of these per-sample rates. MiB and GiB use powers of two.
- p95 uses nearest rank. MAD is the median absolute deviation from the median completion time, without rescaling. Few samples give a coarse tail estimate. Repeat whole runs and compare their spread.
- Each size allocates one device buffer, one pinned buffer and two ordinary host buffers. A failed allocation or unsupported transfer stops the run. An incomplete sweep leaves failure metadata and exits nonzero.
- Run one sweep at a time on an otherwise idle machine. Log AC or battery, power mode and clock conditions. Snapshot telemetry records conditions before and after, and cannot exclude throttling mid-run. Keep CUDA device 0 and the first GPU in `nvidia-smi` aligned when using multiple GPUs.

## Scope

This benchmark serializes transfers. It does not measure overlap with attention, sustained pipelining, cache eviction, or generation latency. The cost of a synchronization call can dominate a small transfer. WSL2 can limit pinned memory availability. The report is evidence for this software and hardware configuration only.
