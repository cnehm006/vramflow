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

## Block replacement trace

`vramflow-block-trace` requests blocks `0 2 2 3 1 1 0 2`. Each trial starts with fresh contents. The two LRU modes start with blocks 0 and 1 on the GPU and 2 and 3 in pinned RAM. They should evict `1 0 2 3 1` in that order. The executable checks the chosen victim and remaining capacity at each step, then compares all four blocks with the original bytes. The Python wrapper independently reconstructs the LRU order from the requests.

| Mode | GPU slots | Pinned host slots | On a miss |
| --- | ---: | ---: | --- |
| `gpu_only` | 4 | 0 | All blocks fit. Hits only update the directory. |
| `sync_lru` | 3 | 3 | Copy the victim out, wait, then copy the requested block in. |
| `async_lru` | 3 | 3 | Submit the two copies on separate streams, then wait for both completion events. |

Each LRU pool reserves one of its three slots for staging. That lets both source blocks remain valid until their copies finish. With 1 MiB blocks the two paths each use 3 MiB of device memory and 3 MiB of pinned RAM for payloads. The resident control needs 4 MiB on the device. These counts exclude the benchmark's reference data, CUDA context and bookkeeping.

The host timer starts before lookup and stops when the block is resident. A hit only touches metadata. Each miss transfers two full blocks. On asynchronous misses, `submit_us` measures the time through the second submission. `complete_us` includes the waits. The next request starts after both transfers finish.

Mode order rotates each round. Setup, validation and teardown are outside the measured steps. `trace_median_us` is the median of the eight-step sums across trials. Miss statistics pool the five misses per LRU trial. There is no attention kernel in this trace, so these timings say nothing about tokens per second or physical overlap with compute.
