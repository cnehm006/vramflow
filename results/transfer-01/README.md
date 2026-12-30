# Experiment 01 · host and device transfers

**Question.** For a single transfer on a laptop GPU, how much do page locking and the asynchronous copy API affect the time until data is ready?

**Takeaway.** Pinned memory increased effective throughput for the 16 MiB payload in both directions. Asynchronous submission with pinned memory freed the CPU early. Switching APIs alone had little effect on the median completion time of those pinned copies. The measurements do not establish that transfers overlap model compute.

## Evidence

The two sweeps used the [same source](https://github.com/cnehm006/vramflow/tree/53b422c0f6bd9fffcd1d8f5961325fef195eca25) on an RTX 4090 Laptop GPU, driver 591.86, CUDA runtime 12.9, and Ubuntu 24.04 on WSL2. Both ran on AC power with the Windows Balanced profile. Run B used a clean clone and a fresh build using the same verified CUDA archives.

Each sweep tested three payload sizes, two memory types, two API choices and two directions. Every combination had four warm-up rounds and 24 measured rounds. All 1,152 measured rows passed verification. Each row represents [two separately checked transfers](../../docs/measurements.md).

| 16 MiB copies | Direction | Median completion A / B (ms) | p95 completion A / B (ms) | Median A / B (GB/s) |
| --- | --- | ---: | ---: | ---: |
| Pageable, sync | Host → GPU | 2.053 / 2.040 | 2.390 / 2.453 | 8.17 / 8.22 |
| Pageable, async | Host → GPU | 2.064 / 2.075 | 2.510 / 2.606 | 8.13 / 8.08 |
| Pinned, sync | Host → GPU | 1.414 / 1.415 | 1.555 / 1.518 | 11.87 / 11.86 |
| Pinned, async | Host → GPU | 1.406 / 1.384 | 1.458 / 1.488 | 11.94 / 12.12 |
| Pageable, sync | GPU → host | 2.091 / 2.057 | 2.469 / 2.482 | 8.02 / 8.16 |
| Pageable, async | GPU → host | 2.113 / 2.063 | 2.755 / 2.787 | 7.94 / 8.13 |
| Pinned, sync | GPU → host | 1.396 / 1.401 | 1.490 / 1.510 | 12.02 / 11.98 |
| Pinned, async | GPU → host | 1.390 / 1.397 | 1.441 / 1.507 | 12.07 / 12.01 |

### Why the scheduler needs a completion signal

For 16 MiB from pinned host memory, the asynchronous call returned in a median of 18.96 µs in A and 15.99 µs in B. Observed completion took 1,405.53 µs and 1,383.88 µs respectively. A future allocator must keep that source buffer alive and unchanged until the transfer completes. A consumer on another stream must wait for the copy's completion event.

Payload size matters. At 4 KiB, the same route delivered only 0.081 and 0.093 GB/s. Fixed overheads, including synchronization, matter much more at that size. Measure block sizes and batching before using the large-copy throughput to predict token latency.

### Limits

These are two serial sweeps on one machine. Device clocks were unlocked and changed between snapshots. There was no control over all background activity. With 24 trials the nearest-rank p95 is the second-largest observation, so small differences in the tail are inconclusive. No model, parallel compute, evictions or token generation were measured.

## Reproduce

Start with the [build instructions](../../README.md#run-the-transfer-benchmark) at the linked commit. Run the following at the repository root and supply your own power conditions.

```bash
python3 tools/bench.py --out runs/repeat --sizes 4096 1048576 16777216 \
    --trials 24 --warmup 4 --power-note "record AC or battery and power profile here"
```

| Run | Source data | Per-route statistics | Hardware and commands |
| --- | --- | --- | --- |
| A | [raw.csv](sweep-a/raw.csv) | [summary.csv](sweep-a/summary.csv) | [metadata.json](sweep-a/metadata.json) |
| B | [raw.csv](sweep-b/raw.csv) | [summary.csv](sweep-b/summary.csv) | [metadata.json](sweep-b/metadata.json) |
