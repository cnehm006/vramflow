# Host and GPU transfers on an RTX 4090 Laptop GPU

For a 16 MiB upload, pinning the host buffer brought median completion time down from about 2.1 ms to 1.4 ms. The same pattern held for downloads.

Once the buffer was pinned, switching to `cudaMemcpyAsync` barely changed how long the copy took. What changed was how soon the CPU could get back to work.

## Comparing the two runs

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

In run A, the median asynchronous call for a 16 MiB upload from pinned memory returned after 18.96 µs. Including the wait for the stream, the median was 1,405.53 µs. Run B gave a similar result at 15.99 µs and 1,383.88 µs.

Returning the buffer to the pool as soon as the call returns would let another request overwrite it while the copy is still in flight. The allocator needs to keep that buffer intact until the copy finishes. If another stream reads the destination, it needs to wait on the copy's completion event too.

### Small copies

At 4 KiB, the same route delivered just 0.081 and 0.093 GB/s. Fixed costs such as synchronization take up a larger share of the time at that size. Before choosing a KV block size, it’s worth comparing a batch of small copies with one larger transfer of the same data.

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
