# How long does it take to replace a block?

For 1 MiB blocks on an RTX 4090 Laptop GPU, queuing both copies before waiting reduced median miss latency by **22.0% in run A and 18.2% in run B**. Both paths moved the same bytes and evicted the same blocks.

One miss requires two copies. The GPU sends the least recently used block to pinned RAM and fetches the requested block from RAM. The blocking path waits for the first copy before starting the second. The queued path submits both on separate CUDA streams, then waits for both events. Timing starts before lookup and ends when the replacement is ready.

| Block size | Run | Blocking median | Queued median | Blocking p95 | Queued p95 | Median time to queue both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64 KiB | A | 101.2 µs | 55.5 µs | 162.6 µs | 92.7 µs | 12.6 µs |
| 64 KiB | B | 111.8 µs | 84.4 µs | 233.2 µs | 131.8 µs | 15.5 µs |
| 1 MiB | A | 274.4 µs | 214.1 µs | 421.0 µs | 259.0 µs | 13.8 µs |
| 1 MiB | B | 267.7 µs | 219.0 µs | 368.5 µs | 294.4 µs | 14.1 µs |

The smaller transfers varied more between runs. For 64 KiB the reduction in median miss time ranged from 24.5% to 45.1%. Two runs on one laptop are too few to choose a block size. The percentages use the unrounded medians in the CSV files.

## What was checked

Each trial replayed eight requests for four blocks. The LRU paths held two blocks on each tier, with a spare slot on each side for incoming data. Both had three hits and five misses, evicting blocks `1, 0, 2, 3, 1`. For 1 MiB blocks that amounts to 10 MiB of traffic per trial. The GPU-only control used four device slots and had eight hits. A hit here only updates the block directory.

The C++ replay checked slot counts after each request and compared every block with its original bytes after each trial. The Python analysis recomputed the eviction order. All 2,304 measured requests passed across four sweeps, three modes and 24 trials per mode. Each table entry summarizes 120 misses. Four warm-up trials per mode were verified and discarded.

This measures host-observed replacement latency. Different submission and synchronization costs can affect the result. The test cannot tell how much time the two transfers spent running simultaneously. It includes no attention kernels and gives no estimate of token latency.

## Reproduce

The [benchmark commit](https://github.com/cnehm006/vramflow/tree/7cd2e6fb6be85aa84168800aa82da9b721a14b5a) was built in Release mode with GCC 13.3 and CUDA 12.9 on Ubuntu 24.04 under WSL2. Driver 591.86, AC power, Windows Balanced profile, clocks unlocked. Follow the [build instructions](../../README.md#run-the-transfer-benchmark) and run from the repository root. Change the power note to match your machine.

```bash
for run in a-65536 a-1048576 b-1048576 b-65536; do
  python3 tools/block_trace.py --out "runs/repeat-$run" --bytes "${run#*-}" \
    --trials 24 --warmup 4 --power-note "AC, Windows Balanced. WSL2, clocks not locked."
done
```

| Execution order | Requests | Per-mode timings | Run conditions |
| --- | --- | --- | --- |
| 64 KiB A | [Raw](a-65536/raw.csv) | [Summary](a-65536/summary.csv) | [Metadata](a-65536/metadata.json) |
| 1 MiB A | [Raw](a-1048576/raw.csv) | [Summary](a-1048576/summary.csv) | [Metadata](a-1048576/metadata.json) |
| 1 MiB B | [Raw](b-1048576/raw.csv) | [Summary](b-1048576/summary.csv) | [Metadata](b-1048576/metadata.json) |
| 64 KiB B | [Raw](b-65536/raw.csv) | [Summary](b-65536/summary.csv) | [Metadata](b-65536/metadata.json) |

See the [trace protocol](../../docs/measurements.md#block-replacement-trace) for the timing boundaries. The [archive test](../../tests/test_block_trace.py) reconstructs each summary without a GPU.
