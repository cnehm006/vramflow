# Transfer and block checks after the verification changes

We repeated the [original transfers](../transfer-01/) and [block replacements](../blocks-01/)
on the RTX 4090 Laptop GPU from a clean checkout of
[540aa84](https://github.com/cnehm006/vramflow/tree/540aa8442b739f89c87a503dee0f652da53ddd65).
All 1,152 measured transfer rows and 2,304 block requests passed.
Each transfer row includes two independently verified passes.

## What changed

The original payloads had a blind spot. At offsets 256 and 65,536 the same
256-byte sequence appeared twice. A comparison could accept data copied
from the wrong offset. The [regression test](../../tests/benchmark_pattern_test.cpp)
now swaps in a misplaced region and checks that the payload detects it.
The block benchmark also checks each requested and evicted block during
a separate replay before any warm-up. The timed steps still exclude readbacks
for verification. See the [protocol](../../docs/measurements.md) for details.

## Host to GPU, 16 MiB

| Host buffer and API | Median completion A / B (ms) | Median throughput A / B (GB/s) |
| --- | ---: | ---: |
| Pageable, blocking | 2.146 / 2.083 | 7.82 / 8.05 |
| Pageable, asynchronous | 2.150 / 2.077 | 7.80 / 8.08 |
| Pinned, blocking | 1.419 / 1.433 | 11.83 / 11.71 |
| Pinned, asynchronous | 1.438 / 1.438 | 11.67 / 11.66 |

The pinned asynchronous call returned after 20.7 and 21.7 µs at the median.
The CPU observed completion about 1.44 ms after submission. The distinction
matters for buffer reuse. Use a completion signal before overwriting the source.

[Transfer A](transfer-a/summary.csv) and [transfer B](transfer-b/summary.csv)
include both directions at 4 KiB, 1 MiB and 16 MiB. Each row summarizes 24
measurements. [Raw A](transfer-a/raw.csv) and [raw B](transfer-b/raw.csv)
include individual host and CUDA event times.

## Block replacement

Each mode saw the same requests in 24 trials. Each LRU trial had five misses.
The reported medians and nearest-rank p95s pool all 120 misses per mode.
The final column counts trials where the sum of all eight step times was
lower with queued copies than with blocking copies in the same round.

| Raw data | Median blocking → queued (µs) | Median drop | p95 blocking → queued (µs) | Faster trials |
| --- | ---: | ---: | ---: | ---: |
| [64 KiB A](blocks-a-65536/raw.csv) | 115.4 → 72.9 | 36.9% | 238.2 → 120.7 | 22 / 24 |
| [64 KiB B](blocks-b-65536/raw.csv) | 113.5 → 64.6 | 43.1% | 206.6 → 143.7 | 22 / 24 |
| [1 MiB A](blocks-a-1048576/raw.csv) | 282.3 → 227.2 | 19.5% | 430.6 → 309.8 | 22 / 24 |
| [1 MiB B](blocks-b-1048576/raw.csv) | 285.7 → 224.9 | 21.3% | 455.2 → 312.0 | 23 / 24 |

Both repeats support the earlier observation that queuing the two copies
usually reduces host-observed replacement time on this laptop. Individual
trials sometimes favor blocking. No attention kernels ran here. Timing alone
cannot establish simultaneous transfers, an inference speedup or a best block size.

## Reproduce

Use the [Release build](../../README.md#run-the-transfer-benchmark) at the
commit above. We used GCC 13.3, CUDA 12.9, driver 591.86, Ubuntu 24.04
under WSL2, AC power and the Windows Balanced profile. GPU clocks were
unlocked. Runs were sequential. Change the power note to match your setup.

```bash
note="AC, Windows Balanced. WSL2, clocks not locked."
for run in a b; do
  python3 tools/bench.py --out "runs/audit/transfer-$run" \
    --sizes 4096 1048576 16777216 --trials 24 --warmup 4 --power-note "$note"
  sizes="65536 1048576"
  if [ "$run" = b ]; then sizes="1048576 65536"; fi
  for bytes in $sizes; do
    python3 tools/block_trace.py --out "runs/audit/blocks-$run-$bytes" \
      --bytes "$bytes" --trials 24 --warmup 4 --power-note "$note"
  done
done
```

Each directory includes the command, binary digest, hardware description,
telemetry snapshots, raw samples and recomputed statistics. The test suite
rebuilds the summaries from the recorded rows. Device memory instrumentation
was unavailable because NVIDIA Compute Sanitizer could not initialize the
Windows debugger interface on this machine. Ordinary CUDA checks ran on
the GPU. AddressSanitizer and UndefinedBehaviorSanitizer covered the
CPU-only allocation and payload tests.
