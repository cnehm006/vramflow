# Replacing a 384 KiB cache block

A [full layer block](../../docs/decisions.md#measure-the-transfer-path-before-designing-eviction)
in the SmolLM2-135M check occupies 393,216 bytes. We replayed the same
[eight requests](../../docs/measurements.md#block-replacement-trace) using
synthetic data of that size. Each miss moves 384 KiB out and 384 KiB in.
Both LRU modes have three slots per tier, including one spare.

## How long did the caller wait?

Each row covers 24 trials per mode, with five misses per trial. The median
and nearest-rank p95 pool 120 misses per mode. All times are in µs.

| Raw requests | Blocking median | Queued median | Reduction | Blocking p95 | Queued p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A](blocks-a-393216/raw.csv) | 151.51 | 105.75 | 30.2% | 264.33 | 141.34 |
| [B](blocks-b-393216/raw.csv) | 205.19 | 158.22 | 22.9% | 300.37 | 185.65 |

The sum of all eight request times was lower with queued copies in 24 of 24
paired trials in each run. Mode order rotated. Absolute times varied across
runs. For example, [run B](blocks-b-393216/metadata.json) started with a GPU
memory clock of 810 MHz and ended at 9,000 MHz. Those snapshots cannot tell
us the clock during each miss. Two runs on one machine give limited evidence
about the size of the gain.

In the separate transfer sweep, a pinned asynchronous host-to-device call
returned after a median of **7.75 µs** in [A](transfer-a/summary.csv) and
**8.91 µs** in [B](transfer-b/summary.csv). The host observed completion
after **77.97 µs** and **80.79 µs** respectively, measured from submission.
The host must keep the source buffer intact until the copy completes.

## Did the copies overlap?

In a separate Nsight Systems 2025.6.1 capture, the GPU ran the outbound and
inbound copies on different streams. **None of the 15 pairs overlapped**
in the recorded GPU intervals. Five pairs came from the verification replay
and ten from two more trials. The [relative timestamps](overlap.csv) start
each pair at zero. The [query](overlap.sql) pairs calls by submission order
and measures the intersection of their GPU intervals.

This rules out assuming that two streams imply simultaneous transfers.
Queuing changes when the host waits. The profile cannot isolate the cause
of the difference in the uninstrumented runs. No attention kernels ran here,
so these numbers cannot establish a token latency improvement.

## Reproduce

Build [5718672](https://github.com/cnehm006/vramflow/tree/5718672fa15632842e0a19a7c8d8e91e12d82a71)
in [Release mode](../../README.md#run-the-transfer-benchmark). We used an
RTX 4090 Laptop GPU, driver 591.86, CUDA 12.9, GCC 13.3 and Ubuntu 24.04
under WSL2. Adjust the power note for your machine. Run each command alone.

```bash
note="AC, Windows Balanced. WSL2, clocks not locked."
for run in a b; do
  python3 tools/bench.py --out "runs/transfer-$run" --sizes 393216 \
    --warmup 4 --trials 24 --power-note "$note"
  python3 tools/block_trace.py --out "runs/blocks-$run-393216" --bytes 393216 \
    --warmup 4 --trials 24 --power-note "$note"
done
```

The original sessions also repeated the earlier transfer sizes and the
64 KiB and 1 MiB traces between runs. This archive contains only the new
384 KiB cases. Tests recompute all 22 summaries from 1,536 measured rows.

Separately, [Compute Sanitizer](../../README.md#check-gpu-memory-use)
2025.2.1 reported zero errors in eight Memcheck and eight Initcheck runs
on this build. Memcheck reported zero leaked bytes in each run. The
[CPU fault tests](../../tests/block_store_fault_test.cpp) inject errors
in the CUDA calls so cleanup can be tested without provoking a GPU failure.

To reproduce just the diagnostic capture, use
[Nsight Systems](https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html)
and the SQLite CLI. Run the query from the current checkout against the
export. Keep raw profiler reports local because they can contain identifiers.

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite \
  --output=build/trace384 ./build/vramflow-block-trace --bytes 393216 --warmup 0 --trials 2
sqlite3 -header -csv build/trace384.sqlite < results/kv-block-01/overlap.sql
```
