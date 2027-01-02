# Updating recency and selecting a victim

The old block table scanned both tiers to find the least recently used
eligible GPU block. The new table updates a preallocated tournament tree on
each recency or eligibility change. Its root identifies the next victim.
This trades two indices per device slot for constant-time lookup.

With **4,096 slots per tier**, touching the oldest block and finding the next
victim fell from about **11 µs to 67 ns**. On a 64-bit host the tree at that
capacity takes 64 KiB. The improvement depends on how many slots the old
code had to examine. At two slots, either version could come out ahead.

| Slots per tier | Scan A / B (ns) | Tree A / B (ns) | Speedup A / B |
| ---: | ---: | ---: | ---: |
| 2 | 10.46 / 10.27 | 9.74 / 10.44 | 1.07× / 0.98× |
| 128 | 408.57 / 406.62 | 32.71 / 33.29 | 12.49× / 12.21× |
| 930 | 2,597.86 / 2,622.45 | 50.70 / 50.19 | 51.24× / 52.25× |
| 4,096 | 11,132.66 / 11,328.48 | 66.64 / 68.33 | 167.05× / 165.80× |
| 16,384 | 67,974.50 / 68,810.99 | 97.70 / 93.13 | 695.76× / 738.86× |

The table reports median nanoseconds per `touch_lookup` iteration over seven
trials and the ratio of unrounded medians. Individual trials vary. Each
iteration touches the oldest device block, selects the next oldest and
stores the resulting handle. Both tiers are full, with no pins or pending
moves. Each trial uses the same seeded shuffle in both builds. The benchmark
checks every index and generation after timing. The CSVs also include a
separate `lookup_only` loop repeating the same query without any updates.

This is CPU bookkeeping in `BlockTable`. The timer excludes allocation,
locking, moving bytes and running the model. The synchronous inference
adapter uses host slots only and never calls `lru_device()`. Workloads with
many touches and few evictions pay extra index maintenance for little benefit.

## Reproduce

We ran the same [benchmark source](../../benchmarks/eviction.cpp) with
GCC 13.3 and CMake 3.28.3 in Ubuntu 24.04 under WSL2 on an i9-14900HX,
AC power, Windows Balanced, clocks unlocked. The process ran on logical
CPU 2. The scan and tree binaries used separate Release builds with no LTO.
Run from the repository root with both revisions available in Git.

```bash
set -eu
dest=$(mktemp -d)
for version in scan tree; do
  if [ "$version" = scan ]; then
    rev=d853b14aa17e3722f234a134410cb3ab81387a72
  else
    rev=77afa671e88904268c7331d0d56f5b522e4e2b22
  fi
  mkdir "$dest/$version"
  git archive "$rev" | tar -x -C "$dest/$version"
  cmake -S "$dest/$version" -B "$dest/build-$version" -G Ninja \
    -DVRAMFLOW_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$dest/build-$version" --target vramflow-eviction
done
for run in scan-a tree-a tree-b scan-b; do
  taskset -c 2 "$dest/build-${run%-*}/vramflow-eviction" \
    --trials 7 --iterations 16384 --warmup 1 > "$dest/$run.csv"
done
python3 - "$dest" <<'PY'
import csv, statistics, sys
from pathlib import Path

for run in ("a", "b"):
    def load(variant):
        with (Path(sys.argv[1]) / f"{variant}-{run}.csv").open() as f:
            return [r for r in csv.DictReader(f) if r["mode"] == "touch_lookup"]
    scan, tree = load("scan"), load("tree")
    def keys(rows):
        return [(r["slots_per_tier"], r["trial"], r["iterations"], r["checksum"]) for r in rows]
    assert len(scan) == 35 and keys(scan) == keys(tree)
    for size in (2, 128, 930, 4096, 16384):
        old, new = [statistics.median(int(r["elapsed_ns"]) for r in rows
                    if int(r["slots_per_tier"]) == size) for rows in (scan, tree)]
        print(run, size, f"{old / new:.2f}x")
PY
```

Raw samples in execution order are [scan A](scan-a.csv), [tree A](tree-a.csv),
[tree B](tree-b.csv) and [scan B](scan-b.csv). All 280 rows passed.
The [archive test](../../tests/test_eviction_results.py) checks the trial order,
paired checksums, elapsed times and reported speedups. The [allocator
tests](../../tests/block_table_test.cpp) exercise pins, cancellation and slot reuse
separately.
