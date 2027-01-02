"""Replay the block store benchmark and check each replacement against a two-slot LRU."""

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import bench
else:
    import bench


RAW = "mode,trial,step,block,hit,victim,submit_us,complete_us,bytes_moved".split(",")
SUMMARY = [
    "mode", "block_bytes", "trials", "misses_per_trace", "bytes_moved_per_trace",
    "miss_complete_median_us", "miss_complete_p95_us", "miss_submit_median_us", "trace_median_us",
]
MODES = ("gpu_only", "sync_lru", "async_lru")
REQUESTS = (0, 2, 2, 3, 1, 1, 0, 2)


def analyze(text, size, trials):
    reader = csv.reader(io.StringIO(text), strict=True)
    if next(reader, None) != RAW:
        raise ValueError("unexpected trace header")
    rows = list(reader)
    width = len(REQUESTS)
    if len(rows) != len(MODES) * trials * width:
        raise ValueError("wrong number of trace rows")

    # The executable rotates mode order, keeping the eight requests of each trial together.
    traces = {mode: {} for mode in MODES}
    first_round = []
    for offset in range(0, len(rows), width):
        mode, trial = rows[offset][:2]
        if mode not in traces or trial in traces[mode]:
            raise ValueError("unexpected mode or trial")
        bench.check_rotation(first_round, offset // width, len(MODES), trial, mode)
        traces[mode][trial] = rows[offset:offset + width]

    summary = []
    for mode, runs in traces.items():
        totals, misses, submits = [], [], []
        for trial, trace in runs.items():
            resident = [0, 1, 2, 3] if mode == "gpu_only" else [0, 1]
            elapsed = []
            for step, (row, block) in enumerate(zip(trace, REQUESTS), 1):
                hit = block in resident
                victim = "" if hit else str(resident.pop(0))
                if hit:
                    resident.remove(block)
                resident.append(block)
                expected = [mode, trial, str(step), str(block), str(int(hit)), victim]
                moved = 0 if hit else 2 * size
                if len(row) != len(RAW) or row[:6] != expected or row[-1] != str(moved):
                    raise ValueError(f"invalid replacement at {mode} trial {trial} step {step}")
                complete = bench.duration(row[7])
                if not hit and not complete:
                    raise ValueError("invalid completion time")
                if not hit and mode == "async_lru":
                    submit = bench.duration(row[6])
                    if submit > complete:
                        raise ValueError("invalid submission time")
                    submits.append(submit)
                elif row[6]:
                    raise ValueError("unexpected submission time")
                elapsed.append(complete)
                if not hit:
                    misses.append(complete)
            totals.append(math.fsum(elapsed))

        count = len(misses) // trials
        summary.append([
            mode, size, trials, count, 2 * size * count,
            median(misses) if misses else None,
            sorted(misses)[math.ceil(0.95 * len(misses)) - 1] if misses else None,
            median(submits) if submits else None, median(totals),
        ])
    return rows, summary


def run(args):
    binary, public_binary = bench.executable(args.binary)
    command = [public_binary, "--bytes", str(args.bytes), "--trials",
               str(args.trials), "--warmup", str(args.warmup)]
    methods = {
        "miss_p95": "nearest rank across all measured misses in each mode",
        "trace_median_us": "median of summed request completion times per trial, including hits",
        "empty_fields": "no applicable observations",
    }
    with bench.recording(args.out, binary, args.power_note, argv=command, methods=methods) as metadata:
        rows, summary = analyze(bench.execute(binary, metadata), args.bytes, args.trials)
        bench.check_binary(binary, metadata)
        bench.write_csv(args.out / "raw.csv", RAW, rows)
        bench.write_csv(args.out / "summary.csv", SUMMARY, summary)
    print(f"Saved {len(rows)} verified block requests.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--binary", type=Path, default=Path("build/vramflow-block-trace"),
                        help="trace executable relative to the repository root")
    parser.add_argument("--bytes", type=int, default=1048576, help="bytes per block")
    parser.add_argument("--trials", type=int, default=24, help="measured trials per mode")
    parser.add_argument("--warmup", type=int, default=4, help="discarded trials per mode")
    parser.add_argument("--power-note", default="unspecified", help="public-safe power conditions")
    args = parser.parse_args(argv)
    if not (1 <= args.bytes <= 16 << 20 and 1 <= args.trials <= 1000 and 0 <= args.warmup <= 100):
        parser.error("expected 1..16777216 bytes, 1..1000 trials and 0..100 warmups")
    try:
        run(args)
    except FileExistsError:
        parser.error("output already exists, choose a new --out directory")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
