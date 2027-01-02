"""Replay the block store benchmark and check each replacement against a two-slot LRU."""

import argparse
import csv
import io
import json
import math
import subprocess
from datetime import datetime, timezone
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
    for offset in range(0, len(rows), width):
        mode, trial = rows[offset][:2]
        if mode not in traces or trial != str(offset // (width * len(MODES)) + 1) or trial in traces[mode]:
            raise ValueError("unexpected mode or trial")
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
                complete = float(row[7])
                if not math.isfinite(complete) or complete < 0:
                    raise ValueError("invalid completion time")
                if not hit and mode == "async_lru":
                    submit = float(row[6])
                    if not 0 <= submit <= complete:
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
    if args.out.exists():
        raise FileExistsError(args.out)
    command = ["build/vramflow-block-trace", "--bytes", str(args.bytes), "--trials",
               str(args.trials), "--warmup", str(args.warmup)]
    metadata = {
        **bench.environment(), "argv": command, "power_note": args.power_note,
        "gpu_before": bench.gpu_snapshot(), "started_utc": datetime.now(timezone.utc).isoformat(),
        "methods": {
            "miss_p95": "nearest rank across all measured misses in each mode",
            "trace_median_us": "median of summed request completion times per trial, including hits",
            "empty_fields": "no applicable observations",
        },
    }
    proc = subprocess.run(command, cwd=bench.ROOT, text=True, capture_output=True)
    if proc.returncode:
        detail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "no diagnostic"
        raise ValueError(f"trace failed (exit {proc.returncode}): {detail}")
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["gpu_after"] = bench.gpu_snapshot()
    metadata["hardware"] = bench.hardware(proc.stderr)
    rows, summary = analyze(proc.stdout, args.bytes, args.trials)
    args.out.mkdir(parents=True)
    bench.write_csv(args.out / "raw.csv", RAW, rows)
    bench.write_csv(args.out / "summary.csv", SUMMARY, summary)
    with (args.out / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(rows)} verified block requests.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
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
