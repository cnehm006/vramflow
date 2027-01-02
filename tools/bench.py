"""Run one serial CUDA transfer sweep and preserve verified measurements."""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
RAW = "bytes,host_memory,api,direction,trial,call_us,completion_us,event_us,verified".split(",")
SUMMARY = RAW[:4] + [
    "trials", "call_median_us", "call_p95_us", "completion_median_us",
    "completion_p95_us", "event_median_us", "event_p95_us", "completion_mad_us", "median_GB_s",
]
MODES = tuple(product(("pageable", "pinned"), ("sync", "async"), ("h2d", "d2h")))
HARDWARE = (
    "gpu", "device", "device_bytes", "free_bytes", "driver_api", "runtime",
    "compute_capability", "async_engines", "compiler",
)


def summarize(size, mode, samples):
    calls, completions, events = zip(*samples)
    row = [size, *mode, len(samples)]
    for values in (calls, completions, events):
        row.extend([median(values), sorted(values)[math.ceil(0.95 * len(values)) - 1]])
    center = median(completions)
    row.append(median(abs(t - center) for t in completions))
    row.append(median(size / t / 1000 for t in completions))
    return row


def duration(text):
    # Both executables emit unsigned fixed-point microseconds. A 64-bit
    # whole part needs at most 20 digits, with up to six fractional digits.
    # float() alone accepts underscores, exponents and underflow to zero.
    if not re.fullmatch(r"[0-9]{1,20}(?:\.[0-9]{1,6})?", text):
        raise ValueError("invalid timing format")
    return float(text)


def check_rotation(first_round, index, modes, trial, mode):
    # Warm-ups determine which mode starts the first recorded round.
    round_index, offset = divmod(index, modes)
    if trial != str(round_index + 1):
        raise ValueError("trial out of order")
    if not round_index:
        first_round.append(mode)
    elif mode != first_round[(offset + round_index) % modes]:
        raise ValueError("mode order did not rotate")


def analyze(text, size, trials):
    reader = csv.reader(io.StringIO(text), strict=True)
    if next(reader, None) != RAW:
        raise ValueError("unexpected CSV header")
    groups = {mode: {} for mode in MODES}
    rows = []
    first_round = []
    for row in reader:
        if len(row) != len(RAW) or row[0] != str(size) or row[-1] != "1":
            raise ValueError("malformed, wrong-size or unverified sample")
        mode = tuple(row[1:4])
        trial = row[4]
        if mode not in groups or trial in groups[mode]:
            raise ValueError("unexpected or duplicate trial")
        check_rotation(first_round, len(rows), len(MODES), trial, mode)
        times = tuple(map(duration, row[5:8]))
        call, completed, _ = times
        if call > completed or not completed:
            raise ValueError("invalid timing")
        groups[mode][trial] = times
        rows.append(row)
    if len(rows) != trials * len(MODES):
        raise ValueError("missing trials")
    return rows, [summarize(size, mode, data.values()) for mode, data in groups.items()]


def probe(*cmd):
    """Optional metadata probes never save diagnostics, which can include private paths."""
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def environment():
    git = ("git", "-c", "core.filemode=false")
    sha = probe(*git, "rev-parse", "--verify", "HEAD")
    status = probe(*git, "status", "--porcelain")
    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME")
    except (AttributeError, OSError):
        os_name = platform.system()
    try:
        cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((line.split(":", 1)[1].strip() for line in cpu_info if line.startswith("model name")), None)
    except OSError:
        cpu = None
    return {
        "git_sha": sha, "git_dirty": None if status is None else bool(status),
        "os": os_name, "kernel_release": platform.release(), "cpu": cpu,
        "python": platform.python_version(),
    }


def gpu_snapshot():
    fields = "driver_version,power.draw,temperature.gpu,clocks.current.graphics,clocks.current.memory"
    data = probe("nvidia-smi", "--id=0", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
    if not data:
        return None
    values = [value.strip() for value in data.split(",")]
    names = ("driver_version", "power_W", "temperature_C", "graphics_MHz", "memory_MHz")
    if len(values) != len(names):
        return None
    return {
        key: value if re.fullmatch(r"[\d.]+", value) else None
        for key, value in zip(names, values)
    }


def hardware(stderr):
    data = json.loads(stderr)
    if not isinstance(data, dict) or not all(key in data for key in HARDWARE):
        raise ValueError("missing hardware metadata")
    # Record only the benchmark's documented fields, never arbitrary stderr or extra keys.
    result = {key: data[key] for key in HARDWARE}
    for key, value in result.items():
        if key in ("gpu", "compiler", "compute_capability"):
            if not isinstance(value, str) or not value.strip() or not value.isprintable():
                raise ValueError("invalid hardware description")
        elif type(value) is not int or value < 0:
            raise ValueError("invalid hardware metadata")
    if result["device"] != 0 or not result["device_bytes"] or result["free_bytes"] > result["device_bytes"]:
        raise ValueError("inconsistent device or memory capacity")
    if not re.fullmatch(r"[0-9]+\.[0-9]+", result["compute_capability"]):
        raise ValueError("invalid compute capability")
    return result


def write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def binary_digest(binary):
    digest = hashlib.sha256()
    with binary.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_binary(binary, metadata):
    if binary_digest(binary) != metadata["binary_sha256"]:
        raise ValueError("benchmark executable changed during measurement")


@contextmanager
def recording(out, binary, power_note, **settings):
    """Keep a public-safe audit trail even when launch or validation fails."""
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        **environment(), **settings,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "power_note": power_note,
        "status": "failed",
        "gpu_before": gpu_snapshot(),
    }
    try:
        metadata["binary_sha256"] = binary_digest(binary)
        yield metadata
        metadata["status"] = "complete"
    except Exception as exc:
        # Messages can contain private paths, machine names or raw stderr.
        metadata["failure_type"] = type(exc).__name__
        raise
    finally:
        metadata["gpu_after"] = gpu_snapshot()
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        with (out / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
            stream.write("\n")


def execute(binary, record):
    flags = record["argv"][1:]
    proc = subprocess.run([binary, *flags], cwd=ROOT, capture_output=True, text=True)
    record["exit_code"] = proc.returncode
    if proc.returncode:
        detail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "no diagnostic"
        raise ValueError(f"{binary.name} {' '.join(flags)} failed (exit {proc.returncode}): {detail}")
    record["hardware"] = hardware(proc.stderr)
    return proc.stdout


def executable(path):
    binary = (ROOT / path).resolve()
    public_name = binary.relative_to(ROOT).as_posix() if binary.is_relative_to(ROOT) else binary.name
    return binary, public_name


def run(args):
    raw, summary = [], []
    binary, public_binary = executable(args.binary)
    commands = [
        {"argv": [public_binary, "--bytes", str(size), "--trials", str(args.trials),
                  "--warmup", str(args.warmup)]}
        for size in args.sizes
    ]
    methods = {
        "p95": "nearest rank, ceil(0.95 * trials)",
        "completion_mad_us": "unscaled median absolute deviation from median completion time",
        "median_GB_s": "median of one-way bytes / completion_us / 1000, decimal GB/s",
        "null": "unavailable",
    }
    with recording(args.out, binary, args.power_note, commands=commands, methods=methods) as metadata:
        for size, record in zip(args.sizes, commands):
            rows, stats = analyze(execute(binary, record), size, args.trials)
            if any(record["hardware"][key] != commands[0]["hardware"][key]
                   for key in HARDWARE if key != "free_bytes"):
                raise ValueError("benchmark device or build changed during sweep")
            raw.extend(rows)
            summary.extend(stats)
        check_binary(binary, metadata)
        write_csv(args.out / "raw.csv", RAW, raw)
        write_csv(args.out / "summary.csv", SUMMARY, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--binary", type=Path, default=Path("build/vramflow-transfer"),
                        help="benchmark executable relative to the repository root")
    default_sizes = [4096, 1048576, 16777216]
    parser.add_argument("--sizes", type=int, nargs="+", action="extend",
                        help=f"distinct transfer sizes in bytes, 1..268435456, repeatable (default: {default_sizes})")
    parser.add_argument("--trials", type=int, default=20, help="measured samples per configuration, 1..10000")
    parser.add_argument("--warmup", type=int, default=4, help="discarded iterations per configuration, 0..1000")
    parser.add_argument("--power-note", default="unspecified", help="public-safe power conditions, no identifiers")
    args = parser.parse_args(argv)
    if args.sizes is None:
        args.sizes = default_sizes
    if not all(1 <= size <= 268435456 for size in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        parser.error("sizes must be distinct and in 1..268435456 bytes")
    if not 1 <= args.trials <= 10000 or not 0 <= args.warmup <= 1000:
        parser.error("expected 1..10000 trials and 0..1000 warmups")
    try:
        run(args)
    except FileExistsError:
        parser.error("output already exists, choose a new --out directory")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Saved {len(args.sizes) * len(MODES) * args.trials} verified samples and summaries.")


if __name__ == "__main__":
    main()
