import csv
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import block_trace


def trace(trials=1):
    lines = ["mode,trial,step,block,hit,victim,submit_us,complete_us,bytes_moved"]
    requests = (0, 2, 2, 3, 1, 1, 0, 2)
    victims = ("", "1", "", "0", "2", "", "3", "1")
    modes = ["async_lru", "gpu_only", "sync_lru"]
    for trial in range(1, trials + 1):
        for mode in modes:
            miss = 5 * (trial - 1)
            for step, block in enumerate(requests, 1):
                victim = "" if mode == "gpu_only" else victims[step - 1]
                if victim:
                    miss += 1
                submit = miss / 2 if victim and mode == "async_lru" else ""
                lines.append(f"{mode},{trial},{step},{block},{int(not victim)},{victim},"
                             f"{submit},{miss if victim else 1},{128 if victim else 0}")
        modes.append(modes.pop(0))
    return "\n".join(lines) + "\n"


class BlockTraceTests(unittest.TestCase):
    def test_archived_traces(self):
        self.check_traces("blocks-01", "", "7cd2e6fb6be85aa84168800aa82da9b721a14b5a")

    def test_audit_traces(self):
        self.check_traces("audit-01", "blocks-", "540aa8442b739f89c87a503dee0f652da53ddd65",
                          "3b4e57d5a67c11e3fc92d0340ba565c5d066f9d707cb55c88cfd5f543133a0e7")

    def test_kv_block_traces(self):
        self.check_traces("kv-block-01", "blocks-", "5718672fa15632842e0a19a7c8d8e91e12d82a71",
                          "943346f5c8397ff8ae641d93b1555b0bc9290e02d8a8373e9ac0761bf489de10",
                          sizes=(393216,))

    def test_profiled_copy_intervals(self):
        path = Path(__file__).resolve().parents[1] / "results/kv-block-01/overlap.csv"
        with path.open(newline="") as f:
            rows = list(csv.reader(f))[1:]
        self.assertEqual(len(rows), 15)
        for index, row in enumerate(rows, 1):
            pair, d0, d1, h0, h1, overlap = map(int, row)
            self.assertEqual(pair, index)
            self.assertEqual(min(d0, h0), 0)
            self.assertLess(d0, d1)
            self.assertLess(h0, h1)
            self.assertEqual(overlap, max(0, min(d1, h1) - max(d0, h0)))
            self.assertEqual(overlap, 0)

    def check_traces(self, archive, prefix, commit, digest=None, sizes=(65536, 1048576)):
        root = Path(__file__).resolve().parents[1] / "results" / archive
        for size in sizes:
            for run in ("a", "b"):
                folder = root / f"{prefix}{run}-{size}"
                with self.subTest(folder=folder.name):
                    metadata = json.loads((folder / "metadata.json").read_text())
                    self.assertIs(metadata["git_dirty"], False)
                    self.assertEqual(metadata["git_sha"], commit)
                    if digest:
                        self.assertEqual(metadata["status"], "complete")
                        self.assertEqual(metadata["exit_code"], 0)
                        self.assertEqual(metadata["binary_sha256"], digest)
                    self.assertEqual(metadata["argv"], [
                        "build/vramflow-block-trace", "--bytes", str(size),
                        "--trials", "24", "--warmup", "4",
                    ])
                    hardware = block_trace.bench.hardware(json.dumps(metadata["hardware"]))
                    self.assertEqual(hardware["gpu"], "NVIDIA GeForce RTX 4090 Laptop GPU")
                    for snapshot in ("gpu_before", "gpu_after"):
                        self.assertEqual(metadata[snapshot]["driver_version"], "591.86")
                    _, computed = block_trace.analyze((folder / "raw.csv").read_text(), size, 24)
                    with (folder / "summary.csv").open(newline="") as f:
                        header, *saved = csv.reader(f)
                    self.assertEqual(header, block_trace.SUMMARY)
                    self.assertEqual(len(saved), len(computed))
                    for actual, expected in zip(saved, computed, strict=True):
                        self.assertEqual(actual[:5], [str(x) for x in expected[:5]])
                        for cell, value in zip(actual[5:], expected[5:], strict=True):
                            if value is None:
                                self.assertEqual(cell, "")
                            else:
                                self.assertAlmostEqual(float(cell), value, places=8)

    def test_miss_stats_exclude_hits_and_totals_include_them(self):
        rows, summary = block_trace.analyze(trace(4), 64, 4)
        self.assertEqual(len(rows), 96)
        self.assertEqual(summary, [
            ["gpu_only", 64, 4, 0, 0, None, None, None, 8],
            ["sync_lru", 64, 4, 5, 640, 10.5, 19, None, 55.5],
            ["async_lru", 64, 4, 5, 640, 10.5, 19, 5.25, 55.5],
        ])

    def test_bad_request_or_time(self):
        lines = trace().splitlines()
        for broken in (lines[:-1], [*lines, lines[-1]], lines[:9] + lines[1:9] + lines[17:]):
            with self.assertRaises(ValueError):
                block_trace.analyze("\n".join(broken), 64, 1)
        for index, value in (
            (0, "gpu_only"), (1, "2"), (2, "3"), (3, "0"), (4, "1"), (5, "0"),
            (6, ""), (6, "-1"), (6, "1.1"), (6, "NaN"), (7, "-1"), (7, "inf"), (8, "64"),
            (7, "1_0"), (7, "1e308"),
        ):
            row = lines[2].split(",")
            row[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                block_trace.analyze("\n".join(lines[:2] + [",".join(row)] + lines[3:]), 64, 1)

    def test_reject_zero_duration_misses_and_lost_rotation(self):
        with self.assertRaisesRegex(ValueError, "completion"):
            block_trace.analyze(trace().replace("0.5,1,128", "0,0,128"), 64, 1)
        lines = trace(2).splitlines()
        with self.assertRaisesRegex(ValueError, "rotate"):
            block_trace.analyze("\n".join(lines[:25] + lines[-8:] + lines[25:-8]), 64, 2)

    @patch.object(block_trace.bench, "environment", return_value={"git_dirty": False})
    @patch.object(block_trace.bench, "gpu_snapshot", return_value=None)
    @patch.object(block_trace.bench.subprocess, "run")
    def test_publish_only_verified_output(self, execute, snapshot, environment):
        device = {
            "gpu": "Test GPU", "device": 0, "device_bytes": 2048, "free_bytes": 1024,
            "driver_api": 12090, "runtime": 12090, "compute_capability": "8.9",
            "async_engines": 2, "compiler": "13.3.0",
        }
        with tempfile.TemporaryDirectory() as temp, patch.object(block_trace.bench, "ROOT", Path(temp)):
            binary = Path(temp) / "other-build/vramflow-block-trace"
            binary.parent.mkdir()
            binary.write_bytes(b"test executable")
            out = Path(temp) / "test"
            argv = ["--out", str(out), "--binary", "other-build/vramflow-block-trace",
                    "--bytes", "64", "--trials", "1", "--warmup", "0"]
            for proc in [subprocess.CompletedProcess([], 1, "", "private diagnostic"),
                         subprocess.CompletedProcess([], 0, "", json.dumps(device))]:
                execute.return_value = proc
                failed = Path(temp) / f"failed-{proc.returncode}"
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    block_trace.main(["--out", str(failed), *argv[2:]])
                self.assertEqual([p.name for p in failed.iterdir()], ["metadata.json"])
                text = (failed / "metadata.json").read_text()
                self.assertNotIn("private diagnostic", text)
                meta = json.loads(text)
                self.assertEqual(meta["status"], "failed")
                self.assertEqual(meta["exit_code"], proc.returncode)
                self.assertEqual(meta["argv"], argv[3:])
            execute.return_value = subprocess.CompletedProcess([], 0, trace(), json.dumps(device))
            with redirect_stdout(io.StringIO()):
                block_trace.main(argv)
            meta = json.loads((out / "metadata.json").read_text())
            self.assertEqual(meta["status"], "complete")
            self.assertRegex(meta["binary_sha256"], r"^[a-f0-9]{64}$")
            self.assertEqual(meta["hardware"], device)
            self.assertEqual(meta["argv"], argv[3:])
            self.assertEqual(execute.call_args.args[0][0], binary.resolve())
            self.assertEqual((out / "raw.csv").read_text(), trace())
            self.assertEqual(len((out / "summary.csv").read_text().splitlines()), 4)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                block_trace.main(argv)
            self.assertEqual(execute.call_count, 3)
