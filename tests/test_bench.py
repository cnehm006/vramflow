import csv
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import bench


DEVICE = {
    "gpu": "Test GPU", "device": 0, "device_bytes": 2048, "free_bytes": 1024,
    "driver_api": 12090, "runtime": 12090, "compute_capability": "8.9",
    "async_engines": 2, "compiler": "13.3.0",
}


def csv_text(size=1000, trials=1):
    lines = ["bytes,host_memory,api,direction,trial,call_us,completion_us,event_us,verified"]
    modes = [(memory, api, direction) for memory in ("pageable", "pinned")
             for api in ("sync", "async") for direction in ("h2d", "d2h")]
    for i in range(1, trials + 1):
        for memory, api, direction in modes:
            lines.append(f"{size},{memory},{api},{direction},{i},0,{i},0,1")
        modes.append(modes.pop(0))
    return "\n".join(lines) + "\n"


class AnalyzeTests(unittest.TestCase):
    def test_statistics_and_units(self):
        rows, summary = bench.analyze(csv_text(trials=20), 1000, 20)
        self.assertEqual(len(rows), 160)
        self.assertEqual(len(summary), 8)
        first = dict(zip(bench.SUMMARY, summary[0]))
        self.assertEqual(first["completion_median_us"], 10.5)
        self.assertEqual(first["completion_p95_us"], 19)
        self.assertEqual(first["completion_mad_us"], 5)
        self.assertEqual(first["call_median_us"], 0)
        self.assertEqual(first["event_p95_us"], 0)
        self.assertAlmostEqual(first["median_GB_s"], (1 / 10 + 1 / 11) / 2)

    def test_strict_samples(self):
        lines = csv_text().splitlines()
        for broken in (
            lines[1:], lines[:-1], [*lines[:-1], lines[1]], [*lines, lines[1]],
        ):
            with self.subTest(rows=len(broken)), self.assertRaises(ValueError):
                bench.analyze("\n".join(broken), 1000, 1)
        for index, value in (
            (0, "1001"), (1, "other"), (2, "bad"), (3, "h2h"), (4, "0"),
            (4, "2"), (5, "-1"), (5, "1.1"), (6, "0"), (6, "inf"), (6, "NaN"), (7, "-1"),
            (6, "1_0"), (6, "1e-320"), (7, "1e308"), (7, "bad"), (8, "0"), (8, "1,extra"),
        ):
            fields = lines[1].split(",")
            fields[index] = value
            broken = "\n".join([lines[0], ",".join(fields), *lines[2:]])
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                bench.analyze(broken, 1000, 1)

    def test_reject_unbalanced_sweep(self):
        lines = csv_text(trials=2).splitlines()
        lines.insert(9, lines.pop())  # undo the second round's rotation
        with self.assertRaisesRegex(ValueError, "rotate"):
            bench.analyze("\n".join(lines), 1000, 2)

    def test_metadata_schema(self):
        self.assertEqual(bench.hardware(json.dumps({**DEVICE, "hostname": "private"})), DEVICE)
        for bad in ("{}", "not JSON", json.dumps(DEVICE) + "\nprivate diagnostic"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.hardware(bad)
        for field, value in (("device", 1), ("free_bytes", 2049), ("compute_capability", "unknown"),
                             ("gpu", "test\nprivate"), ("runtime", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.hardware(json.dumps({**DEVICE, field: value}))

    def test_unavailable_telemetry(self):
        with patch.object(bench, "probe", return_value="600.1, [N/A], 52, 1500, [Not Supported]"):
            self.assertEqual(bench.gpu_snapshot(), {
                "driver_version": "600.1", "power_W": None, "temperature_C": "52",
                "graphics_MHz": "1500", "memory_MHz": None,
            })
        with patch.object(bench, "probe", return_value=None):
            self.assertIsNone(bench.gpu_snapshot())


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Keep the test binary outside the checkout even when TMPDIR is inside it.
        checkout = Path(tmp.name) / "checkout"
        checkout.mkdir()
        root = patch.object(bench, "ROOT", checkout)
        root.start()
        self.addCleanup(root.stop)
        self.out = Path(tmp.name) / "results"
        self.binary = Path(tmp.name) / "test-bin"
        self.binary.write_bytes(b"test executable")
        self.args = ["--out", str(self.out), "--binary", str(self.binary),
                     "--sizes", "1000", "2000", "--trials", "1", "--warmup", "0",
                     "--power-note", "AC, balanced"]

    @patch.object(bench, "environment", return_value={"git_dirty": False})
    @patch.object(bench, "gpu_snapshot", return_value=None)
    @patch.object(bench.subprocess, "run")
    def test_complete_sweep_and_no_overwrite(self, execute, snapshot, environment):
        execute.side_effect = [
            subprocess.CompletedProcess([], 0, csv_text(size), json.dumps(DEVICE) + "\n")
            for size in (1000, 2000)
        ]
        with redirect_stdout(io.StringIO()):
            bench.main(self.args)
        self.assertEqual(snapshot.call_count, 2)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(execute.call_args.kwargs["cwd"], bench.ROOT)
        self.assertEqual(execute.call_args.args[0][1:], ["--bytes", "2000", "--trials", "1", "--warmup", "0"])
        metadata = json.loads((self.out / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["binary_sha256"], hashlib.sha256(b"test executable").hexdigest())
        self.assertEqual(metadata["power_note"], "AC, balanced")
        self.assertFalse(metadata["git_dirty"])
        self.assertEqual(metadata["commands"][0]["hardware"], DEVICE)
        self.assertEqual(metadata["commands"][0]["argv"][0], "test-bin")
        for name in ("raw.csv", "summary.csv"):
            with (self.out / name).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            self.assertEqual({row["bytes"] for row in rows}, {"1000", "2000"})
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.main(self.args)
        self.assertEqual(execute.call_count, 2)

    @patch.object(bench, "environment", return_value={})
    @patch.object(bench, "gpu_snapshot", return_value=None)
    @patch.object(bench.subprocess, "run")
    def test_failure_does_not_publish_partial_data_or_stderr(self, execute, snapshot, environment):
        execute.side_effect = [
            subprocess.CompletedProcess([], 0, csv_text(), json.dumps(DEVICE)),
            subprocess.CompletedProcess([], 1, "", "private/diagnostic\nround trip failed at byte 7\n"),
        ]
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            bench.main(self.args)
        self.assertIn("round trip failed at byte 7", stderr.getvalue())
        self.assertNotIn("private", stderr.getvalue())
        self.assertFalse((self.out / "summary.csv").exists())
        text = (self.out / "metadata.json").read_text()
        self.assertNotIn("private", text)
        self.assertNotIn("round trip failed", text)
        self.assertEqual(json.loads(text)["status"], "failed")
        self.assertEqual(json.loads(text)["commands"][-1]["exit_code"], 1)

    @patch.object(bench, "probe", return_value=None)
    def test_missing_binary_leaves_safe_failure_metadata(self, probe):
        self.binary.unlink()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.main(self.args)
        text = (self.out / "metadata.json").read_text()
        self.assertNotIn(self.binary.parent.name, text)
        meta = json.loads(text)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["failure_type"], "FileNotFoundError")
        self.assertEqual(meta["commands"][0]["argv"][0], "test-bin")
        self.assertNotIn("binary_sha256", meta)

    @patch.object(bench, "environment", return_value={})
    @patch.object(bench, "gpu_snapshot", return_value=None)
    @patch.object(bench.subprocess, "run")
    def test_rebuild_during_sweep_prevents_publication(self, execute, snapshot, environment):
        def run(argv, **kwargs):
            if argv[2] == "2000":
                self.binary.write_bytes(b"new executable")
            return subprocess.CompletedProcess(argv, 0, csv_text(int(argv[2])), json.dumps(DEVICE))

        execute.side_effect = run
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            bench.main(self.args)
        self.assertIn("executable changed", stderr.getvalue())
        self.assertEqual([p.name for p in self.out.iterdir()], ["metadata.json"])
        meta = json.loads((self.out / "metadata.json").read_text())
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["binary_sha256"], hashlib.sha256(b"test executable").hexdigest())

    @patch.object(bench, "environment", return_value={})
    @patch.object(bench, "gpu_snapshot", return_value=None)
    @patch.object(bench.subprocess, "run")
    def test_do_not_combine_different_devices(self, execute, snapshot, environment):
        execute.side_effect = [
            subprocess.CompletedProcess([], 0, csv_text(), json.dumps(DEVICE)),
            subprocess.CompletedProcess([], 0, csv_text(2000), json.dumps({**DEVICE, "gpu": "GPU B"})),
        ]
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            bench.main(self.args)
        self.assertIn("changed during sweep", stderr.getvalue())
        self.assertFalse((self.out / "raw.csv").exists())
        self.assertEqual(json.loads((self.out / "metadata.json").read_text())["status"], "failed")

    @patch.object(bench, "run")
    def test_default_and_repeated_sizes(self, run):
        for flags, sizes in (
            ([], [4096, 1048576, 16777216]),
            (["--sizes", "8192", "4096", "--sizes", "65537"], [8192, 4096, 65537]),
        ):
            with self.subTest(flags=flags), redirect_stdout(io.StringIO()):
                bench.main(["--out", str(self.out), *flags])
                self.assertEqual(run.call_args.args[0].sizes, sizes)

    @patch.object(bench, "run")
    def test_invalid_settings(self, run):
        for flags in (
            ["--sizes", "1", "1"], ["--sizes", "0"], ["--sizes", "268435457"],
            ["--sizes", "1", "--sizes", "1"], ["--sizes", "0", "--sizes", "3000"],
            ["--trials", "0"], ["--trials", "10001"], ["--warmup", "-1"], ["--warmup", "1001"],
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.main(["--out", str(self.out), *flags])
        run.assert_not_called()
        self.assertFalse(self.out.exists())
