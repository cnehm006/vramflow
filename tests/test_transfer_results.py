"""Recheck the published transfer tables on a CPU-only checkout."""

import csv
import io
import json
import unittest
from pathlib import Path

from tools import bench


class ArchivedMeasurements(unittest.TestCase):
    def test_transfer_01(self):
        root = Path(__file__).resolve().parents[1] / "results" / "transfer-01"
        for name in ("sweep-a", "sweep-b"):
            with self.subTest(run=name):
                folder = root / name
                meta = json.loads((folder / "metadata.json").read_text())
                self.assertEqual(meta["status"], "complete")
                self.assertIs(meta["git_dirty"], False)
                self.assertEqual(meta["git_sha"], "53b422c0f6bd9fffcd1d8f5961325fef195eca25")
                sizes = (4096, 1048576, 16777216)
                for size, command in zip(sizes, meta["commands"], strict=True):
                    self.assertEqual(command["exit_code"], 0)
                    self.assertEqual(command["argv"], [
                        "build/vramflow-transfer", "--bytes", str(size),
                        "--trials", "24", "--warmup", "4",
                    ])
                    self.assertEqual(command["hardware"]["gpu"], "NVIDIA GeForce RTX 4090 Laptop GPU")
                    self.assertEqual(bench.hardware(json.dumps(command["hardware"])), command["hardware"])
                for snapshot in ("gpu_before", "gpu_after"):
                    self.assertEqual(meta[snapshot]["driver_version"], "591.86")
                with (folder / "raw.csv").open(newline="") as f:
                    header, *samples = csv.reader(f)
                self.assertEqual(header, bench.RAW)
                self.assertEqual(len(samples), 576)
                expected = []
                count = 24 * len(bench.MODES)
                for index, size in enumerate(sizes):
                    buf = io.StringIO()
                    writer = csv.writer(buf)
                    writer.writerow(header)
                    writer.writerows(samples[index * count:(index + 1) * count])
                    _, groups = bench.analyze(buf.getvalue(), size, 24)
                    expected.extend(groups)
                with (folder / "summary.csv").open(newline="") as f:
                    header, *actual = csv.reader(f)
                self.assertEqual(header, bench.SUMMARY)
                self.assertEqual(len(actual), len(expected))
                for row, values in zip(actual, expected):
                    self.assertEqual(row[:5], list(map(str, values[:5])))
                    self.assertEqual(len(row), len(values))
                    for saved, computed in zip(row[5:], values[5:]):
                        self.assertAlmostEqual(float(saved), computed, places=8)
