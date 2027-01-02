"""Recompute the published CPU eviction comparison from the archived trials."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import unittest


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "eviction-01"
SIZES = (2, 128, 930, 4096, 16384)
ITERATIONS = 16384
HEADER = "slots_per_tier,mode,trial,iterations,elapsed_ns,ns_per_operation,checksum".split(",")


def trial_order():
    # One warm-up round precedes the first recorded trial.
    for trial in range(1, 8):
        offset = trial % len(SIZES)
        modes = ("touch_lookup", "lookup_only")
        for size in SIZES[offset:] + SIZES[:offset]:
            for mode in modes if trial % 2 else reversed(modes):
                yield size, mode, trial


class ArchivedEviction(unittest.TestCase):
    def read_run(self, path):
        times = defaultdict(list)
        checksums = []
        with path.open(newline="") as source:
            rows = csv.reader(source, strict=True)
            self.assertEqual(next(rows), HEADER)
            for (size, mode, trial), row in zip(trial_order(), rows, strict=True):
                self.assertEqual(row[:4], [str(size), mode, str(trial), str(ITERATIONS)])
                elapsed, per_op, checksum = row[4:]
                self.assertGreater(int(elapsed), 0)
                self.assertEqual(per_op, f"{int(elapsed) / ITERATIONS:.6f}")
                times[size, mode].append(int(elapsed))
                checksums.append(int(checksum))

                # Host/device allocations alternate, so each device index + 1
                # is even, between 2 and twice the number of slots per tier.
                weights = ITERATIONS * (ITERATIONS + 1) // 2
                self.assertTrue(2 * weights <= int(checksum) <= 2 * size * weights)
                divisor = 2 * weights if mode == "lookup_only" else 2
                self.assertEqual(int(checksum) % divisor, 0)
        return times, checksums

    def test_eviction_01(self):
        # Ratios of medians from this archive only, never a target for new runs.
        expected = {
            "a": (1.07, 12.49, 51.24, 167.05, 695.76),
            "b": (0.98, 12.21, 52.25, 165.80, 738.86),
        }
        previous = None
        for run, speedups in expected.items():
            scan, original = self.read_run(ARCHIVE / f"scan-{run}.csv")
            tree, updated = self.read_run(ARCHIVE / f"tree-{run}.csv")
            self.assertEqual(original, updated)
            if previous is not None:
                self.assertEqual(original, previous)
            previous = original
            for size, speedup in zip(SIZES, speedups, strict=True):
                with self.subTest(run=run, size=size):
                    key = size, "touch_lookup"
                    self.assertEqual(round(median(scan[key]) / median(tree[key]), 2), speedup)
