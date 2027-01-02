"""Recheck the published inference comparison without PyTorch or a GPU."""

import csv
from itertools import permutations, product
import json
from pathlib import Path
import unittest


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "inference-01" / "validation.json"


class InferenceResults(unittest.TestCase):
    def test_inference_01(self):
        run = json.loads(ARCHIVE.read_text(encoding="utf-8"))
        self.assertEqual(run["status"], "passed")
        self.assertIs(run["git_dirty"], False)
        self.assertEqual(run["git_sha"], "db2af9fd0ba750271ecd7fcd3785a8ab5057a345")
        self.assertEqual(run["suite"], "full")
        self.assertEqual(run["model"], "HuggingFaceTB/SmolLM2-135M")
        self.assertEqual(run["revision"], "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
        self.assertEqual(run["dtype"], "float32")
        self.assertEqual(run["atol"], 0.002)
        for name, expected in (("block_tokens", 256), ("prefill_tokens", 1024),
                               ("steps", 8), ("vocab_size", 49152)):
            self.assertIs(type(run[name]), int)
            self.assertEqual(run[name], expected)

        self.assertCountEqual(
            [(case["prompt_tokens"], case["batch"]) for case in run["cases"]],
            [(255, 2), (2048, 1), (4096, 1), (8184, 1)],
        )
        for case in run["cases"]:
            with self.subTest(prompt=case["prompt_tokens"], batch=case["batch"]):
                self.check_copies(case)
                self.check_predictions(case, run["atol"])

    def check_copies(self, case):
        for name in ("prompt_tokens", "batch", "blocks_written", "blocks_read", "block_bytes"):
            self.assertIs(type(case[name]), int)
        prompt = case["prompt_tokens"]
        # The last prefill call predicts token zero. Seven more calls append
        # one token each. Each layer reads every block sealed by that call.
        ends = [*range(1024, prompt, 1024), *range(prompt, prompt + 8)]
        full_blocks = [end // 256 for end in ends]
        self.assertEqual(case["blocks_written"], 30 * full_blocks[-1])
        self.assertEqual(case["blocks_read"], 30 * sum(full_blocks))
        # Both K and V, three KV heads, width 64, four bytes per element.
        self.assertEqual(case["block_bytes"], case["batch"] * 256 * 2 * 3 * 64 * 4)

    def check_predictions(self, case, atol):
        rows = case["predictions"]
        self.assertCountEqual(
            [(row["step"], row["sequence"]) for row in rows],
            product(range(8), range(case["batch"])),
        )
        for row in rows:
            with self.subTest(step=row["step"], sequence=row["sequence"]):
                for name in ("step", "sequence", "reference_id", "offload_id"):
                    self.assertIs(type(row[name]), int)
                self.assertIn(row["reference_id"], range(49152))
                self.assertEqual(row["offload_id"], row["reference_id"])
                mean, peak = row["mean_abs_error"], row["max_abs_error"]
                self.assertIn(type(mean), (float, int))
                self.assertIn(type(peak), (float, int))
                self.assertGreaterEqual(mean, 0)
                self.assertLessEqual(mean, peak)
                self.assertLessEqual(peak, atol)


class TimedInferenceResults(unittest.TestCase):
    def test_profiled_stream_waits(self):
        root = ARCHIVE.parents[1] / "speed-01"
        longest = json.loads(ARCHIVE.read_text())["cases"][-1]
        self.assertEqual(longest["prompt_tokens"], 8184)
        copies = longest["blocks_written"] + longest["blocks_read"]
        # One input check and eight arrivals, plus two or one stream drains.
        for mode, expected in (("blocks", 9 + copies + 2), ("layer", 9 + 1)):
            with (root / f"{mode}-sync.csv").open(newline="") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 2)
            self.assertTrue(all(row["status"] == "0" for row in records))
            self.assertEqual({r["api"]: int(r["calls"]) for r in records}, {
                "cudaDeviceSynchronize_v3020": 1, "cudaStreamSynchronize_v3020": expected,
            })

    def test_speed_01(self):
        original = json.loads(ARCHIVE.read_text(encoding="utf-8"))
        path = ARCHIVE.parents[1] / "speed-01" / "metadata.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(run["status"], "complete")
        self.assertIs(run["git_dirty"], False)
        self.assertEqual(run["git_sha"], "01e67765168e35ddd2b89953db330ece544136fb")
        for key in ("model", "revision", "dtype", "steps", "atol", "block_tokens", "prefill_tokens"):
            self.assertEqual(run[key], original[key])
        self.assertEqual((run["warmup_requests"], run["trials"]), (1, 6))
        modes = ("blocks", "layer", "gpu")
        for case, baseline in zip(run["cases"], original["cases"], strict=True):
            for key in ("batch", "prompt_tokens"):
                self.assertEqual(case[key], baseline[key])
            expected = [[p["reference_id"] for p in baseline["predictions"] if p["step"] == step]
                        for step in range(run["steps"])]
            self.assertEqual(case["reference_ids"], expected)
            for mode in modes:
                check = case["validation"][mode]
                self.assertEqual(check["ids"], expected)
                self.assertTrue(0 <= check["max_abs_error"] <= run["atol"])
                if mode == "gpu":
                    self.assertIsNone(check["traffic"])
                else:
                    traffic = {k: baseline[k] for k in ("blocks_written", "blocks_read", "block_bytes")}
                    # Each full block is sealed once. The layer path skips that first read.
                    if mode == "layer":
                        traffic["blocks_read"] -= traffic["blocks_written"]
                    self.assertEqual(check["traffic"], traffic)
            for trial, order in zip(case["trials"], permutations(modes), strict=True):
                for row, name in zip(trial, order, strict=True):
                    self.assertEqual(row["mode"], name)
                    self.assertEqual(row["ids"], expected)
                    self.assertEqual(len(row["decode_ns"]), run["steps"] - 1)
                    parts = [row["first_token_ns"], *row["decode_ns"]]
                    self.assertTrue(all(type(t) is int and t > 0 for t in parts))
                    self.assertGreaterEqual(row["request_ns"], sum(parts))
                    self.assertGreater(row["peak_allocated_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
