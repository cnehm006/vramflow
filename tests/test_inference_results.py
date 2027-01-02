"""Recheck the published inference comparison without PyTorch or a GPU."""

from itertools import product
import json
from pathlib import Path
import unittest


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "inference-01" / "validation.json"


class InferenceResults(unittest.TestCase):
    @unittest.skipUnless(ARCHIVE.is_file(), "inference-01 has not been archived yet")
    def test_inference_01(self):
        run = json.loads(ARCHIVE.read_text(encoding="utf-8"))
        self.assertEqual(run["status"], "passed")
        self.assertIs(run["git_dirty"], False)
        self.assertRegex(run["git_sha"], r"^[0-9a-f]{40}\Z")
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


if __name__ == "__main__":
    unittest.main()
