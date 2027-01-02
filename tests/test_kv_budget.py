import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from tools.kv_budget import kv_bytes, main


class CacheSizeTests(unittest.TestCase):
    def test_fp16_example(self):
        self.assertEqual(kv_bytes(tokens=1), 128 * 1024)
        self.assertEqual(kv_bytes(tokens=32768), 4 * 1024**3)

    def test_custom_shape_and_concurrency(self):
        self.assertEqual(
            kv_bytes(tokens=5, layers=2, kv_heads=3, head_dim=4, bytes_per_element=1, sequences=7),
            1680,
        )

    def test_dimensions_are_positive_integers(self):
        for name in ("tokens", "layers", "kv_heads", "head_dim", "bytes_per_element", "sequences"):
            for value in (0, -1, 0.5, True):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    kv_bytes(**{"tokens": 1, name: value})


class BudgetCliTests(unittest.TestCase):
    def output(self, *args):
        with redirect_stdout(io.StringIO()) as stdout:
            main(args)
        return stdout.getvalue()

    def test_default_estimate_without_budget(self):
        output = self.output()
        self.assertIn("131,072 bytes", output)
        self.assertIn("4,294,967,296 bytes (4.0000 GiB)", output)
        self.assertNotIn("Maximum tokens", output)

    def test_exact_fit_with_all_reservations(self):
        output = self.output(
            "--vram-gib", "12", "--weights-gib", "6",
            "--workspace-gib", "1.25", "--headroom-gib", "0.75",
        )
        self.assertIn("Maximum tokens per sequence: 32,768", output)
        self.assertIn("Fits estimated budget: yes", output)

    def test_limit_rounds_down_across_concurrent_sequences(self):
        output = self.output("--vram-gib", "1", "--sequences", "3", "--tokens", "2731")
        self.assertIn("Maximum tokens per sequence: 2,730", output)
        self.assertIn("Fits estimated budget: no", output)

    def test_no_room_for_cache(self):
        output = self.output("--vram-gib", "4", "--weights-gib", "5")
        self.assertIn("Reservations alone exceed", output)
        self.assertIn("Maximum tokens per sequence: 0", output)
        self.assertIn("Fits estimated budget: no", output)

    def test_reservations_do_not_round_away_at_the_boundary(self):
        output = self.output("--vram-gib", "4", "--headroom-gib", "1e-30")
        self.assertIn("4,294,967,295 bytes", output)
        self.assertIn("Maximum tokens per sequence: 32,767", output)
        self.assertIn("Fits estimated budget: no", output)
        # Subtract all reservations together, even when a reservation is a fraction of a byte.
        exact = self.output("--vram-gib", "4.0000000002", "--weights-gib", "1e-10",
                            "--workspace-gib", "1e-10")
        self.assertIn("Fits estimated budget: yes", exact)

    def test_partial_blocks_can_exceed_the_raw_budget(self):
        # One GiB holds 2,730 tokens per sequence with three sequences,
        # but only ten whole 256-token blocks per sequence.
        args = ("--vram-gib", "1", "--sequences", "3", "--block-tokens", "256")
        output = self.output(*args, "--tokens", "2561")
        self.assertIn("100,270,080 padding bytes", output)
        self.assertIn("Maximum tokens per sequence: 2,560", output)
        self.assertIn("Fits estimated budget: no", output)
        self.assertIn("Fits estimated budget: yes", self.output(*args, "--tokens", "2560"))

    def test_invalid_arguments(self):
        for args in (
            ("--tokens", "0"),
            ("--tokens", "1" + "0" * 400),
            ("--block-tokens", "0"),
            ("--vram-gib", "1e9999999"),
            ("--vram-gib", "1e-9999999"),
            ("--kv-heads", "2.5"),
            ("--vram-gib", "0"),
            ("--vram-gib", "inf"),
            ("--vram-gib", "abc"),
            ("--headroom-gib", "1"),
            ("--vram-gib", "8", "--weights-gib", "-1"),
            ("--vram-gib", "8", "--workspace-gib", "nan"),
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
