"""Run with the CMake build directory on PYTHONPATH."""

from importlib.util import find_spec
import unittest


available = find_spec("_vramflow") is not None and find_spec("torch") is not None
if available:
    import torch
    from _vramflow import HostPool

    available = torch.cuda.is_available()


@unittest.skipUnless(available, "requires _vramflow and CUDA PyTorch")
class HostPoolTests(unittest.TestCase):
    def setUp(self):
        self.pool = HostPool(block_bytes=64, slots=1)
        self.addCleanup(self.pool.close)

    def test_nondefault_stream_and_offset(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            source = torch.zeros(34, dtype=torch.float16, device="cuda")[1:-1]
            target = torch.zeros_like(source)
            # Keep the producer pending when put is called.
            torch.cuda._sleep(5_000_000)
            source.fill_(33)
            block = self.pool.put(source)
            self.assertTrue(stream.query())
            source.zero_()
            version = target._version
            self.pool.load(block, target)
            self.assertTrue(stream.query())
            self.assertGreater(target._version, version)
            self.assertTrue(torch.equal(target, torch.full_like(target, 33)))

    def test_full_pool_and_reuse(self):
        source = torch.arange(64, device="cuda", dtype=torch.uint8)
        target = torch.zeros_like(source)
        old = self.pool.put(source)
        with self.assertRaisesRegex(ValueError, "host pool full"):
            self.pool.put(target)
        self.pool.load(old, target)
        self.assertTrue(torch.equal(source, target))
        self.pool.release(old)
        source.add_(17)
        new = self.pool.put(source)
        with self.assertRaises(ValueError):
            self.pool.load(old, target)
        with self.assertRaises(ValueError):
            self.pool.release(old)
        with torch.inference_mode():
            target = torch.empty_like(source)
            self.pool.load(new, target)
            self.assertTrue(torch.equal(source, target))
        with self.assertRaisesRegex(ValueError, "writable"):
            self.pool.load(new, target)
        self.pool.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.pool.load(new, source)

    def test_invalid_buffers_leave_live_block_intact(self):
        source = torch.arange(16, device="cuda", dtype=torch.float32)
        bad = [source.cpu(), source[:-1], source.view(4, 4).T, source.expand(2, 16)]
        if torch.cuda.device_count() > 1:
            bad.append(source.to(f"cuda:{(source.device.index + 1) % torch.cuda.device_count()}"))
        with self.assertRaises(TypeError):
            self.pool.put(object())
        for tensor in bad:
            with self.assertRaises(ValueError):
                self.pool.put(tensor)
        block = self.pool.put(source)
        for tensor in [*bad, source.clone().requires_grad_()]:
            with self.assertRaises(ValueError):
                self.pool.load(block, tensor)
        target = torch.empty_like(source)
        self.pool.load(block, target)
        self.assertTrue(torch.equal(source, target))

    def test_foreign_handle(self):
        other = HostPool(64, 1)
        self.addCleanup(other.close)
        data = torch.ones(16, device="cuda", dtype=torch.float32)
        block = other.put(data)
        self.pool.put(data)
        with self.assertRaises(ValueError):
            self.pool.load(block, data)


if __name__ == "__main__":
    unittest.main()
