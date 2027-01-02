"""Exercise the Llama cache on CPU without downloading model weights."""

from collections import Counter
from importlib.util import find_spec
import unittest


available = find_spec("torch") is not None and find_spec("transformers") is not None
if available:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from inference.adapter import stream_logits


class RecordingPool:
    def __init__(self, block_bytes, slots):
        self.block_bytes = block_bytes
        self.slots = slots
        self.blocks = {}
        self.reads = Counter()
        self.closed = False
        self.fail_load = False

    def check(self, tensor):
        if self.closed or tensor.nbytes != self.block_bytes or not tensor.is_contiguous():
            raise AssertionError("invalid block access")

    def put(self, packed):
        self.check(packed)
        if len(self.blocks) >= self.slots:
            raise AssertionError("pool exceeded its budget")
        handle = object()
        self.blocks[handle] = packed.clone()
        return handle

    def load(self, handle, target):
        self.check(target)
        if self.fail_load:
            raise RuntimeError("simulated load failure")
        target.copy_(self.blocks[handle])
        self.reads[handle] += 1

    def close(self):
        self.closed = True


def dense_logits(model, ids, steps):
    # Recompute the full sequence for each token, never touching a cache.
    logits = []
    with torch.inference_mode():
        for _ in range(steps):
            scores = model(ids, use_cache=False).logits[:, -1]
            logits.append(scores)
            ids = torch.cat((ids, scores.argmax(-1, keepdim=True)), dim=1)
    return torch.stack(logits)


@unittest.skipUnless(available, "requires PyTorch and Transformers")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        config = LlamaConfig(
            vocab_size=67, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            self.model = LlamaForCausalLM(config).eval()
            self.ids = torch.randint(3, config.vocab_size, (2, 11))
        self.pools = []
        self.fail_load = False

    def factory(self, block_bytes, slots):
        pool = RecordingPool(block_bytes, slots)
        pool.fail_load = self.fail_load
        self.pools.append(pool)
        return pool

    def compare(self, ids, steps, block, prefill, reads_per_block):
        expected = dense_logits(self.model, ids, steps)
        before = len(self.pools)
        actual, stats = stream_logits(
            self.model, ids, steps=steps, block_tokens=block,
            prefill_tokens=prefill, pool_factory=self.factory,
        )
        self.assertEqual(self.model.config._attn_implementation, "eager")
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))

        reads = reads_per_block * self.model.config.num_hidden_layers
        self.assertEqual(stats.blocks_written, len(reads))
        self.assertEqual(stats.blocks_read, sum(reads))
        if not reads and len(self.pools) == before:
            return
        self.assertEqual(len(self.pools), before + 1)
        pool = self.pools[-1]
        self.assertTrue(pool.closed)
        # Each block packs both K and V for both sequences, two KV heads,
        # eight FP32 elements per head, and exactly 'block' positions.
        self.assertEqual(pool.block_bytes, 2 * 2 * 2 * 8 * 4 * block)
        self.assertEqual(stats.block_bytes, pool.block_bytes)
        self.assertEqual(len(pool.blocks), len(reads))
        self.assertEqual(sorted(pool.reads.values()), sorted(reads))

    def test_uneven_prefill_and_decode_crossing_a_block_boundary(self):
        # Sequence lengths 3, 6, 7, 8, 9. The two blocks become readable
        # on calls two and four respectively, including the call that seals each.
        self.compare(self.ids[:, :7], steps=3, block=4, prefill=3, reads_per_block=[4, 2])

    def test_multiple_blocks_in_one_call_then_a_fresh_short_request(self):
        # Lengths 10, 11, 12. The fourth block fills on the first decode call.
        self.compare(self.ids, steps=2, block=3, prefill=10, reads_per_block=[3, 3, 3, 1])
        self.compare(self.ids[:, -2:], steps=2, block=4, prefill=2, reads_per_block=[])

    def test_close_and_restore_backend_after_load_failure(self):
        self.fail_load = True
        with self.assertRaisesRegex(RuntimeError, "simulated load failure"):
            stream_logits(self.model, self.ids, steps=2, block_tokens=4,
                          prefill_tokens=4, pool_factory=self.factory)
        self.assertTrue(self.pools[-1].closed)
        self.assertEqual(self.model.config._attn_implementation, "eager")
        self.fail_load = False
        self.compare(self.ids[:, :4], steps=1, block=4, prefill=4, reads_per_block=[1])

    def test_reject_zero_sizes(self):
        options = dict(steps=1, block_tokens=4, prefill_tokens=4)
        for name in options:
            with self.subTest(name=name), self.assertRaises(ValueError):
                stream_logits(self.model, self.ids, pool_factory=self.factory, **{**options, name: 0})

    def test_bad_ids_and_excess_context_rejected_before_allocation(self):
        for ids in (torch.tensor([[-1]]), torch.tensor([[67]]), self.ids.repeat(1, 6)):
            with self.assertRaises(ValueError):
                stream_logits(self.model, ids, steps=2, block_tokens=4,
                              prefill_tokens=4, pool_factory=self.factory)
        self.assertEqual(self.pools, [])


if __name__ == "__main__":
    unittest.main()
