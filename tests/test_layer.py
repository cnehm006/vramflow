"""Check layer staging against a tiny, uncached CPU Llama."""

from importlib.util import find_spec
import unittest
from unittest.mock import Mock


available = find_spec("torch") is not None and find_spec("transformers") is not None
if available:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from inference.adapter import stream_logits
    from inference.layer import layer_logits


@unittest.skipUnless(available, "requires PyTorch and Transformers")
class LayerTests(unittest.TestCase):
    def setUp(self):
        config = LlamaConfig(
            vocab_size=67, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            self.model = LlamaForCausalLM(config).eval()
            self.ids = torch.randint(3, config.vocab_size, (2, 32))

    def compare(self, ids, *, steps, block, prefill, reads, writes):
        # Recompute the whole prefix for each greedy decision, independently
        # of chunk boundaries, cache positions and the staged attention path.
        prefix = ids
        expected = []
        with torch.inference_mode():
            for _ in range(steps):
                logits = self.model(prefix, use_cache=False).logits[:, -1]
                expected.append(logits)
                prefix = torch.cat((prefix, logits.argmax(-1, keepdim=True)), dim=1)
        expected = torch.stack(expected)

        actual, stats = layer_logits(
            self.model, ids, steps=steps, block_tokens=block, prefill_tokens=prefill,
        )
        self.assertEqual(self.model.config._attn_implementation, "eager")
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
        # One block contains K and V for every batch row, two KV heads,
        # eight FP32 elements per head. Counts below are per layer.
        self.assertEqual(stats.block_bytes, 2 * ids.size(0) * 2 * block * 8 * 4)
        self.assertEqual(stats.blocks_written, writes * self.model.config.num_hidden_layers)
        self.assertEqual(stats.blocks_read, reads * self.model.config.num_hidden_layers)

    def test_offset_causal_mask_and_decode_boundary(self):
        # Prefix lengths 5, 10, 13, 14, 15, 16, 17. The three-token prefill
        # remainder must see all ten earlier keys plus its own causal prefix.
        self.compare(self.ids[:, :13], steps=5, block=4, prefill=5,
                     reads=0 + 1 + 2 + 3 + 3 + 3 + 4, writes=4)

    def test_newly_sealed_blocks_need_no_reload(self):
        self.compare(self.ids[:, :12], steps=1, block=4, prefill=12, reads=0, writes=3)
        # A fresh, smaller request must see neither the old history nor its counts.
        self.compare(self.ids[:1, -2:], steps=2, block=4, prefill=1, reads=0, writes=0)

    def test_last_input_exactly_fills_context(self):
        # The final predicted token never goes into the cache.
        self.compare(self.ids[:1, :31], steps=2, block=8, prefill=16, reads=2 + 3, writes=4)

    def test_token_notifications_match_full_logits(self):
        options = dict(steps=4, block_tokens=8, prefill_tokens=2)
        for path in (layer_logits, stream_logits):
            with self.subTest(path=path.__name__):
                # Seven inputs never seal a block, so the synchronous path
                # only needs an empty host pool for this CPU timing contract.
                kwargs = {} if path is layer_logits else {"pool_factory": Mock()}
                notify = Mock()
                ids = self.ids[:, :4]
                logits, _ = path(self.model, ids, **options, **kwargs)
                actual, _ = path(self.model, ids, **options, on_token=notify, **kwargs)
                self.assertEqual(notify.call_count, 4)
                self.assertTrue(torch.equal(actual, logits.argmax(-1)))
                self.assertEqual(actual.device.type, "cpu")

    def test_restore_backend_after_interrupted_request(self):
        def fail(*args):
            raise RuntimeError("interrupted forward")

        handle = self.model.register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, "interrupted forward"):
                layer_logits(self.model, self.ids[:, :6], steps=2, block_tokens=4, prefill_tokens=4)
        finally:
            handle.remove()
        self.assertEqual(self.model.config._attn_implementation, "eager")
        self.compare(self.ids[:, :4], steps=2, block=4, prefill=4, reads=1, writes=1)

    def test_reject_invalid_requests(self):
        options = dict(steps=2, block_tokens=4, prefill_tokens=4)
        for name in options:
            with self.subTest(name=name), self.assertRaises(ValueError):
                layer_logits(self.model, self.ids[:, :6], **{**options, name: 0})
        for ids in (self.ids, self.ids[:, :0], self.ids[0], self.ids[:, :1].float(),
                    torch.tensor([[-1]]), torch.tensor([[67]])):
            with self.subTest(shape=ids.shape, dtype=ids.dtype), self.assertRaises(ValueError):
                layer_logits(self.model, ids, **options)
        self.assertEqual(self.model.config._attn_implementation, "eager")
