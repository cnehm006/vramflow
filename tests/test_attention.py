import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from inference.attention import chunked_attention


def dense_reference(query, key, value, start, scale):
    """Use one float64 CPU softmax over all keys, with an absolute position mask."""
    groups = query.size(1) // key.size(1)
    positions = start + torch.arange(query.size(2))
    visible = torch.arange(key.size(2)) <= positions[:, None]
    return torch.nn.functional.scaled_dot_product_attention(
        query.double(),
        key.double().repeat_interleave(groups, dim=1),
        value.double().repeat_interleave(groups, dim=1),
        attn_mask=visible,
        scale=scale,
    )


@unittest.skipIf(torch is None, "attention tests require PyTorch")
class AttentionTests(unittest.TestCase):
    def check_stream(self, q, k, v, widths, start, scale=None):
        self.assertEqual(sum(widths), k.size(2))
        for dtype, rtol, atol in (
            (torch.float32, 1e-5, 2e-6),
            (torch.float16, 1e-3, 5e-4),
            (torch.bfloat16, 8e-3, 4e-3),
        ):
            # Round inputs to the tested precision before computing the reference.
            expected = dense_reference(q.to(dtype), k.to(dtype), v.to(dtype), start, scale)
            devices = ["cpu"]
            if torch.cuda.is_available() and (dtype != torch.bfloat16 or torch.cuda.is_bf16_supported()):
                devices.append("cuda")
            for device in devices:
                with self.subTest(device=device, dtype=dtype, widths=widths, start=start, scale=scale):
                    query, key, value = (x.to(device, dtype) for x in (q, k, v))
                    chunks = zip(key.split(widths, dim=2), value.split(widths, dim=2))
                    result = chunked_attention(query, chunks, query_start=start, scale=scale)
                    self.assertEqual(result.dtype, dtype)
                    self.assertEqual(result.device, query.device)
                    torch.testing.assert_close(result.cpu().double(), expected, rtol=rtol, atol=atol)

    def test_prefill_and_decode(self):
        rng = torch.Generator().manual_seed(17)

        def heads(count, length):
            # A transpose also exercises strided cache views.
            return torch.randn(2, length, count, 8, generator=rng).transpose(1, 2)

        self.check_stream(heads(2, 9), heads(2, 9), heads(2, 9), [9], 0)
        self.check_stream(heads(4, 5), heads(2, 11), heads(2, 11), [2, 5, 1, 3], 3, 0.7)
        self.check_stream(heads(4, 1), heads(1, 19), heads(1, 19), [8, 8, 2, 1], 18)

    def test_extreme_scores_and_fully_masked_chunks(self):
        # Some scores exceed FP16 range. The first query sees only negative
        # scores, the second finds a new maximum, and the third has a three-way tie.
        q = torch.tensor([512.0, 512.0, -512.0]).view(1, 1, 3, 1)
        k = torch.tensor([-512.0, -512.0, 512.0, -512.0, 1024.0]).view(1, 1, 5, 1)
        v = torch.tensor([1.0, 3.0, 7.0, -1.0, 1000.0]).view_as(k)
        self.check_stream(q, k, v, [1, 1, 1, 1, 1], 1)
        self.check_stream(q, k, v, [3, 2], 1)

    def test_zero_scale_weights_tokens_equally_across_unequal_chunks(self):
        q = torch.ones(1, 1, 1, 1)
        k = torch.arange(4.0).view(1, 1, 4, 1)
        self.check_stream(q, k, k, [1, 3], 3, 0.0)

    def test_producer_can_reuse_one_buffer(self):
        q = torch.ones(1, 1, 1, 1)

        def chunks():
            buffer = torch.empty_like(q)
            for value in (2.0, 4.0, 9.0):
                yield q, buffer.fill_(value)

        result = chunked_attention(q, chunks(), query_start=2)
        torch.testing.assert_close(result, q * 5)

    def test_reject_invalid_inputs(self):
        q = torch.ones(1, 4, 2, 8)
        k = torch.ones(1, 2, 2, 8)
        bad_heads = torch.ones(1, 3, 2, 8)
        empty = k[:, :, :0]
        for name, query, chunks, start in (
            ("negative start", q, [(k, k)], -1),
            ("fractional start", q, [(k, k)], 0.5),
            ("empty stream", q, [], 0),
            ("incomplete prefix", q, [(k, k)], 1),
            ("empty chunk", q, [(empty, empty), (k, k)], 0),
            ("query rank", q[0], [(k, k)], 0),
            ("key rank", q, [(k[0], k[0])], 0),
            ("unequal lengths", q, [(k, k[:, :, :1])], 0),
            ("unequal dimensions", q, [(k[..., :7], k[..., :7])], 0),
            ("incompatible heads", q, [(bad_heads, bad_heads)], 0),
            ("changing head count", q, [(k, k), (q, q)], 2),
            ("mixed precision", q, [(k, k.half())], 0),
        ):
            with self.subTest(case=name), self.assertRaises((ValueError, TypeError)):
                chunked_attention(query, iter(chunks), query_start=start)


if __name__ == "__main__":
    unittest.main()
