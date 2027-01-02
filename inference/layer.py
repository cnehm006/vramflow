"""Exact SDPA over one staged layer, with immutable full blocks in pinned RAM."""

import torch
from transformers import Cache
from transformers.cache_utils import CacheLayerMixin

from .adapter import Traffic, _check_request, _generate


class _StagedLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, history, scratch, tail, width, traffic):
        super().__init__()
        self.history = history
        self.scratch = scratch
        self.tail = tail
        self.width = width
        self.traffic = traffic
        self.length = 0

    def lazy_initialization(self, key_states):
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.is_initialized = True

    def get_seq_length(self):
        return self.length

    def get_max_cache_shape(self):
        return -1

    def get_mask_sizes(self, cache_position):
        return self.length + cache_position.numel(), 0

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized:
            self.lazy_initialization(key_states)
        old = self.length
        end = old + key_states.size(2)
        work = self.scratch[:end]
        expected = (work.size(2), work.size(3), end - old, work.size(4))
        if end > self.scratch.size(0) or any(
            t.shape != expected or t.dtype != work.dtype or t.device != work.device
            for t in (key_states, value_states)
        ):
            raise ValueError("unexpected KV shape, device or dtype")

        # Position major layout makes any run of full blocks contiguous, K and V
        # included. The previous layer has finished consuming scratch on this stream.
        prefix = old // self.width * self.width
        if prefix:
            work[:prefix].copy_(self.history[:prefix], non_blocking=True)
            self.traffic.blocks_read += prefix // self.width
        if old > prefix:
            work[prefix:old].copy_(self.tail[:old - prefix])
        work[old:, 0].copy_(key_states.permute(2, 0, 1, 3))
        work[old:, 1].copy_(value_states.permute(2, 0, 1, 3))

        # Blocks sealed in this call already live in scratch. Keep using them
        # for attention instead of fetching them back from the host.
        sealed = end // self.width * self.width
        if sealed > prefix:
            self.history[prefix:sealed].copy_(work[prefix:sealed], non_blocking=True)
            self.traffic.blocks_written += (sealed - prefix) // self.width
        if end > sealed:
            self.tail[:end - sealed].copy_(work[sealed:])
        self.length = end
        return work[:, 0].permute(1, 2, 0, 3), work[:, 1].permute(1, 2, 0, 3)


@torch.inference_mode()
def layer_logits(model, input_ids, *, steps, block_tokens, prefill_tokens, on_token=None):
    """Like stream_logits, trading a layer-sized workspace for fewer copies.

    One exclusive, unpadded Llama request, one device, one stream. CPU execution
    is for correctness tests. HF SDPA handles the causal offset of split prefills.
    """
    batch, total = _check_request(model, input_ids, steps, block_tokens, prefill_tokens)
    config = model.config
    device = model.device
    if device.type not in ("cpu", "cuda"):
        raise ValueError("expected CUDA or CPU")
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    layers = config.num_hidden_layers
    shape = (2, batch, config.num_key_value_heads, config.head_dim)
    capacity = total // block_tokens * block_tokens
    history = torch.empty((layers, capacity, *shape), dtype=model.dtype,
                          device="cpu", pin_memory=stream is not None)
    scratch = torch.empty((total, *shape), dtype=model.dtype, device=device)
    tails = scratch.new_empty((layers, min(total, block_tokens - 1), *shape))
    traffic = Traffic(scratch[0].nbytes * block_tokens)
    cache = Cache(layers=[
        _StagedLayer(history[i], scratch, tails[i], block_tokens, traffic)
        for i in range(layers)
    ])
    previous = config._attn_implementation
    try:
        if previous != "sdpa":
            model.set_attn_implementation("sdpa")
        if config._attn_implementation != "sdpa":
            raise RuntimeError("model did not select SDPA")
        scores = _generate(model, input_ids, steps, prefill_tokens, cache, on_token=on_token)
        if any(layer.length != total for layer in cache.layers):
            raise RuntimeError("incomplete layer cache")
        return scores, traffic
    finally:
        try:
            # Even if a forward fails, don't return storage with transfers in flight.
            if stream is not None:
                stream.synchronize()
        finally:
            if previous != "sdpa":
                model.set_attn_implementation(previous)
