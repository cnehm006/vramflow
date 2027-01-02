"""Single-request, synchronous KV offload for Transformers 4.57.6 Llama."""

from dataclasses import dataclass

import torch
from transformers import AttentionInterface, AttentionMaskInterface, Cache
from transformers.cache_utils import CacheLayerMixin
from transformers.masking_utils import causal_mask_function

from .attention import chunked_attention

BACKEND = "vramflow_blocks"


@dataclass
class Traffic:
    block_bytes: int
    blocks_written: int = 0
    blocks_read: int = 0


class _Layer(CacheLayerMixin):
    """An immutable host prefix followed by a short, private device tail."""

    is_sliding = False

    def __init__(self, pool, staging, traffic):
        super().__init__()
        self.pool = pool
        self.staging = staging
        self.traffic = traffic
        self.width = staging.shape[-2]
        self.blocks = []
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
        n = key_states.size(-2)
        shape = (*self.staging.shape[1:3], n, self.staging.size(-1))
        for tensor in (key_states, value_states):
            if (tensor.shape != shape or tensor.dtype != self.staging.dtype
                    or tensor.device != self.staging.device):
                raise ValueError("KV shape, dtype or device changed during inference")

        # Transformers has already applied RoPE. Only concatenate the short
        # tail and the current input, never the host-resident prefix.
        if self.length % self.width:
            key_states = torch.cat((self.keys, key_states), dim=2)
            value_states = torch.cat((self.values, value_states), dim=2)

        end = key_states.size(2) // self.width * self.width
        for offset in range(0, end, self.width):
            part = slice(offset, offset + self.width)
            self.staging[0].copy_(key_states[:, :, part])
            self.staging[1].copy_(value_states[:, :, part])
            self.blocks.append(self.pool.put(self.staging))
            self.traffic.blocks_written += 1

        # Even a contiguous view could retain the entire prefill allocation.
        self.keys = key_states[:, :, end:].clone(memory_format=torch.contiguous_format)
        self.values = value_states[:, :, end:].clone(memory_format=torch.contiguous_format)
        self.length += n
        return self.keys, self.values

    def chunks(self):
        # Each pair aliases the same staging buffer until the next iteration.
        for block in self.blocks:
            self.pool.load(block, self.staging)
            self.traffic.blocks_read += 1
            yield self.staging[0], self.staging[1]
        if self.length % self.width:
            yield self.keys, self.values


def _mask(*, attention_mask, mask_function, kv_offset, **kwargs):
    if attention_mask is not None or mask_function is not causal_mask_function or kv_offset:
        raise ValueError("only unpadded causal sequences are supported")
    # The attention backend builds the causal mask one block at a time.
    return None


def _stream(module, query, key, value, attention_mask, *, vramflow_cache, scaling, **kwargs):
    layer = vramflow_cache.layers[module.layer_idx]
    if attention_mask is not None or key is not layer.keys or value is not layer.values:
        raise ValueError("expected the resident suffix of the active VRAMFlow cache")
    output = chunked_attention(
        query, layer.chunks(), query_start=layer.length - query.size(2), scale=scaling
    )
    return output.transpose(1, 2).contiguous(), None


AttentionInterface.register(BACKEND, _stream)
AttentionMaskInterface.register(BACKEND, _mask)


def _generate(model, input_ids, steps, prefill_tokens, cache, *, on_token=None, **kwargs):
    def forward(ids):
        result = model(input_ids=ids, past_key_values=cache, use_cache=True,
                       logits_to_keep=1, **kwargs)
        return result.logits[:, -1]

    for part in input_ids.split(prefill_tokens, dim=1):
        logits = forward(part)
    scores = []
    for step in range(steps):
        if step:
            logits = forward(next_ids)
        if on_token is None:
            scores.append(logits.cpu())
            if step + 1 == steps:
                break
        next_ids = logits.argmax(-1, keepdim=True)
        if on_token is not None:
            # The timed path only waits for the selected IDs, never the vocabulary.
            scores.append(next_ids[:, 0].cpu())
            on_token()
    return torch.stack(scores)


def _check_request(model, input_ids, steps, block_tokens, prefill_tokens):
    config = model.config
    if model.training or config.model_type != "llama":
        raise ValueError("expected a Llama model in eval mode")
    if any(type(n) is not int or n <= 0 for n in (steps, block_tokens, prefill_tokens)):
        raise ValueError("steps, block_tokens and prefill_tokens must be positive integers")
    if input_ids.ndim != 2 or 0 in input_ids.shape or input_ids.dtype != torch.long:
        raise ValueError("expected nonempty int64 token IDs [batch, sequence]")
    batch, tokens = input_ids.shape
    total = tokens + steps - 1
    if total > config.max_position_embeddings or block_tokens > config.max_position_embeddings:
        raise ValueError("request or block exceeds the context limit")
    if input_ids.device != model.device:
        raise ValueError("input and model must be on the same device")
    vocab = model.get_input_embeddings().num_embeddings
    if not ((input_ids >= 0) & (input_ids < vocab)).all().item():
        raise ValueError("token ID outside the model vocabulary")
    return batch, total


@torch.inference_mode()
def stream_logits(model, input_ids, *, steps, block_tokens, prefill_tokens, pool_factory=None,
                  on_token=None):
    """Return greedy logits [step, batch, vocab] and aggregate transfer counts.

    With on_token, return IDs [step, batch] and call it after each host arrival.
    Own the model exclusively during this call. Every row is a full sequence
    of the same length, with no padding. The cache dies with the request.
    """
    batch, total = _check_request(model, input_ids, steps, block_tokens, prefill_tokens)
    config = model.config
    if pool_factory is None:
        if model.device.type != "cuda" or model.device.index != torch.cuda.current_device():
            raise ValueError("the native pool requires the model on the current CUDA device")
        from _vramflow import HostPool
        pool_factory = HostPool

    shape = (2, batch, config.num_key_value_heads, block_tokens, config.head_dim)
    staging = torch.empty(shape, device=model.device, dtype=model.dtype)
    stats = Traffic(staging.nbytes)
    slots = max(1, (total // block_tokens) * config.num_hidden_layers)
    previous = config._attn_implementation
    pool = pool_factory(stats.block_bytes, slots)
    try:
        cache = Cache(layers=[_Layer(pool, staging, stats) for _ in range(config.num_hidden_layers)])
        model.set_attn_implementation(BACKEND)
        if config._attn_implementation != BACKEND:
            raise RuntimeError("model did not select the VRAMFlow attention backend")
        scores = _generate(model, input_ids, steps, prefill_tokens, cache, on_token=on_token,
                           vramflow_cache=cache)
        if any(layer.length != total for layer in cache.layers):
            raise RuntimeError("incomplete layer cache")
        return scores, stats
    finally:
        try:
            model.set_attn_implementation(previous)
        finally:
            pool.close()
