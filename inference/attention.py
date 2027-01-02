"""Causal attention over a single pass through consecutive KV blocks."""

import math
from collections.abc import Iterable

import torch
from torch import Tensor


@torch.no_grad()
def chunked_attention(
    query: Tensor,
    chunks: Iterable[tuple[Tensor, Tensor]],
    *,
    query_start: int,
    scale: float | None = None,
) -> Tensor:
    """Attend to keys starting at position zero, accumulating in float32.

    Query shape is [batch, query heads, query tokens, width]. Each key and
    value has shape [batch, KV heads, block tokens, width]. Consecutive groups
    of query heads share one KV head. The stream must cover the last query
    position. Any later keys are masked. This is an inference-only operation.
    """
    if not isinstance(query, Tensor) or query.ndim != 4 or 0 in query.shape:
        raise ValueError("query must be a nonempty rank-four tensor")
    if query.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("expected float32, float16 or bfloat16")
    if type(query_start) is not int or query_start < 0:
        raise ValueError("query_start must be a nonnegative integer")
    batch, heads, count, width = query.shape
    if scale is None:
        scale = 1 / math.sqrt(width)
    elif not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("scale must be a finite number")

    with torch.autocast(device_type=query.device.type, enabled=False):
        q = query.float()
        positions = torch.arange(count, device=q.device) + query_start
        maximum = q.new_full((*q.shape[:-1], 1), -torch.inf)
        normalizer = torch.zeros_like(maximum)
        numerator = torch.zeros_like(q)
        kv_heads = None
        start = 0
        for key, value in chunks:
            if not isinstance(key, Tensor) or not isinstance(value, Tensor):
                raise ValueError("each block must contain a key and a value tensor")
            if key.ndim != 4 or key.shape != value.shape or 0 in key.shape:
                raise ValueError("key and value must have matching nonempty rank-four shapes")
            if key.shape[0] != batch or key.shape[3] != width:
                raise ValueError("KV batch and width must match the query")
            if key.device != query.device or value.device != query.device:
                raise ValueError("query, key and value must share a device")
            if key.dtype != query.dtype or value.dtype != query.dtype:
                raise ValueError("query, key and value must share a dtype")
            if kv_heads is None:
                kv_heads = key.shape[1]
                if heads % kv_heads:
                    raise ValueError("KV head count must divide query head count")
                # Fold each group into the token axis to avoid copying KV heads.
                grouped_q = q.reshape(batch, kv_heads, -1, width)
            elif key.shape[1] != kv_heads:
                raise ValueError("KV head count changed between blocks")

            length = key.shape[2]
            end = start + length
            scores = grouped_q @ key.float().transpose(-2, -1)
            scores = scores.reshape(batch, heads, count, length).mul_(scale)
            if end > query_start + 1:
                future = torch.arange(start, end, device=q.device) > positions[:, None]
                scores.masked_fill_(future, -torch.inf)

            # Position zero is visible to every query. Even if a later block
            # is fully masked, the running maximum for that row stays finite.
            updated = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
            rescale = (maximum - updated).exp()
            weights = scores.sub_(updated).exp_()
            normalizer.mul_(rescale).add_(weights.sum(dim=-1, keepdim=True))
            weighted = weights.reshape(batch, kv_heads, -1, length) @ value.float()
            numerator.mul_(rescale).add_(weighted.reshape_as(q))
            maximum = updated
            start = end
            del key, value, scores, weights, weighted

        if start < query_start + count:
            raise ValueError("KV stream ends before the final query position")
        return numerator.div_(normalizer).to(query.dtype)
