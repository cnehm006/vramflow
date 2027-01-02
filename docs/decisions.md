# Engineering decisions

## Check the model before tuning transfers

Use SmolLM2-135M with Transformers 4.57.6, in evaluation mode, FP32, with
TF32 disabled. Check the entire next-token score vector for every greedy step.
Require finite scores, absolute error at most 0.002 for each logit, and
identical token IDs. This is an engineering threshold for a 30-layer FP32
model with different reduction orders. A small error near a tie can still
change the output, so a matching score tolerance alone cannot pass.

The adapter pairs Transformers' Cache and AttentionInterface. Llama still
computes positions, rotary embeddings, projections and the feed-forward
layers. Each cache layer hands the attention backend its resident suffix.
The backend reads all earlier blocks in order through a shared staging tensor.
Completed blocks are immutable. Each holds both K and V for all batch rows
in one layer. The incomplete suffix is copied into separate storage so a view
cannot keep the entire prefill alive.

This path deliberately writes and rereads even a newly sealed block on the
current PyTorch CUDA stream. Every copy waits. It establishes a simple
correctness baseline and counts actual block transfers. It does extra work
and says nothing about the benefit of overlap. Use one exclusive model call
at a time with equal-length, unpadded inputs. The pool belongs to one request.
There is no beam search, cache reuse between requests or arbitrary masking.

## One softmax across the entire prefix

Attention weights must sum to one across **all** visible keys for each query.
Giving two blocks equal weight just because each has its own softmax would
give a one-token tail as much influence as a block of hundreds of equal scores.

Keep a running maximum, a sum of exponentials and a weighted sum of values.
Whenever a larger score arrives, multiply both sums by
`exp(old_max - new_max)` before adding the new contributions. Divide once at
the end. This is the online softmax used in [FlashAttention](https://arxiv.org/abs/2205.14135).
The implementation uses PyTorch operations and FP32 accumulators. Queries
start at an absolute offset so a decode step can see its whole prefix.

The independent check uses PyTorch scaled dot product attention in FP64 on
the CPU, with the same rounded inputs and an explicit causal mask. Absolute
and relative tolerances are respectively 2e-6 and 1e-5 for FP32, 5e-4 and
1e-3 for FP16, and 4e-3 and 8e-3 for BF16. The reduced precision bounds
allow about one output rounding step near one, with an absolute floor for
values near zero. These are test thresholds for the selected inputs.

## When a slot can be reused

The [16 MiB copy measurements](../results/transfer-01/) left more than a millisecond between the CPU getting control back and observing completion. A block therefore keeps its source slot while a copy owns a second slot at the destination.

| State | Slots held | How the state ends |
| --- | --- | --- |
| Host or device | One | Release it or reserve space on the other tier. A pin prevents both operations. |
| Upload or download pending | Both | After the copy stops using both slots, commit to release the source or cancel to release the destination. |

An allocation has a generation number. Releasing it invalidates all handles for that generation, even if the allocator immediately reuses the same slot. A separate attempt number distinguishes a cancelled transfer from a retry on the same block. Both numbers must match before a completion can change the table.

The table tracks ownership only. Its caller must serialize changes and check that the transfer finished. The table tests run without CUDA.

```bash
cmake -S . -B build/cpu -DVRAMFLOW_CUDA=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

## Moving blocks between the two pools

[`BlockStore`](../core/include/vramflow/block_store.hpp) allocates one contiguous region of pinned host memory and one region of device memory up front. A **pin on a block** protects it from eviction. This is separate from page locking the host allocation for CUDA.

Every move holds one slot in each pool. The smaller pool sets the maximum number of simultaneous moves, so each of its slots has a reusable event. The store checks the ticket before querying or waiting on that event. Uploads and downloads have separate nonblocking streams.

- `move_sync` finishes a transfer before returning. `submit` returns a ticket and leaves both slots occupied.
- A successful `poll` or `wait` commits the destination. A pending poll leaves the ticket usable. `cancel` waits for completion and keeps the original data.
- A full pool rejects the request without changing the block. CUDA execution errors stop further use of the store. `close` drains both streams before releasing the pools.

Calls share a mutex, including waits. A thread can queue multiple transfers before waiting, but a blocked caller holds up other callers. LRU selection scans the table and returns a snapshot. Keep victim selection and submission under one scheduler's control. A later improvement could separate the wait from the lock if profiling shows contention.

If two callers try to retire the same ticket, the first successful wait, poll or
cancellation consumes it. The other caller gets an expired-ticket error. A
poll that reports pending leaves ownership unchanged. The GPU tests race a
wait against a cancellation and exercise both possible choices of the smaller
tier in pools with two and five slots. CI separately checks 25,000 seeded
allocator operations against a list-based eviction model under AddressSanitizer
and UndefinedBehaviorSanitizer. Those sanitizers cover host code only.

## Measure the transfer path before designing eviction

Dense decoding reads historical keys and values for every attention layer. An old block can be needed on the next token. A useful first prediction is the next layer in the forward pass. The existing [Transformers offloaded cache](https://huggingface.co/docs/transformers/en/kv_cache#cache-offloading) already prefetches the next layer.

**Experiment.** At a fixed GPU memory budget, can a lookahead chosen from measured transfer time and layer compute time lower p95 token latency compared with fixed one-layer lookahead? Evaluate on held-out sequence lengths and contention levels. Record stalls, wasted transfers and peak memory. Reject the change if the benefit disappears across repeated runs or requires more memory. Establish numerical agreement first.

**First measurement.** Characterize one-way copies with a bounded buffer and observable completion. This estimates a transfer budget on an otherwise idle stream. A serial copy benchmark cannot establish compute overlap or a model speedup.

## Keep the development environment reproducible

Use Ubuntu on WSL2 and the existing Windows NVIDIA driver for local measurements. A C++ host program can exercise CUDA memory transfers without compiling device kernels. Keep any downloaded CUDA components in the ignored build tree. A full CUDA toolchain, PyTorch and Nsight Systems are separate requirements for later model and profiling work.

The initial environment had Ubuntu 24.04, GCC 13.3, CMake 3.28, Python 3.12 and a visible RTX 4090 Laptop GPU. The Linux environment reported about 31 GiB of RAM. The system's physical memory size is not the WSL memory budget. Neither nvcc nor nsys was on the initial PATH, and system Python did not have PyTorch.
