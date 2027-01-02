# Engineering decisions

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

## Measure the transfer path before designing eviction

Dense decoding reads historical keys and values for every attention layer. An old block can be needed on the next token. A useful first prediction is the next layer in the forward pass. The existing [Transformers offloaded cache](https://huggingface.co/docs/transformers/en/kv_cache#cache-offloading) already prefetches the next layer.

**Experiment.** At a fixed GPU memory budget, can a lookahead chosen from measured transfer time and layer compute time lower p95 token latency compared with fixed one-layer lookahead? Evaluate on held-out sequence lengths and contention levels. Record stalls, wasted transfers and peak memory. Reject the change if the benefit disappears across repeated runs or requires more memory. Establish numerical agreement first.

**First measurement.** Characterize one-way copies with a bounded buffer and observable completion. This estimates a transfer budget on an otherwise idle stream. A serial copy benchmark cannot establish compute overlap or a model speedup.

## Keep the development environment reproducible

Use Ubuntu on WSL2 and the existing Windows NVIDIA driver for local measurements. A C++ host program can exercise CUDA memory transfers without compiling device kernels. Keep any downloaded CUDA components in the ignored build tree. A full CUDA toolchain, PyTorch and Nsight Systems are separate requirements for later model and profiling work.

The initial environment had Ubuntu 24.04, GCC 13.3, CMake 3.28, Python 3.12 and a visible RTX 4090 Laptop GPU. The Linux environment reported about 31 GiB of RAM. The system's physical memory size is not the WSL memory budget. Neither nvcc nor nsys was on the initial PATH, and system Python did not have PyTorch.
