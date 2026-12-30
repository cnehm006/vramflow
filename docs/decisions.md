# Engineering decisions

## Measure the transfer path before designing eviction

Dense decoding reads historical keys and values for every attention layer. An old block can be needed on the next token. A useful first prediction is the next layer in the forward pass. The existing [Transformers offloaded cache](https://huggingface.co/docs/transformers/en/kv_cache#cache-offloading) already prefetches the next layer.

**Experiment.** At a fixed GPU memory budget, can a lookahead chosen from measured transfer time and layer compute time lower p95 token latency compared with fixed one-layer lookahead? Evaluate on held-out sequence lengths and contention levels. Record stalls, wasted transfers and peak memory. Reject the change if the benefit disappears across repeated runs or requires more memory. Establish numerical agreement first.

**First measurement.** Characterize one-way copies with a bounded buffer and observable completion. This estimates a transfer budget on an otherwise idle stream. A serial copy benchmark cannot establish compute overlap or a model speedup.

## Keep the development environment reproducible

Use Ubuntu on WSL2 and the existing Windows NVIDIA driver for local measurements. A C++ host program can exercise CUDA memory transfers without compiling device kernels. Keep any downloaded CUDA components in the ignored build tree. A full CUDA toolchain, PyTorch and Nsight Systems are separate requirements for later model and profiling work.

The initial environment had Ubuntu 24.04, GCC 13.3, CMake 3.28, Python 3.12 and a visible RTX 4090 Laptop GPU. The Linux environment reported about 31 GiB of RAM. The system's physical memory size is not the WSL memory budget. Neither nvcc nor nsys was on the initial PATH, and system Python did not have PyTorch.
