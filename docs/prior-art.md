# What VRAMFlow should compare against

**Start with Transformers offloaded cache.** Its next-layer prefetch already covers the obvious first optimization. The question for VRAMFlow is whether varying the number of layers fetched ahead can lower the slowest token latencies under a fixed memory limit on a single RTX 4090 Laptop GPU.

For a dense, causal model, each decode step can need every earlier key and value in the current layer. Keeping a reusable prompt on the CPU between requests solves a different problem from supplying those tensors for each new token. A shorter time to first token (TTFT) can coexist with slower decoding.

## Implementation survey

These are source snapshots. Each link pins the full commit behind the short ID. Hardware entries describe the relevant path in the source. Compatibility on this particular laptop and benchmark results remain unverified. License links refer to repository notices, and model weights have separate terms.

| Source and license | Hardware and data unit | Eviction and fetching | What to measure and where comparisons break down |
| --- | --- | --- | --- |
| [Transformers][hf-readme] `312d00aa` · [Apache-2.0][hf-license] | PyTorch, CUDA GPU and CPU. Dynamic or static layer caches. | The [offload path][hf-src] waits on a separate stream, fetches the next eligible layer and offloads the current one. Some layer types stay resident. | Direct reference. Measure peak VRAM and time between tokens using [the offloaded cache option][hf-doc]. Match layer eligibility and cache type. |
| [TensorRT-LLM][trt-readme] `c0f3dc89` · [Apache-2.0 with exceptions][trt-license] | [NVIDIA GPUs][trt-hw]. The hardware list omits the 4090 Laptop. Fixed token blocks may span layers. | [Priority then LRU][trt-policy] controls block reuse. Eligible evictions can [move to host and return on reuse][trt-offload]. | Compare reuse hits and host traffic for repeated prompts. A reusable block can be unreferenced by active requests. |
| [vLLM][vllm-readme] `a072c124` · [Apache-2.0][vllm-license] | GPU and pinned host RAM. Completed prefix blocks grouped into chunks. | [Native CPU offload][vllm-src] promotes matching blocks on demand. LRU is the default, with ARC or a custom policy available. | Measure transfer volume, lookup hits and TTFT. On-demand prefix promotion alone says little about streaming an active layer. |
| [llama.cpp][llama-readme] `333ab2e2` · [MIT][llama-license] | CPU and [CUDA][llama-hw]. KV buffers for each layer. | [KV offload controls][llama-arg] select [the layer device or CPU at allocation][llama-buf]. That switch establishes placement. It does not specify a dynamic lookahead policy. | [llama-bench][llama-bench] separates prompt processing and generation throughput. Quantization and backend differences can confound a scheduler comparison. |
| [LMCache][lm-readme] `8cfce602` · [Apache-2.0][lm-license] | In multiprocess mode, KV chunks move between an engine, host memory and storage. | [Distributed eviction options][lm-pol] include FIFO and LRU. The [prefetch controller][lm-prefetch] restores chunks on first-tier misses. | Measure prefix hit rate, TTFT and storage traffic. L2-to-L1 retrieval here describes storage tiers, distinct from a GPU's on-chip caches. |
| [NVIDIA Dynamo][dynamo-readme] `4724d457` · [Apache-2.0 with test data exception][dynamo-license] | GPU workers on one or several hosts with engine-specific CPU tiers. Prefix blocks. | [KV Cache Runner][dyn-kvcr] uses router hints for peer fetches. Admission and eviction stay local. The [integration guide][dyn-depr] records removal of the older KVBM in v1.8.0. | Track TTFT and avoided prefill when reusing a prefix. Routing gains require a serving workload. |

## Research that changes the design

- [PagedAttention, Kwon et al.](https://arxiv.org/abs/2309.06180v1) separates logical token positions from physical storage. Track block identity separately from the GPU slot so moving a block cannot silently change which tokens it represents.
- [FlashAttention, Dao et al.](https://arxiv.org/abs/2205.14135v2) uses tiling for exact attention across GPU memory levels. A host-streamed implementation must combine chunk statistics with a common running maximum and normalizer. Averaging independently normalized outputs is incorrect.
- [FlexGen, Sheng et al.](https://proceedings.mlr.press/v202/sheng23a.html) optimizes tensor placement across a single GPU, CPU and disk for batched throughput. A single interactive request needs a separate latency evaluation.
- [InfiniGen, Lee et al.](https://www.usenix.org/conference/osdi24/presentation/lee) predicts which token entries matter for the next layer. Start with all required entries so approximation cannot explain an apparent win.
- [KIVI, Liu et al.](https://arxiv.org/abs/2402.02750v2) quantizes keys by channel and values by token. Treat this as a later accuracy and memory experiment. Hold precision fixed when comparing placement policies.
- [DirectKV, Luo and Shen](https://www.usenix.org/conference/osdi26/presentation/luo) targets coherent CPU–GPU systems with NVLink-C2C. Its transfer assumptions need fresh measurements on a PCIe laptop.

## A test that could disprove the idea

**Phase 1 measures feasibility.** Measure host-to-device and device-to-host copies separately across buffer sizes. For a layer requiring `B` bytes from the host and measured effective bandwidth `R` bytes/s, estimate copy time as `B / R` seconds at that rate. Compare that estimate with the preceding layer's measured computation time once a model runs. If the next layer already arrives before it is needed, fetching two layers early may only consume extra memory. If every layer needs more transfer time than compute time, looking further ahead cannot fix sustained bandwidth saturation.

**Later model experiment.** Freeze the adapter, weights, precision, prompts, token counts, seeds, allocator, total GPU budget including staging, host budget and power profile. Test single-request dense decoding with the same valid model inputs. Include GPU-only where it fits, synchronous host offload, fixed one-layer lookahead, and a bandwidth-aware lookahead. Run the separate Transformers reference where compatible. Use paired, interleaved repetitions after warmup and keep evaluation prompts and bandwidth conditions out of tuning.

**Hypothesis.** The adaptive policy reduces p95 time between generated tokens relative to fixed one-layer lookahead under changing copy throughput. Require matching reference logits within a documented tolerance and the same memory cap. Report per-run latency differences and their uncertainty, peak memory, bytes copied but never consumed, stalls, and maximum successful context. If accurate runs show no repeatable benefit, retain the simpler policy and publish the result. Novelty remains an open question.

[hf-readme]: https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/README.md
[hf-license]: https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/LICENSE
[hf-src]: https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/cache_utils.py#L1794-L1866
[hf-doc]: https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/docs/source/en/kv_cache.md#L115-L142
[trt-readme]: https://github.com/NVIDIA/TensorRT-LLM/blob/c0f3dc89180abf7637b909e5638beadb97e0813a/README.md
[trt-license]: https://github.com/NVIDIA/TensorRT-LLM/blob/c0f3dc89180abf7637b909e5638beadb97e0813a/LICENSE
[trt-hw]: https://github.com/NVIDIA/TensorRT-LLM/blob/c0f3dc89180abf7637b909e5638beadb97e0813a/docs/source/supported-hardware.md
[trt-policy]: https://github.com/NVIDIA/TensorRT-LLM/blob/c0f3dc89180abf7637b909e5638beadb97e0813a/docs/source/features/kvcache.md#L10-L28
[trt-offload]: https://github.com/NVIDIA/TensorRT-LLM/blob/c0f3dc89180abf7637b909e5638beadb97e0813a/docs/source/features/kvcache.md#L460-L464
[vllm-readme]: https://github.com/vllm-project/vllm/blob/a072c124bf6ad490609466d358139f2653c2b32b/README.md
[vllm-license]: https://github.com/vllm-project/vllm/blob/a072c124bf6ad490609466d358139f2653c2b32b/LICENSE
[vllm-src]: https://github.com/vllm-project/vllm/blob/a072c124bf6ad490609466d358139f2653c2b32b/docs/features/kv_offloading_usage.md
[llama-readme]: https://github.com/ggml-org/llama.cpp/blob/333ab2e26dcde7a169f85dade54aa1de3845265d/README.md
[llama-license]: https://github.com/ggml-org/llama.cpp/blob/333ab2e26dcde7a169f85dade54aa1de3845265d/LICENSE
[llama-hw]: https://github.com/ggml-org/llama.cpp/blob/333ab2e26dcde7a169f85dade54aa1de3845265d/docs/build.md#L178-L184
[llama-arg]: https://github.com/ggml-org/llama.cpp/blob/333ab2e26dcde7a169f85dade54aa1de3845265d/common/arg.cpp#L2510-L2516
[llama-buf]: https://github.com/ggml-org/llama.cpp/blob/333ab2e26dcde7a169f85dade54aa1de3845265d/src/llama-kv-cache.cpp#L227-L234
[llama-bench]: https://github.com/ggml-org/llama.cpp/blob/333ab2e26dcde7a169f85dade54aa1de3845265d/tools/llama-bench/README.md#L88-L96
[lm-readme]: https://github.com/LMCache/LMCache/blob/8cfce6020013085f8f28c8a1a1224fc32854d586/README.md
[lm-license]: https://github.com/LMCache/LMCache/blob/8cfce6020013085f8f28c8a1a1224fc32854d586/LICENSE
[lm-pol]: https://github.com/LMCache/LMCache/blob/8cfce6020013085f8f28c8a1a1224fc32854d586/lmcache/v1/distributed/eviction_policy/factory.py
[lm-prefetch]: https://github.com/LMCache/LMCache/blob/8cfce6020013085f8f28c8a1a1224fc32854d586/docs/source/mp/l2_storage/index.rst
[dynamo-readme]: https://github.com/ai-dynamo/dynamo/blob/4724d457fb7379368c524a330ee8fadb3971981f/README.md
[dynamo-license]: https://github.com/ai-dynamo/dynamo/blob/4724d457fb7379368c524a330ee8fadb3971981f/LICENSE
[dyn-kvcr]: https://github.com/ai-dynamo/dynamo/blob/4724d457fb7379368c524a330ee8fadb3971981f/docs/fern/pages/developer-guide/knowledge-base/kv-offload/kvcr.md#L8-L28
[dyn-depr]: https://github.com/ai-dynamo/dynamo/blob/4724d457fb7379368c524a330ee8fadb3971981f/docs/fern/pages/developer-guide/knowledge-base/kv-offload/integrations/overview.md#L37-L40
