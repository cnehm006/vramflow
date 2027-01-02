# Release checklist

The first release targets a single NVIDIA GPU, one small transformer and lossless KV storage. Each milestone ends with a reproducible demonstration and a review of the measurements. Time estimates assume part-time work and are subject to revision.

## 0. Define the scheduling question

- [x] [Review prior work](prior-art.md) on active decoding and reuse across requests.
- [x] Define the [controlled comparison and rejection rule](prior-art.md#a-test-that-could-disprove-the-idea) for one dense request under fixed memory limits.

**Review.** What would show that adapting the lookahead helps beyond choosing a better fixed depth? Phase 4 will test the hypothesis.

## 1. Establish the baseline · week 1

- [x] Confirm Linux GPU visibility and identify the available compiler and profiling tools.
- [x] Calculate a KV memory budget including the space reserved for weights, temporary allocations and safety margin.
- [x] Run transfer experiments in both directions, varying memory type, API and payload size.
- [x] Check every round trip, include warm-ups and repeat runs. Preserve [raw data and reproduction instructions](../results/transfer-01/).
- [x] Check that another checkout builds and the [CPU tests run without a GPU](https://github.com/cnehm006/vramflow/actions/runs/52644984485).
- [x] [Repeat both benchmarks](../results/audit-01/) on a clean checkout after strengthening byte checks.
- [x] Measure [384 KiB copies](../results/kv-block-01/) at the model's actual block size and compare API return with completion.
- [ ] Review timing limits, variation, and an example with the maintainer.

**Exit condition** — Explain why a copy call can return before data is ready, and reproduce the completed-transfer measurements without corruption. A performance advantage is not required.

## 2. Manage fixed-size blocks · weeks 2–3

- [x] Define [allocation lifetimes, generation checks and transfer states](decisions.md#when-a-slot-can-be-reused).
- [x] Build [bounded host and device pools](decisions.md#moving-blocks-between-the-two-pools). Test stale handles, out-of-memory recovery, cancellation, shutdown and eviction during transfers.
- [x] Demonstrate safe asynchronous movement and [compare traces against synchronous movement](../results/blocks-01/).
- [x] [Inject device and cleanup failures](../tests/block_store_fault_test.cpp), run Compute Sanitizer and [check copy overlap](../results/kv-block-01/#did-the-copies-overlap) in a separate GPU trace.
- [x] [Measure CPU eviction decisions](../results/eviction-01/) before and after indexing device slots, including the cost of updating recency.

**Review.** With two resident blocks, why does the asynchronous path need a third device slot? When could the blocking path reuse the victim's slot? Explain what a successful transfer event tells us and what the timing data cannot establish about model throughput.

## 3. Validate inference · weeks 4–5

- [x] Test [chunked attention](../tests/test_attention.py) against a PyTorch reference with dtype-specific tolerances, causal masks and extreme inputs.
- [x] Pin [SmolLM2-135M and the Transformers cache interface](inference.md). Compare [logits and deterministic generation](../results/inference-01/) with and without offload.
- [x] [Compare block, layer and GPU cache layouts](../results/speed-01/) with the same FP32 model, split prefill and token checks.

**Review.** Why is it wrong to average the attention outputs of two unequal blocks? In the longest run, why did the adapter read 4,050 MiB from RAM when the finished blocks occupied only 348.75 MiB?

## 4. Evaluate adaptive scheduling · weeks 6–7

- [ ] Compare fixed and adaptive lookahead in the same adapter under equal memory limits. Include synchronous offload, GPU-only where it fits and stock Transformers offload where compatible as separate references.
- [ ] Report maximum successful context, time to first token, median and p95 decode latency, transfer volume and stalled time. Include failures and held-out workloads.

## 5. Make it reproducible · weeks 8–10

- [ ] Reproduce a small run on a clean checkout and archive the exact configuration, trace, software versions and raw data.
- [ ] Build a replay from real telemetry. Publish the architecture, evidence, limitations, demo and licensing decisions.

Keep quantization, SSD spill, hybrid CPU attention, service APIs and multi-GPU experiments out of the first release unless the data changes the plan.
