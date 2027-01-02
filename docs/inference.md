# Reproduce the inference check

The experiment runs a fixed [SmolLM2-135M revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
on one NVIDIA GPU. It compares full-vocabulary scores and greedy token IDs.
Both paths must fit in memory. This is a correctness check, so timings and
maximum context gains are outside its scope.

## Set up on Ubuntu or WSL2

Use Python 3.12 with venv and development headers, CMake, a C++20 compiler,
curl, tar and xz. The tested GPU stack uses a CUDA 12.8 PyTorch wheel and
the local CUDA 12.9 headers and runtime from the transfer tests. Allow
several GB for the Python environment. Run from the repository root.

```bash
python3 -m venv "$HOME/.venvs/vramflow-3"
source "$HOME/.venvs/vramflow-3/bin/activate"
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r inference/requirements.txt
bash scripts/fetch-cuda.sh
cmake -S . -B build/phase3 -DCMAKE_BUILD_TYPE=Release -DVRAMFLOW_LOCAL_CUDA=ON \
  -DVRAMFLOW_PYTHON=ON -DVRAMFLOW_GPU_TESTS=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/phase3 -j 4
export PYTHONPATH=build/phase3
ctest --test-dir build/phase3 --output-on-failure
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
python -m inference.model
```

The final command downloads about 271 MB into `models/smollm2-135m`.
It checks SHA-256 digests of the config, tokenizer and safetensors weights.
The [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) lists
Apache-2.0. Model weights stay out of Git. No API key or paid service is
required. The check uses local files and loads no custom model code.

## Run

In a fresh shell, reactivate the environment and set `PYTHONPATH` again.
Choose a new output directory for each run.

```bash
source "$HOME/.venvs/vramflow-3/bin/activate"
export PYTHONPATH=build/phase3
python -m inference.validate --out runs/quick
python -m inference.validate --suite full --out runs/full
```

The short run starts two independent sequences at 255 tokens each. The first
decode input seals a 256-token block for each of 30 layers. The full run also
checks prompts of 2,048, 4,096 and 8,184 tokens. Eight greedy decisions bring
the longest sequence to 8,192 tokens. The last prediction is never fed back,
so the longest cache actually used contains 8,191 tokens.

The reference uses the Transformers SDPA backend, GPU DynamicCache and
one prefill call per batch. VRAMFlow processes up to 1,024 input tokens at a
time, then generates one token at a time. Each path feeds back its own top
choice for a fixed number of steps. Each starts with a fresh cache. The two
deterministic synthetic inputs are generated in [validate.py](../inference/validate.py).
The first short prediction uses no offloaded history yet.

Each row in `validation.json` summarizes one comparison over all 49,152
scores. Any non-finite score, error above 0.002 or differing token fails
the run. The file records both top choices, the maximum and mean absolute
error and aggregate transfer counts. It does not store prompts or full
logits. See the [design notes](decisions.md) for the cache contract and
precision limits.

## Time the same request with three cache layouts

After setup, run the short benchmark or add `--suite full` for all four
cases. Choose a fresh output directory and supply your own power conditions.

```bash
PYTHONPATH=build/phase3 OMP_NUM_THREADS=2 python -m inference.benchmark \
  --suite full --out runs/speed --power-note "AC, Windows Balanced. WSL2, clocks not locked."
```

The benchmark compares the original `stream_logits` path, the optional
[`layer_logits` path](../inference/layer.py) and a GPU-only DynamicCache.
All three use the same 1,024-token prefill chunks, full FP32 precision,
inputs and eight greedy choices. Each has a fresh cache per request.
An untimed replay checks every score against the unsplit GPU reference.
One additional ID-only request per mode warms the timing path. The six
timed rounds cover all mode orders and verify every returned token ID.

`metadata.json` stores host wall times in nanoseconds. Request time starts
with model and inputs on device, includes cache setup and teardown, and
ends after synchronization. First-token time ends when the first ID arrives
on the host. The seven remaining intervals measure decode. Timed calls
return only IDs. Peak allocated bytes include the loaded model and live
PyTorch CUDA tensors. They exclude pinned RAM, allocator reserves, driver
overhead and allocations outside PyTorch. PyTorch can reuse cached pinned
allocations across requests while the native pool allocates on each request.
