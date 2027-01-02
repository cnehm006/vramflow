#!/usr/bin/env bash
# Keep instrumented runs separate from uninstrumented benchmark timings.
set -euo pipefail
cd "$(dirname "$0")/.."
san=build/deps/cuda_sanitizer_api-linux-x86_64-12.9.79-archive/compute-sanitizer/compute-sanitizer
if [[ ! -x $san ]]; then
    echo "Run bash scripts/fetch-cuda.sh --with-sanitizer first." >&2
    exit 1
fi
mkdir -p runs
out=$(mktemp -d runs/sanitizer-XXXXXXXX)
echo "Logs in $out"
"$san" --version | tee "$out/version.txt"
sha256sum build/{block_store_test,vramflow-transfer,vramflow-block-trace} > "$out/binaries.sha256"

run_check() {
    local name=$1
    shift
    local base=$out/$tool-$name
    echo "$tool $name"
    "$san" "${args[@]}" --error-exitcode 49 --log-file "$base.log" "$@" \
        > "$base.csv" 2> "$base.stderr" || {
        cat "$base.stderr" "$base.log" >&2
        exit 1
    }
    # The application can succeed even when instrumentation never started.
    grep -Eq ' ERROR SUMMARY: 0 errors$' "$base.log" || { cat "$base.log" >&2; exit 1; }
    if [[ $tool == memcheck ]]; then
        grep -Eq ' LEAK SUMMARY: 0 bytes leaked in 0 allocations$' "$base.log" ||
            { cat "$base.log" >&2; exit 1; }
    fi
}

for tool in memcheck initcheck; do
    args=(--tool "$tool")
    if [[ $tool == memcheck ]]; then
        args+=(--leak-check full --padding 32)
    else
        args+=(--check-api-memory-access yes)
    fi
    run_check store ./build/block_store_test
    for size in 1 65537 393216 16777216; do
        run_check transfer-$size ./build/vramflow-transfer --bytes "$size" --warmup 1 --trials 2
    done
    for size in 65537 393216 1048576; do
        run_check trace-$size ./build/vramflow-block-trace --bytes "$size" --warmup 1 --trials 2
    done
done

python3 - "$out" <<'PY'
import sys
from pathlib import Path
from tools import bench, block_trace

for path in Path(sys.argv[1]).glob("*.csv"):
    if path.stem.endswith("-store"):
        continue
    _, kind, size = path.stem.split("-")
    analyzer = {"transfer": bench, "trace": block_trace}[kind]
    analyzer.analyze(path.read_text(), int(size), 2)
print("All GPU memory checks and benchmark output checks passed.")
PY
