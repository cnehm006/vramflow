#!/usr/bin/env bash
# Project-local CUDA 12.9.1 components from NVIDIA's redistribution manifest.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -gt 1 || ($# -eq 1 && $1 != --with-sanitizer) ]]; then
    echo "Usage: bash scripts/fetch-cuda.sh [--with-sanitizer]" >&2
    exit 2
fi
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "This helper supports x86-64 Linux and WSL2. Use your installed CUDA Toolkit on other platforms." >&2
    exit 1
fi

mkdir -p build/deps
cd build/deps
fetch() {
    local component=$1 version=$2 digest=$3
    local archive="$component-linux-x86_64-$version-archive.tar.xz"
    if [[ ! -f $archive ]]; then
        curl --fail --show-error --location --retry 2 --output "$archive.part" \
            "https://developer.download.nvidia.com/compute/cuda/redist/$component/linux-x86_64/$archive"
        echo "$digest  $archive.part" | sha256sum --check -
        mv "$archive.part" "$archive"
    fi
    echo "$digest  $archive" | sha256sum --check -
    tar -xJf "$archive"
}

fetch cuda_cudart 12.9.79 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
# The public runtime headers include crt/host_defines.h from the compiler package.
fetch cuda_nvcc 12.9.86 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
if [[ $# -eq 1 ]]; then
    fetch cuda_sanitizer_api 12.9.79 e23aad21132ff58b92a22aad372a7048793400b79c625665d325d4ecec6979bf
fi
