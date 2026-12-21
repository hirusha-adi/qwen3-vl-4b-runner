#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -x /usr/bin/g++-15 && -z "${CXX:-}" ]]; then
    export CXX=/usr/bin/g++-15 CC=/usr/bin/gcc-15 CUDAHOSTCXX=/usr/bin/g++-15
fi
dir="${BUILD_DIR:-build}"
cmake -S . -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$dir" --parallel "${JOBS:-8}" --target qvl qvl-pack test_attention test_projection
if [[ "${REFERENCE:-0}" == 1 ]]; then
    cmake --build "$dir" --parallel "${JOBS:-8}" --target qvl-ref llama-bench
fi
if [[ "${VISION:-0}" == 1 ]]; then
    cmake --build "$dir" --parallel "${JOBS:-8}" --target llama-mtmd-cli
fi
