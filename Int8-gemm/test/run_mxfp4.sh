#!/usr/bin/env bash
set -euo pipefail
src_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${MXFP4_BUILD_DIR:-/tmp/moe-mxfp4-gemm}"
mkdir -p "$build_dir"
compiler="${CXX:-g++}"
flags=(-O3 -g -Wall -Wextra -std=c++17 -march=armv8.2-a+dotprod -I "$src_dir")
"$compiler" "${flags[@]}" "$src_dir/mxfp4_gemm.cpp" "$src_dir/test/test_mxfp4_gemm.cpp" -o "$build_dir/test_mxfp4_gemm"
"$build_dir/test_mxfp4_gemm"
"$compiler" "${flags[@]}" "$src_dir/mxfp4_gemm.cpp" "$src_dir/test/benchmark_mxfp4_gemm.cpp" -o "$build_dir/benchmark_mxfp4_gemm"
if [[ "${1:-}" == "--benchmark" ]]; then
    "$build_dir/benchmark_mxfp4_gemm" "${2:-0}"
fi
