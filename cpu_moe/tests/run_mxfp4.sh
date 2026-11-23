#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
src_dir="$project_dir/src/core"
build_dir="${MXFP4_BUILD_DIR:-/tmp/moe-mxfp4-gemm}"
mkdir -p "$build_dir"
compiler="${CXX:-g++}"
flags=(-O3 -g -Wall -Wextra -std=c++17 -march=armv8.2-a+dotprod -I "$src_dir")
"$compiler" "${flags[@]}" "$src_dir/mxfp4_gemm.cpp" "$project_dir/tests/test_mxfp4_gemm.cpp" -o "$build_dir/test_mxfp4_gemm"
"$build_dir/test_mxfp4_gemm"
"$compiler" "${flags[@]}" "$src_dir/quarot_g32.cpp" "$project_dir/tests/test_quarot_g32.cpp" -o "$build_dir/test_quarot_g32"
"$build_dir/test_quarot_g32"
"$compiler" "${flags[@]}" -pthread "$src_dir/mxfp4_gemm.cpp" "$src_dir/mxfp4_moe.cpp" \
    "$project_dir/tests/test_mxfp4_repack.cpp" -lnuma -o "$build_dir/test_mxfp4_repack"
NANOVLLM_TP_THREADS_PER_NODE="${NANOVLLM_TP_THREADS_PER_NODE:-2}" \
    "$build_dir/test_mxfp4_repack"
"$compiler" "${flags[@]}" "$src_dir/mxfp4_gemm.cpp" "$project_dir/benchmarks/benchmark_mxfp4_gemm.cpp" -o "$build_dir/benchmark_mxfp4_gemm"
if [[ "${1:-}" == "--benchmark" ]]; then
    "$build_dir/benchmark_mxfp4_gemm" "${2:-0}"
fi
