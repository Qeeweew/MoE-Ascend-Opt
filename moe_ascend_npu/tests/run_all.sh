#!/usr/bin/env bash
# Run independent CPU references, current SGLang integration and NPU Graph cases.
set -euo pipefail
physical=${1:?Usage: bash moe_ascend_npu/tests/run_all.sh PHYSICAL_NPU}
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${repo_root}"
export ASCEND_RT_VISIBLE_DEVICES="${physical}" ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0
export SGLANG_DSV41_910B=1
export MOE_CPU_OFFLOAD_NPU_PREFILL=0
export DSV41_NATIVE_DIR="${DSV41_NATIVE_DIR:-${repo_root}/../dsv4.1-npu-opt/sglang/build/dsv41}"
export MOE_OFFLOAD_NATIVE_DIR="${MOE_OFFLOAD_NATIVE_DIR:-${repo_root}/moe_ascend_npu/build/prefill}"
export NANOVLLM_TP_THREADS_PER_NODE="${NANOVLLM_TP_THREADS_PER_NODE:-2}"
DSV41_NATIVE_DIR=$(dirname -- "$(readlink -e -- "${DSV41_NATIVE_DIR}/libdsv41_kernels.so")")
MOE_OFFLOAD_NATIVE_DIR=$(dirname -- "$(readlink -e -- "${MOE_OFFLOAD_NATIVE_DIR}/libmoe_offload_kernels.so")")
library=$(readlink -e -- cpu_moe/build/cpu/current/nanovllm_ext*.so)
export PYTHONPATH="${repo_root}:${repo_root}/moe_ascend_npu/tests:$(dirname -- "${library}"):${PYTHONPATH:-}"
export MXFP4_BUILD_DIR="${repo_root}/cpu_moe/build/tests/gemm"
python_bin=${DSV41_PYTHON:-python}
bash cpu_moe/tests/run_mxfp4.sh
"${python_bin}" moe_ascend_npu/tests/test_plugin.py
"${python_bin}" cpu_moe/tests/test_mxfp4_moe.py --library "${library}"
"${python_bin}" cpu_moe/tests/test_mxfp4_moe_checkpoint.py \
    "${DSV41_MODEL_PATH:-/mnt/models/DeepSeek-V4.1-Flash-1017}" --library "${library}" --stream
"${python_bin}" cpu_moe/tests/test_mxfp4_moe_npu.py --library "${library}" --cpu-tp 4
"${python_bin}" cpu_moe/tests/test_mxfp4_sglang.py --library "${library}" --npu-prefill
"${python_bin}" cpu_moe/tests/test_dsv41_shared_overlap.py --library "${library}"
"${python_bin}" moe_ascend_npu/tests/test_mxfp4_prefill_jit.py --physical "${physical}"
"${python_bin}" moe_ascend_npu/tests/test_mxfp4_prefill.py
"${python_bin}" cpu_moe/tests/test_quarot_moe.py --library "${library}"
"${python_bin}" cpu_moe/tests/test_quarot_sglang.py
"${python_bin}" moe_ascend_npu/tests/test_quarot_prefill.py
