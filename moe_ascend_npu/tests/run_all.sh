#!/usr/bin/env bash
# Run independent CPU references, current SGLang integration and NPU Graph cases.
set -euo pipefail
physical=${1:?Usage: bash moe_ascend_npu/tests/run_all.sh PHYSICAL_NPU}
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${repo_root}"
export ASCEND_RT_VISIBLE_DEVICES="${physical}" ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0
export SGLANG_DSV41_910B=1
export MOE_CPU_OFFLOAD_NPU_PREFILL=0
export DSV41_NATIVE_DIR="${DSV41_NATIVE_DIR:-${repo_root}/../dsv4.1-npu-opt/sglang/build/cpu-offload-native}"
export MOE_OFFLOAD_NATIVE_DIR="${MOE_OFFLOAD_NATIVE_DIR:-${repo_root}/moe_ascend_npu/build/prefill}"
export NANOVLLM_TP_THREADS_PER_NODE="${NANOVLLM_TP_THREADS_PER_NODE:-2}"
export PYTHONPATH="${repo_root}/moe_ascend_npu/tests:${repo_root}/Int8-gemm/build/cpu/current:${PYTHONPATH:-}"
library=$(readlink -e -- Int8-gemm/build/cpu/current/nanovllm_ext*.so)
export MXFP4_BUILD_DIR="${repo_root}/Int8-gemm/build/tests/gemm"
python_bin=${DSV41_PYTHON:-python}
bash Int8-gemm/test/run_mxfp4.sh
"${python_bin}" moe_ascend_npu/tests/test_plugin.py
"${python_bin}" Int8-gemm/test/test_mxfp4_moe.py --library "${library}"
"${python_bin}" Int8-gemm/test/test_mxfp4_moe_checkpoint.py \
    "${DSV41_MODEL_PATH:-/mnt/models/DeepSeek-V4.1-Flash-1017}" --library "${library}" --stream
"${python_bin}" Int8-gemm/test/test_mxfp4_moe_npu.py --library "${library}" --cpu-tp 4
"${python_bin}" Int8-gemm/test/test_mxfp4_sglang.py --library "${library}" --npu-prefill
"${python_bin}" Int8-gemm/test/test_dsv41_shared_overlap.py --library "${library}"
"${python_bin}" moe_ascend_npu/tests/test_mxfp4_prefill_jit.py --physical "${physical}"
"${python_bin}" moe_ascend_npu/tests/test_mxfp4_prefill.py
