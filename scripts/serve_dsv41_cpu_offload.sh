#!/usr/bin/env bash
# One physical NPU, compressed CPU experts, target/draft NPU Graph enabled.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${repo_root}"
source "${DSV41_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export ASCEND_DEVICE_ID=0 SGLANG_DSV41_910B=1 MOE_CPU_OFFLOAD=1
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export SGLANG_ENABLE_WAR_BARRIER=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NANOVLLM_TP_SIZE="${NANOVLLM_TP_SIZE:-4}"
export NANOVLLM_TP_THREADS_PER_NODE="${NANOVLLM_TP_THREADS_PER_NODE:-20}"
export NANOVLLM_LIBRARY_DIR="${NANOVLLM_LIBRARY_DIR:-${repo_root}/Int8-gemm/build/cpu/current}"
export PYTHONPATH="${NANOVLLM_LIBRARY_DIR}:${PYTHONPATH:-}"
export DSV41_SGLANG_ROOT="${DSV41_SGLANG_ROOT:-${repo_root}/../dsv4.1-npu-opt/sglang}"
export DSV41_NATIVE_DIR="${DSV41_NATIVE_DIR:-${DSV41_SGLANG_ROOT}/build/cpu-offload-native}"
export DSV41_JIT_CACHE_DIR="${DSV41_JIT_CACHE_DIR:-${repo_root}/moe_ascend_npu/build/jit-cache}"
export MOE_OFFLOAD_NATIVE_DIR="${MOE_OFFLOAD_NATIVE_DIR:-${repo_root}/moe_ascend_npu/build/prefill}"
export MOE_CPU_OFFLOAD_NPU_PREFILL="${MOE_CPU_OFFLOAD_NPU_PREFILL:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,per_process_memory_fraction:0.94}"
if [[ -n "${DSV41_PROFILE_DIR:-}" ]]; then
    mkdir -p -- "${DSV41_PROFILE_DIR}"
    export NANOVLLM_MXFP4_PROFILE="$(cd -- "${DSV41_PROFILE_DIR}" && pwd)/cpu_moe"
    if [[ "${DSV41_ENABLE_DSPARK:-1}" == 1 ]]; then
        export SGLANG_DSPARK_DEBUG_DUMP="${SGLANG_DSPARK_DEBUG_DUMP:-all}"
    fi
fi

python_bin="${DSV41_PYTHON:-python}"
export NANOVLLM_LIBRARY_DIR="$(readlink -e -- "${NANOVLLM_LIBRARY_DIR}")"
export DSV41_NATIVE_DIR="$(dirname -- "$(readlink -e -- "${DSV41_NATIVE_DIR}/libdsv41_kernels.so")")"
if [[ "${MOE_CPU_OFFLOAD_NPU_PREFILL}" == 1 ]]; then
    export MOE_OFFLOAD_NATIVE_DIR="$(dirname -- "$(readlink -e -- "${MOE_OFFLOAD_NATIVE_DIR}/libmoe_offload_kernels.so")")"
elif [[ "${MOE_CPU_OFFLOAD_NPU_PREFILL}" != 0 ]]; then
    echo "MOE_CPU_OFFLOAD_NPU_PREFILL must be 0 or 1" >&2
    exit 2
fi
"${python_bin}" scripts/check_cpu_offload.py
if [[ "${1:-}" == --check-only ]]; then exit 0; fi

requests="${DSV41_MAX_RUNNING_REQUESTS:-8}"
arguments=("$@")
for ((index=0; index<${#arguments[@]}; index++)); do
    case "${arguments[index]}" in
        --max-running-requests) requests=${arguments[index+1]:-} ;;
        --max-running-requests=*) requests=${arguments[index]#*=} ;;
    esac
done
if [[ ! "${requests}" =~ ^[1-9][0-9]*$ ]]; then
    echo "DSV41_MAX_RUNNING_REQUESTS must be positive" >&2
    exit 2
fi
graph_batches=()
for ((batch=1; batch<=requests; batch++)); do graph_batches+=("${batch}"); done
features=()
for setting in DSV41_ENABLE_CED DSV41_ENABLE_ENCODER_REPLAY DSV41_ENABLE_DSPARK; do
    value=${!setting:-1}
    if [[ "${value}" != 0 && "${value}" != 1 ]]; then
        echo "${setting} must be 0 or 1" >&2
        exit 2
    fi
done
if [[ "${DSV41_ENABLE_CED:-1}" == 1 ]]; then
    features+=(--enable-decoder-swa-bounded-replay)
fi
if [[ "${DSV41_ENABLE_ENCODER_REPLAY:-1}" == 1 ]]; then
    features+=(--enable-encoder-swa-bounded-replay)
fi
if [[ "${DSV41_ENABLE_DSPARK:-1}" == 1 ]]; then
    export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_USE_GREEDY_DRAFT=1
    features+=(--speculative-algorithm DSPARK --speculative-dspark-block-size 5)
fi
exec "${python_bin}" -m moe_ascend_npu.serve \
    --model-path "${DSV41_MODEL_PATH:-/mnt/models/DeepSeek-V4.1-Flash-1017}" \
    --device npu --dtype bfloat16 --kv-cache-dtype bfloat16 --page-size 128 \
    --tp-size 1 --enable-moe-offload --moe-offload-quant-type mxfp4 \
    --disable-shared-experts-fusion --attention-backend dsv4 \
    --mm-attention-backend ascend_attn --image-processor-backend pil \
    --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41 \
    --enable-cache-report "${features[@]}" \
    --cuda-graph-bs-decode "${graph_batches[@]}" \
    --max-running-requests "${requests}" \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE:-32768}" \
    --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC:-0.60}" \
    --watchdog-timeout "${DSV41_WATCHDOG_TIMEOUT:-1800}" \
    --host 127.0.0.1 --port "${DSV41_PORT:-31086}" "$@"
