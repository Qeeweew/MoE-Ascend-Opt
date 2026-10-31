#!/usr/bin/env bash
# Eight ranks total: attention DP8/TP1, resident routed MoE TP8/EP1.
set -eo pipefail
DSV41_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${DSV41_REPO_ROOT}"
source "${DSV41_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export ASCEND_DEVICE_ID=0
export MOE_DSV41_910B=1 MOE_DSV41_NPU_EXPERTS=1 MOE_DSV41_STREAM_EXPERTS=1 MOE_DSV41_W8A8=1
export SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_ENABLE_WAR_BARRIER=1
# The resident experts are TP-sharded: combine their partials directly into
# each attention DP rank, avoiding all-reduce followed by zero/copy scatter.
export SGLANG_DP_USE_REDUCE_SCATTER="${SGLANG_DP_USE_REDUCE_SCATTER:-1}"
# A cold JIT cache can compile while idle DP ranks await HCCL.
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT:-1800}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${DSV41_REPO_ROOT}:${DSV41_REPO_ROOT}/moe_ascend_npu:${PYTHONPATH:-}"
export DSV41_NATIVE_DIR="${DSV41_NATIVE_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/sglang_dp8_tp8/native}"
# Every lazy operator created during this process must resolve the same build.
export DSV41_NATIVE_DIR="$(dirname -- "$(readlink -e -- "${DSV41_NATIVE_DIR}/libdsv41_kernels.so")")"
DSV41_PYTHON="${DSV41_PYTHON:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/.venv/bin/python}"
"${DSV41_PYTHON}" scripts/check_dsv41_dp8_tp8.py
if [[ "${1:-}" == --check-only ]]; then exit 0; fi
# SGLang divides this global budget by attention DP8: 16384 -> 2048/rank.
# Larger chunks need measurement: 4096/8192 per rank currently regress TTFT.
# Decode Graph buckets are per attention DP rank: balanced 64 requests use bs8.
# That local-bs8 graph also captures TP8 MoE gather/compute over all 64 rows.
exec "${DSV41_PYTHON}" -m sglang.launch_server \
    --model-path "${DSV41_MODEL_PATH:-/mnt/models/DeepSeek-V4.1-Flash-1017}" \
    --tp-size 8 --attn-dp-size 8 --dp-size 1 --ep-size 1 \
    --device npu --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --disable-shared-experts-fusion --moe-a2a-backend none \
    --mm-attention-backend ascend_attn --image-processor-backend pil \
    --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41 \
    --attention-backend dsv4 --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 \
    --watchdog-timeout 1800 \
    --max-running-requests "${DSV41_MAX_RUNNING_REQUESTS:-64}" \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE:-16384}" \
    --max-total-tokens "${DSV41_MAX_TOTAL_TOKENS:-1048576}" \
    --context-length "${DSV41_CONTEXT_LENGTH:-1048576}" \
    --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC:-0.90}" \
    --host 127.0.0.1 --port "${DSV41_PORT:-31088}" "$@"
