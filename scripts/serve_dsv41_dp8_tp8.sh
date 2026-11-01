#!/usr/bin/env bash
# Eight ranks total; attention DP8/TP1 (default), DP4/TP2 or DP2/TP4.
# Routed MoE supports TP8/EP1 (default) through TP1/EP8, independently of attention DP.
set -eo pipefail
DSV41_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${DSV41_REPO_ROOT}"
source "${DSV41_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export ASCEND_DEVICE_ID=0
export MOE_DSV41_910B=1 MOE_DSV41_NPU_EXPERTS=1 MOE_DSV41_STREAM_EXPERTS=1 MOE_DSV41_W8A8=1
export SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_ENABLE_WAR_BARRIER=1
# Upstream uses TP8 reduce-scatter at attention DP8; DP4/DP2 retain
# its all-reduce + local scatter path over the combined MoE TP/EP group.
export SGLANG_DP_USE_REDUCE_SCATTER="${SGLANG_DP_USE_REDUCE_SCATTER:-1}"
# Variable-length collectives in this SGLang build require PyNCCL.
export SGLANG_DP_USE_GATHERV=0
# A cold JIT cache can compile while idle DP ranks await HCCL.
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export SGLANG_WARMUP_TIMEOUT="${SGLANG_WARMUP_TIMEOUT:-1800}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# AscendFlow launches directly on the ACL stream. Inline Torch submission avoids
# repeatedly draining a separate host queue at each Torch/AscendFlow boundary.
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export PYTHONPATH="${DSV41_REPO_ROOT}:${DSV41_REPO_ROOT}/moe_ascend_npu:${PYTHONPATH:-}"
export DSV41_NATIVE_DIR="${DSV41_NATIVE_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/sglang_dp8_tp8/native}"
# Every lazy operator created during this process must resolve the same build.
export DSV41_NATIVE_DIR="$(dirname -- "$(readlink -e -- "${DSV41_NATIVE_DIR}/libdsv41_kernels.so")")"
DSV41_PYTHON="${DSV41_PYTHON:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/.venv/bin/python}"
export DSV41_ATTN_DP_SIZE="${DSV41_ATTN_DP_SIZE:-8}"
case "${DSV41_ATTN_DP_SIZE}" in
    8|4|2) ;;
    *) echo "DSV41_ATTN_DP_SIZE must be 8, 4 or 2" >&2; exit 2 ;;
esac
export DSV41_MOE_EP_SIZE="${DSV41_MOE_EP_SIZE:-1}"
case "${DSV41_MOE_EP_SIZE}" in
    1|2|4|8) ;;
    *) echo "DSV41_MOE_EP_SIZE must be 1, 2, 4 or 8" >&2; exit 2 ;;
esac
DSV41_ATTN_TP_SIZE=$((8 / DSV41_ATTN_DP_SIZE))
DSV41_ENABLE_DSPARK="${DSV41_ENABLE_DSPARK:-0}"
DSV41_SPECULATIVE_ARGS=()
case "${DSV41_ENABLE_DSPARK}" in
    0) ;;
    1)
        if [[ "${DSV41_ATTN_TP_SIZE}" != 1 ]]; then
            echo "DSpark MoE draft currently requires attention DP8/TP1" >&2
            exit 2
        fi
        export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-static}"
        export SGLANG_DSPARK_USE_GREEDY_DRAFT="${SGLANG_DSPARK_USE_GREEDY_DRAFT:-1}"
        DSV41_SPECULATIVE_ARGS=(--speculative-algorithm DSPARK
            --speculative-dspark-block-size 5 --enable-dp-lm-head)
        ;;
    *) echo "DSV41_ENABLE_DSPARK must be 0 or 1" >&2; exit 2 ;;
esac
DSV41_REQUESTS=${DSV41_MAX_RUNNING_REQUESTS:-64}
DSV41_LOCAL_REQUESTS=$(((DSV41_REQUESTS + DSV41_ATTN_DP_SIZE - 1) / DSV41_ATTN_DP_SIZE))
DSV41_GRAPH_MAX=$(((DSV41_LOCAL_REQUESTS + DSV41_ATTN_TP_SIZE - 1) / DSV41_ATTN_TP_SIZE * DSV41_ATTN_TP_SIZE))
DSV41_GRAPH_BATCHES=()
for ((batch=DSV41_ATTN_TP_SIZE; batch<=DSV41_GRAPH_MAX; batch+=DSV41_ATTN_TP_SIZE)); do
    DSV41_GRAPH_BATCHES+=("${batch}")
done
"${DSV41_PYTHON}" scripts/check_dsv41_dp8_tp8.py
if [[ "${1:-}" == --check-only ]]; then exit 0; fi
# The global budget is divided by attention DP: default to 4096 tokens/rank.
# For single 16K requests, DSV41_PREFILL_CHUNK_SIZE=65536 gives 8192/rank.
# Decode Graph buckets align to attention TP and cover balanced global concurrency.
# BF16 shared/draft parameters need a larger static planning budget; the
# explicit max-total-tokens cap still bounds the allocated KV pool.
exec "${DSV41_PYTHON}" -m sglang.launch_server \
    --model-path "${DSV41_MODEL_PATH:-/mnt/models/DeepSeek-V4.1-Flash-1017}" \
    --tp-size 8 --attn-dp-size "${DSV41_ATTN_DP_SIZE}" --dp-size 1 --ep-size "${DSV41_MOE_EP_SIZE}" \
    --device npu --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --disable-shared-experts-fusion --moe-a2a-backend none \
    --mm-attention-backend ascend_attn --image-processor-backend pil \
    --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41 \
    --attention-backend dsv4 --cuda-graph-bs-decode "${DSV41_GRAPH_BATCHES[@]}" \
    "${DSV41_SPECULATIVE_ARGS[@]}" \
    --watchdog-timeout 1800 \
    --max-running-requests "${DSV41_MAX_RUNNING_REQUESTS:-64}" \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE:-$((4096 * DSV41_ATTN_DP_SIZE))}" \
    --max-total-tokens "${DSV41_MAX_TOTAL_TOKENS:-262144}" \
    --context-length "${DSV41_CONTEXT_LENGTH:-65536}" \
    --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC:-0.90}" \
    --host 127.0.0.1 --port "${DSV41_PORT:-31088}" "$@"
