#!/usr/bin/env bash
# Eight ranks: attention DP4/TP2, MoE EP8, BF16 draft DSpark, 1M context.
# Explicit environment overrides retain the other qualified topologies.
set -eo pipefail
DSV41_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${DSV41_REPO_ROOT}"
source "${DSV41_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export ASCEND_DEVICE_ID=0
export MOE_DSV41_910B=1 MOE_DSV41_NPU_EXPERTS=1 MOE_DSV41_STREAM_EXPERTS=1 MOE_DSV41_W8A8=1
export SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_ENABLE_WAR_BARRIER=1
# Equal-padded MoE batches use EP8 AG/RS and restore local tokens over TP2.
export MOE_DSV41_MOE_SP="${MOE_DSV41_MOE_SP:-1}"
# Other layouts retain the upstream DP8 reduce-scatter or all-reduce path.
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
# Keep physical HBM available for CANN's allocations outside the Torch cache.
# The KV pool remains bounded separately by max-total-tokens below.
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,per_process_memory_fraction:0.94}"
export PYTHONPATH="${DSV41_REPO_ROOT}:${DSV41_REPO_ROOT}/moe_ascend_npu:${PYTHONPATH:-}"
export DSV41_NATIVE_DIR="${DSV41_NATIVE_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/sglang_dp8_tp8/native}"
# Every lazy operator created during this process must resolve the same build.
export DSV41_NATIVE_DIR="$(dirname -- "$(readlink -e -- "${DSV41_NATIVE_DIR}/libdsv41_kernels.so")")"
DSV41_PYTHON="${DSV41_PYTHON:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/.venv/bin/python}"
export DSV41_ATTN_DP_SIZE="${DSV41_ATTN_DP_SIZE:-4}"
case "${DSV41_ATTN_DP_SIZE}" in
    8|4|2) ;;
    *) echo "DSV41_ATTN_DP_SIZE must be 8, 4 or 2" >&2; exit 2 ;;
esac
export DSV41_MOE_EP_SIZE="${DSV41_MOE_EP_SIZE:-8}"
case "${DSV41_MOE_EP_SIZE}" in
    1|2|4|8) ;;
    *) echo "DSV41_MOE_EP_SIZE must be 1, 2, 4 or 8" >&2; exit 2 ;;
esac
DSV41_ATTN_TP_SIZE=$((8 / DSV41_ATTN_DP_SIZE))
DSV41_ENABLE_DSPARK="${DSV41_ENABLE_DSPARK:-1}"
DSV41_SPECULATIVE_ARGS=()
case "${DSV41_ENABLE_DSPARK}" in
    0) ;;
    1)
        if [[ "${DSV41_ATTN_TP_SIZE}" != 1 && ! ( "${DSV41_ATTN_DP_SIZE}" == 4 && "${DSV41_MOE_EP_SIZE}" == 8 ) ]]; then
            echo "DSpark requires attention DP8/TP1 or DP4/TP2 with MoE EP8" >&2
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
# The global prefill budget is divided by attention DP. DSpark + EP8 needs
# headroom for simultaneous DP prefill activations alongside the 1M KV pool.
DSV41_LOCAL_PREFILL=8192
if [[ "${DSV41_ENABLE_DSPARK}" == 1 && "${DSV41_ATTN_DP_SIZE}" == 4 && "${DSV41_MOE_EP_SIZE}" == 8 ]]; then
    DSV41_LOCAL_PREFILL=4096
fi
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
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE:-$((DSV41_LOCAL_PREFILL * DSV41_ATTN_DP_SIZE))}" \
    --max-total-tokens "${DSV41_MAX_TOTAL_TOKENS:-1048832}" \
    --context-length "${DSV41_CONTEXT_LENGTH:-1048576}" \
    --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC:-0.94}" \
    --host 127.0.0.1 --port "${DSV41_PORT:-31088}" "$@"
