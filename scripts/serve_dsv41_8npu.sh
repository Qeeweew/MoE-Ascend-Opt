#!/usr/bin/env bash
# Eight physical NPUs: attention DP8/TP1 + MoE EP8 + DSpark, automatic KV sizing.
set -eo pipefail
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
source "$(dirname -- "${BASH_SOURCE[0]}")/dsv41_common.sh" "$@"

export MOE_DSV41_NPU_EXPERTS=1
export SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
export MOE_DSV41_MOE_SP="${MOE_DSV41_MOE_SP:-1}"
export SGLANG_DP_USE_REDUCE_SCATTER="${SGLANG_DP_USE_REDUCE_SCATTER:-1}"
# This SGLang build's variable-length collectives require PyNCCL.
export SGLANG_DP_USE_GATHERV=0
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
DSV41_ATTN_DP_SIZE=$(dsv41_option --attn-dp-size "${DSV41_ATTN_DP_SIZE:-8}")
DSV41_MOE_EP_SIZE=$(dsv41_option --ep-size "${DSV41_MOE_EP_SIZE:-8}")
export DSV41_ATTN_DP_SIZE DSV41_MOE_EP_SIZE
# Keep other optional topologies available through their existing paged path.
DSV41_BOUNDED_DEFAULT=0
if [[ ( "${DSV41_ATTN_DP_SIZE}" == 4 || "${DSV41_ATTN_DP_SIZE}" == 8 ) && "${DSV41_MOE_EP_SIZE}" == 8 ]]; then
    DSV41_BOUNDED_DEFAULT=1
fi
DSV41_ENABLE_CED="${DSV41_ENABLE_CED:-${DSV41_BOUNDED_DEFAULT}}"
DSV41_ENABLE_ENCODER_REPLAY="${DSV41_ENABLE_ENCODER_REPLAY:-${DSV41_BOUNDED_DEFAULT}}"
DSV41_PREFILL_FEATURE_ARGS=()
case "${DSV41_ENABLE_CED}" in
    0) ;;
    1) DSV41_PREFILL_FEATURE_ARGS+=(--enable-decoder-swa-bounded-replay) ;;
    *) echo "DSV41_ENABLE_CED must be 0 or 1" >&2; exit 2 ;;
esac
case "${DSV41_ENABLE_ENCODER_REPLAY}" in
    0) ;;
    1) DSV41_PREFILL_FEATURE_ARGS+=(--enable-encoder-swa-bounded-replay) ;;
    *) echo "DSV41_ENABLE_ENCODER_REPLAY must be 0 or 1" >&2; exit 2 ;;
esac
case "${DSV41_ATTN_DP_SIZE}" in
    2|4|8) ;;
    *) echo "DSV41_ATTN_DP_SIZE must be 8, 4 or 2" >&2; exit 2 ;;
esac
case "${DSV41_MOE_EP_SIZE}" in
    1|2|4|8) ;;
    *) echo "DSV41_MOE_EP_SIZE must be 1, 2, 4 or 8" >&2; exit 2 ;;
esac
if [[ "$(dsv41_option --tp-size 8)" != 8 ]]; then
    echo "The eight-card profile requires --tp-size 8" >&2
    exit 2
fi
DSV41_ATTN_TP_SIZE=$((8 / DSV41_ATTN_DP_SIZE))
DSV41_LOCAL_PREFILL=8192
if [[ "${DSV41_ENABLE_DSPARK}" == 1 ]]; then
    if [[ "${DSV41_ATTN_TP_SIZE}" != 1 && ! ( "${DSV41_ATTN_DP_SIZE}" == 4 && "${DSV41_MOE_EP_SIZE}" == 8 ) ]]; then
        echo "DSpark requires attention DP8/TP1 or DP4/TP2 with MoE EP8" >&2
        exit 2
    fi
    DSV41_SPECULATIVE_ARGS+=(--enable-dp-lm-head)
    if [[ "${DSV41_MOE_EP_SIZE}" == 8 ]]; then
        # Both supported attention topologies use the same global token budget.
        DSV41_LOCAL_PREFILL=$((32768 / DSV41_ATTN_DP_SIZE))
    fi
fi
DSV41_KV_CAP_ARGS=()
if [[ -n "${DSV41_MAX_TOTAL_TOKENS:-}" ]]; then
    dsv41_positive_integer max-total-tokens "${DSV41_MAX_TOTAL_TOKENS}"
    DSV41_KV_CAP_ARGS+=(--max-total-tokens "${DSV41_MAX_TOTAL_TOKENS}")
fi
DSV41_REQUESTS=$(dsv41_option --max-running-requests "${DSV41_MAX_RUNNING_REQUESTS:-64}")
dsv41_positive_integer max-running-requests "${DSV41_REQUESTS}"
DSV41_LOCAL_REQUESTS=$(((DSV41_REQUESTS + DSV41_ATTN_DP_SIZE - 1) / DSV41_ATTN_DP_SIZE))
DSV41_GRAPH_MAX=$(((DSV41_LOCAL_REQUESTS + DSV41_ATTN_TP_SIZE - 1) / DSV41_ATTN_TP_SIZE * DSV41_ATTN_TP_SIZE))
DSV41_GRAPH_BATCHES=()
DSV41_GRAPH_STEP=${DSV41_ATTN_TP_SIZE}
if [[ "${DSV41_ENABLE_DSPARK}" == 1 && "${DSV41_ATTN_DP_SIZE}" == 4 && "${DSV41_MOE_EP_SIZE}" == 8 && "${MOE_DSV41_MOE_SP}" == 1 ]]; then
    # MoE-SP handles odd token rows inside its HCCL payloads.
    DSV41_GRAPH_STEP=1
fi
for ((batch=DSV41_GRAPH_STEP; batch<=DSV41_GRAPH_MAX; batch+=DSV41_GRAPH_STEP)); do
    DSV41_GRAPH_BATCHES+=("${batch}")
done
# DSpark inherits refill batching: at local capacity 8 it otherwise waits for
# two free slots and can strand the eighth request. Trailing user args win.
"${DSV41_PYTHON}" scripts/check_dsv41.py --mode 8npu
if [[ "${DSV41_CHECK_ONLY}" == 1 ]]; then exit 0; fi
exec "${DSV41_PYTHON}" -m sglang.launch_server \
    "${DSV41_MODEL_ARGS[@]}" \
    --tp-size 8 --attn-dp-size "${DSV41_ATTN_DP_SIZE}" --dp-size 1 --ep-size "${DSV41_MOE_EP_SIZE}" \
    --moe-a2a-backend none "${DSV41_SPECULATIVE_ARGS[@]}" \
    "${DSV41_PREFILL_FEATURE_ARGS[@]}" \
    --cuda-graph-bs-decode "${DSV41_GRAPH_BATCHES[@]}" \
    --max-running-requests "${DSV41_REQUESTS}" \
    --min-free-slots-delay 1 \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE:-$((DSV41_LOCAL_PREFILL * DSV41_ATTN_DP_SIZE))}" \
    "${DSV41_KV_CAP_ARGS[@]}" \
    --context-length "${DSV41_CONTEXT_LENGTH:-1048576}" \
    --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC:-0.88}" \
    --host 127.0.0.1 --port "${DSV41_PORT:-31088}" "${DSV41_ARGS[@]}"
