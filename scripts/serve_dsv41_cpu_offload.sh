#!/usr/bin/env bash
# Single physical NPU; compressed MXFP4 CPU MoE with NUMA TP4 x 20 workers.
set -eo pipefail
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
source "$(dirname -- "${BASH_SOURCE[0]}")/dsv41_common.sh" "$@"

# Do not inherit the resident-expert / distributed-MoE mode from an eight-card shell.
export MOE_DSV41_NPU_EXPERTS=0 MOE_DSV41_MOE_SP=0
export NANOVLLM_TP_SIZE="${NANOVLLM_TP_SIZE:-4}"
export NANOVLLM_TP_THREADS_PER_NODE="${NANOVLLM_TP_THREADS_PER_NODE:-20}"
export NANOVLLM_LIBRARY_DIR="${NANOVLLM_LIBRARY_DIR:-${DSV41_REPO_ROOT}/Int8-gemm/build/lib}"
export PYTHONPATH="${NANOVLLM_LIBRARY_DIR}:${PYTHONPATH}"
# Optional diagnostics use the real host callbacks and upstream DSpark events,
# including Graph replay. Keep the extra logging/synchronization opt-in.
if [[ -n "${DSV41_PROFILE_DIR:-}" ]]; then
    mkdir -p -- "${DSV41_PROFILE_DIR}"
    DSV41_PROFILE_DIR=$(cd -- "${DSV41_PROFILE_DIR}" && pwd)
    export NANOVLLM_MXFP4_PROFILE="${NANOVLLM_MXFP4_PROFILE:-${DSV41_PROFILE_DIR}/cpu_moe}"
    if [[ "${DSV41_ENABLE_DSPARK}" == 1 ]]; then
        export SGLANG_DSPARK_DEBUG_DUMP="${SGLANG_DSPARK_DEBUG_DUMP:-all}"
    fi
fi
export DSV41_DRAFT_WINDOW_CAPACITY="${DSV41_DRAFT_WINDOW_CAPACITY:-256}"
export MOE_DSV41_NPU_PREFILL="${MOE_DSV41_NPU_PREFILL:-1}"
export DSV41_NPU_PREFILL_MIN_TOKENS="${DSV41_NPU_PREFILL_MIN_TOKENS:-8192}"
export DSV41_NPU_PREFILL_TILE_ROWS="${DSV41_NPU_PREFILL_TILE_ROWS:-1024}"
export DSV41_NPU_PREFILL_TRANSFER_SLOTS="${DSV41_NPU_PREFILL_TRANSFER_SLOTS:-8}"
export DSV41_NPU_PREFILL_NUMA_NODE="${DSV41_NPU_PREFILL_NUMA_NODE:-auto}"
DSV41_ENABLE_CED="${DSV41_ENABLE_CED:-1}"
DSV41_ENABLE_ENCODER_REPLAY="${DSV41_ENABLE_ENCODER_REPLAY:-1}"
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
DSV41_REQUESTS=$(dsv41_option --max-running-requests "${DSV41_MAX_RUNNING_REQUESTS:-8}")
dsv41_positive_integer max-running-requests "${DSV41_REQUESTS}"
DSV41_GRAPH_BATCHES=()
for ((batch=1; batch<=DSV41_REQUESTS; batch++)); do
    DSV41_GRAPH_BATCHES+=("${batch}")
done
if [[ "$(dsv41_option --tp-size 1)" != 1 || "$(dsv41_option --ep-size 1)" != 1 || "$(dsv41_option --attn-dp-size 1)" != 1 ]]; then
    echo "CPU offload requires model TP/EP/attention DP=1; NANOVLLM_TP_SIZE controls CPU NUMA TP" >&2
    exit 2
fi
"${DSV41_PYTHON}" scripts/check_dsv41.py --mode cpu-offload
if [[ "${DSV41_CHECK_ONLY}" == 1 ]]; then exit 0; fi
exec "${DSV41_PYTHON}" -m sglang.launch_server \
    "${DSV41_MODEL_ARGS[@]}" \
    --tp-size 1 --enable-moe-offload --moe-offload-quant-type mxfp4 \
    "${DSV41_SPECULATIVE_ARGS[@]}" "${DSV41_PREFILL_FEATURE_ARGS[@]}" \
    --cuda-graph-bs-decode "${DSV41_GRAPH_BATCHES[@]}" \
    --max-running-requests "${DSV41_REQUESTS}" \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE:-32768}" \
    --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC:-0.75}" \
    --host 127.0.0.1 --port "${DSV41_PORT:-31086}" "${DSV41_ARGS[@]}"
