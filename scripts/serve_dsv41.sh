#!/usr/bin/env bash
# Explicit single-card V4.1 startup. All arguments after this script override
# scalar defaults; supply --cuda-graph-bs-decode to replace the graph buckets.
# CED and 32K streamed NPU prefill are enabled by default; set DSV41_ENABLE_CED=0 for full-row prefill.
set -e

DSV41_REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "${DSV41_REPO_ROOT}"
source "${DSV41_CANN_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}"

export MOE_DSV41_910B=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export ASCEND_DEVICE_ID=0
export DSV41_ATTENTION_DIR="${DSV41_ATTENTION_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/sglang_dynamic_attention}"
export DSV41_DRAFT_DIR="${DSV41_DRAFT_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/sglang_draft}"
export DSV41_DRAFT_BATCH_CAPACITY="${DSV41_DRAFT_BATCH_CAPACITY:-8}"
export DSV41_DRAFT_WINDOW_CAPACITY="${DSV41_DRAFT_WINDOW_CAPACITY:-256}"
DSV41_PREFILL_CHUNK_SIZE="${DSV41_PREFILL_CHUNK_SIZE:-32768}"
# 32K eager attention retains full Q/output and einsum layout copies. Reserve
# ~21 GiB before Graph capture on 910B3; the 8K-era 0.8 setting OOMs at wo_a.
DSV41_MEM_FRACTION_STATIC="${DSV41_MEM_FRACTION_STATIC:-0.65}"
DSV41_ENABLE_CED="${DSV41_ENABLE_CED:-1}"
case "${DSV41_ENABLE_CED}" in
    0|1) ;;
    *) echo "DSV41_ENABLE_CED must be 0 or 1" >&2; exit 1 ;;
esac
# Check the effective scalar override before loading hundreds of GiB of weights.
DSV41_EXTRA_ARGS=("$@")
DSV41_FORWARD_ARGS=()
DSV41_PREFILL_FEATURE_ARGS=()
for ((DSV41_ARG_INDEX=0; DSV41_ARG_INDEX<${#DSV41_EXTRA_ARGS[@]}; DSV41_ARG_INDEX++)); do
    case "${DSV41_EXTRA_ARGS[DSV41_ARG_INDEX]}" in
        --chunked-prefill-size)
            DSV41_PREFILL_CHUNK_SIZE="${DSV41_EXTRA_ARGS[DSV41_ARG_INDEX+1]:-}"
            ;;
        --chunked-prefill-size=*)
            DSV41_PREFILL_CHUNK_SIZE="${DSV41_EXTRA_ARGS[DSV41_ARG_INDEX]#*=}"
            ;;
        --enable-decoder-swa-bounded-replay)
            DSV41_ENABLE_CED=1
            continue
            ;;
        --enable-encoder-swa-bounded-replay)
            DSV41_PREFILL_FEATURE_ARGS+=("${DSV41_EXTRA_ARGS[DSV41_ARG_INDEX]}")
            continue
            ;;
    esac
    DSV41_FORWARD_ARGS+=("${DSV41_EXTRA_ARGS[DSV41_ARG_INDEX]}")
done
if [[ "${DSV41_ENABLE_CED}" == 1 ]]; then
    DSV41_PREFILL_FEATURE_ARGS+=(--enable-decoder-swa-bounded-replay)
fi
export DSV41_COMPRESSOR_PROJECTION_DIR="${DSV41_COMPRESSOR_PROJECTION_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/af/compressor_projection}"
export NANOVLLM_TP_SIZE="${NANOVLLM_TP_SIZE:-4}"
export NANOVLLM_TP_THREADS_PER_NODE="${NANOVLLM_TP_THREADS_PER_NODE:-20}"
export MOE_DSV41_STREAM_EXPERTS="${MOE_DSV41_STREAM_EXPERTS:-1}"
export MOE_DSV41_NPU_PREFILL="${MOE_DSV41_NPU_PREFILL:-1}"
export DSV41_NPU_PREFILL_MIN_TOKENS="${DSV41_NPU_PREFILL_MIN_TOKENS:-8192}"
export DSV41_NPU_PREFILL_TILE_ROWS="${DSV41_NPU_PREFILL_TILE_ROWS:-1024}"
export DSV41_NPU_PREFILL_NUMA_NODE="${DSV41_NPU_PREFILL_NUMA_NODE:-auto}"
export DSV41_PREFILL_DIR="${DSV41_PREFILL_DIR:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/build/mxfp4-prefill-repack}"
# Reuse large eager attention buffers across stream/shape changes.
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-static}"
export SGLANG_DSPARK_USE_GREEDY_DRAFT="${SGLANG_DSPARK_USE_GREEDY_DRAFT:-1}"
export NANOVLLM_LIBRARY_DIR="${NANOVLLM_LIBRARY_DIR:-${DSV41_REPO_ROOT}/Int8-gemm/build/mxfp4_prefill_submit/lib}"
export PYTHONPATH="${NANOVLLM_LIBRARY_DIR}:${DSV41_REPO_ROOT}:${DSV41_REPO_ROOT}/moe_ascend_npu:${PYTHONPATH:-}"
DSV41_PYTHON="${DSV41_PYTHON:-${DSV41_REPO_ROOT}/deepseek_v4_1_kernels/.venv/bin/python}"

if [[ ! -x "${DSV41_PYTHON}" ]]; then
    echo "Missing Python environment: ${DSV41_PYTHON}" >&2
    exit 1
fi
if [[ ! -d "${DSV41_ATTENTION_DIR}" ]]; then
    echo "Missing prebuilt attention buckets: ${DSV41_ATTENTION_DIR}" >&2
    echo "See docs/deepseek_v41.md for offline build commands." >&2
    exit 1
fi
"${DSV41_PYTHON}" - <<'PY'
import importlib.util
import ctypes
import os
from pathlib import Path

spec = importlib.util.find_spec("nanovllm_ext")
expected = Path(os.environ["NANOVLLM_LIBRARY_DIR"]).resolve()
if spec is None or Path(spec.origin).absolute().parent.resolve() != expected:
    raise SystemExit(f"Build the CPU extension in {expected}; refusing a fallback nanovllm_ext")
print(f"CPU extension: {Path(spec.origin).resolve()}", flush=True)
import torch
import torch_npu
import nanovllm_ext

probe = torch.classes.nanovllm.MXFP4MoE(1, 5120, 2304, 1, [0], 1, 10., True)
try:
    layout = probe.packed_layout()
    probe.copy_expert_packed_npu  # Compact 8x1024 nibble and byte(E-1) export ABI.
    if probe.packed_npu_abi() != 3:
        raise SystemExit("CPU extension has incompatible NPU packed export ABI")
except (AttributeError, RuntimeError) as error:
    raise SystemExit(f"Rebuild the CPU extension in {expected}: missing MXFP4 packed export") from error
last = layout[-7:]
if last[3] + last[0]*last[1]//32 != 3*5120*2304*17//32:
    raise SystemExit("CPU extension has incompatible MXFP4 scale storage")
enabled = os.environ["MOE_DSV41_NPU_PREFILL"]
if enabled not in ("0", "1"):
    raise SystemExit("MOE_DSV41_NPU_PREFILL must be 0 or 1")
minimum = int(os.environ["DSV41_NPU_PREFILL_MIN_TOKENS"])
tile = int(os.environ["DSV41_NPU_PREFILL_TILE_ROWS"])
if minimum < 1 or tile < 1 or tile % 8:
    raise SystemExit("NPU prefill requires a positive threshold and tile rows aligned to 8")
if enabled == "1":
    try:
        torch.ops.nanovllm.mxfp4_prefill_expert
    except AttributeError as error:
        raise SystemExit("Rebuild the CPU extension: missing native prefill submit bridge") from error
    library = (Path(os.environ["DSV41_PREFILL_DIR"])/"libdsv41_mxfp4_prefill.so").resolve(strict=True)
    query = ctypes.CDLL(str(library)).dsv41_mxfp4_prefill_abi
    query.argtypes, query.restype = [], ctypes.c_uint64
    if query() != 0x0003000000080400:
        raise SystemExit("Rebuild the mxfp4_prefill component: incompatible library ABI")
    from deepseek_v4_1_kernels.runtime.numa_pinned import NumaPinnedBuffer, prefill_numa_node
    node = prefill_numa_node("npu:0")
    if node < 0 or not Path(f"/sys/devices/system/node/node{node}").is_dir():
        raise SystemExit(f"Invalid NPU prefill NUMA node: {node}")
    pinned_probe = NumaPinnedBuffer(65536, node)
    pinned_probe.close()
    print(f"NPU streamed prefill: >= {minimum} rows; tile={tile}; pinned NUMA={node}; {library}", flush=True)
PY
"${DSV41_PYTHON}" scripts/prepare_dsv41.py --check-only \
    --output "${DSV41_ATTENTION_DIR}" --draft-output "${DSV41_DRAFT_DIR}" \
    --projection-output "${DSV41_COMPRESSOR_PROJECTION_DIR}" \
    --batch "${DSV41_DRAFT_BATCH_CAPACITY}" \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE}" "${DSV41_PREFILL_FEATURE_ARGS[@]}"
DSV41_LAUNCH_ARGS=( \
    --model-path "${DSV41_MODEL_PATH:-/mnt/models/DeepSeek-V4.1-Flash-1017}" \
    --tp-size 1 --device npu --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --enable-moe-offload --moe-offload-quant-type mxfp4 \
    --disable-shared-experts-fusion \
    --mm-attention-backend ascend_attn --image-processor-backend pil \
    --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41 \
    --attention-backend dsv4 --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 \
    --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
    --max-running-requests 8 \
    --chunked-prefill-size "${DSV41_PREFILL_CHUNK_SIZE}" --mem-fraction-static "${DSV41_MEM_FRACTION_STATIC}" \
    "${DSV41_PREFILL_FEATURE_ARGS[@]}" \
    --host 127.0.0.1 --port 31086 "${DSV41_FORWARD_ARGS[@]}" )

exec "${DSV41_PYTHON}" -m sglang.launch_server "${DSV41_LAUNCH_ARGS[@]}"
