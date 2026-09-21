#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${AKMOE_MODEL_PATH:?Set AKMOE_MODEL_PATH to the local MiniMax INT4 checkpoint}"
unset AKMOE_CONTROL_PATH AKMOE_START_FLAG AKMOE_FINISH_FLAG
unset AKMOE_REPLAY_DIAGNOSTICS AKMOE_CAPTURE_AUDIT_PATH AKMOE_MEMORY_CONTROL_PATH
export PYTHONPATH="$PWD/overlay:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0
export NANOVLLM_TP_SIZE=4 NANOVLLM_TP_THREADS_PER_NODE=20 OMP_NUM_THREADS=20
export AKMOE_POLICY=dynamic AKMOE_SEED_PROFILE="$PWD/calibrated_hot.json"
export AKMOE_UPDATE_INTERVAL=16 AKMOE_UPDATE_TOKENS=32 AKMOE_EMA_TOKENS=2048
export AKMOE_HOST_READY_EXPERTS=8192 AKMOE_METRICS_PATH="$PWD/production_cache.jsonl"
exec sglang serve --model-path "$AKMOE_MODEL_PATH" --host 127.0.0.1 --port 31137 \
  --trust-remote-code --tp-size 1 --attention-backend ascend --mem-fraction-static 0.9 \
  --max-total-tokens 16384 --context-length 4096 --cuda-graph-bs 1 2 4 8 \
  --disable-radix-cache --enable-moe-expert-cache --moe-expert-cache-size 4032 \
  --moe-expert-cache-swap-per-update 64 --moe-expert-cache-update-interval 16 \
  --moe-expert-cache-warmup-steps 16 --moe-expert-cache-decay 0.95
