#!/usr/bin/env bash
# Correctness-only diagnostic on NPU 1 during an untimed model-loading window.
set -u
cd /home/xwj/workspace/MoE-Ascend-Opt || exit 1
result_dir=experiments/iscas2027/results
while ! rg -q '^START 1 cpu ' "$result_dir/serving_orchestrator.log"; do sleep 5; done
if rg -q '^READY 1 cpu ' "$result_dir/serving_orchestrator.log"; then
    echo 'Missed untimed loading window; skipped.'
    exit 2
fi
python - <<'PY'
import re,subprocess
inventory=subprocess.check_output(['npu-smi','info'],text=True)
active={int(m.group(1)) for m in re.finditer(r'^\|\s+([0-7])\s+0\s+\|\s+\d+\s+\|',inventory,re.M)}
assert 1 not in active, 'NPU 1 is already in use'
PY
if [ "$?" -ne 0 ]; then exit 3; fi
timeout --signal=TERM --kill-after=10s 150s env ASCEND_RT_VISIBLE_DEVICES=1 NANOVLLM_TP_SIZE=4 NANOVLLM_TP_THREADS_PER_NODE=20 OMP_NUM_THREADS=1 python experiments/iscas2027/benchmark_ablation.py --model qwen3 --batches 1 --hits 0 4 8 --iterations 2 --repeats 1 --variants 2 --out "$result_dir/replay_smoke_v3.json" > "$result_dir/replay_smoke_v3.log" 2>&1
printf '%s\n' "$?" > "$result_dir/replay_smoke_v3.exit"
