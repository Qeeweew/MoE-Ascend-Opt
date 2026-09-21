#!/usr/bin/env bash
# Continue only this experiment's pipeline, after its serving process exits.
set -u
cd /home/xwj/workspace/MoE-Ascend-Opt || exit 1
result_dir=experiments/iscas2027/results
while [ ! -f "$result_dir/serving.exit" ]; do sleep 10; done
if [ "$(cat "$result_dir/serving.exit")" != 0 ]; then
    echo 'Serving failed; dependent publication pipeline stopped.'
    exit 1
fi
export ASCEND_RT_VISIBLE_DEVICES=0 NANOVLLM_TP_SIZE=4
export NANOVLLM_TP_THREADS_PER_NODE=20 OMP_NUM_THREADS=1
run_stage() {
    local stage_name="$1"
    shift
    "$@" > "$result_dir/$stage_name.log" 2>&1
    local stage_status=$?
    printf '%s\n' "$stage_status" > "$result_dir/$stage_name.exit"
    printf '%s exit=%s\n' "$stage_name" "$stage_status"
    if [ "$stage_status" -ne 0 ]; then exit "$stage_status"; fi
}
run_stage ablation_qwen3_v3 python experiments/iscas2027/benchmark_ablation.py --model qwen3 --out "$result_dir/ablation_qwen3_v3.json"
run_stage ablation_minimax_v3 python experiments/iscas2027/benchmark_ablation.py --model minimax --out "$result_dir/ablation_minimax_v3.json"
run_stage quality python experiments/iscas2027/run_quality.py
run_stage official_qwen3 python experiments/iscas2027/benchmark_ablation.py --model qwen3 --kernel-only --official --out "$result_dir/official_qwen3.json"
run_stage official_minimax python experiments/iscas2027/benchmark_ablation.py --model minimax --kernel-only --official --out "$result_dir/official_minimax.json"
run_stage provenance python experiments/iscas2027/collect_provenance.py
