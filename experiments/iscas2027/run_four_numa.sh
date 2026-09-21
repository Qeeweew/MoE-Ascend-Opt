#!/usr/bin/env bash
# Fixed four-NUMA publication protocol. Stages never run concurrently.
set -u
cd /home/xwj/workspace/MoE-Ascend-Opt || exit 1
result_dir=experiments/iscas2027/results
export ASCEND_RT_VISIBLE_DEVICES=0 NANOVLLM_TP_SIZE=4
export NANOVLLM_TP_THREADS_PER_NODE=20 OMP_NUM_THREADS=1
export PYTHONPATH="/home/xwj/workspace/MoE-Ascend-Opt/experiments/iscas2027/integration_overlay:${PYTHONPATH:-}"
run_stage() {
    local stage_name="$1"
    shift
    if [ -f "$result_dir/$stage_name.exit" ] && [ "$(cat "$result_dir/$stage_name.exit")" = 0 ]; then
        printf 'Completed stage retained: %s\n' "$stage_name"
        return
    fi
    printf 'START %s %s\n' "$stage_name" "$(date -Iseconds)"
    "$@" > "$result_dir/$stage_name.log" 2>&1
    local stage_status=$?
    printf '%s\n' "$stage_status" > "$result_dir/$stage_name.exit"
    printf '%s exit=%s %s\n' "$stage_name" "$stage_status" "$(date -Iseconds)"
    if [ "$stage_status" -ne 0 ]; then exit "$stage_status"; fi
}
run_stage correctness_initial bash moe_ascend_npu/tests/run_all.sh
run_stage ablation_minimax_v3 python experiments/iscas2027/benchmark_ablation.py --model minimax --out "$result_dir/ablation_minimax_v3.json"
run_stage ablation_qwen3_v3 python experiments/iscas2027/benchmark_ablation.py --model qwen3 --out "$result_dir/ablation_qwen3_v3.json"
run_stage official_minimax python experiments/iscas2027/benchmark_ablation.py --model minimax --kernel-only --official --out "$result_dir/official_minimax.json"
run_stage official_qwen3 python experiments/iscas2027/benchmark_ablation.py --model qwen3 --kernel-only --official --out "$result_dir/official_qwen3.json"
run_stage correctness_phase python moe_ascend_npu/tests/test_cache_policy.py
run_stage quality python experiments/iscas2027/run_quality.py --modes cache full
run_stage quality_validation python experiments/iscas2027/validate_quality.py
run_stage serving python experiments/iscas2027/run_serving.py
run_stage resident_serving python experiments/iscas2027/run_resident_serving.py
run_stage provenance python experiments/iscas2027/collect_provenance.py
printf 'COMPLETE %s\n' "$(date -Iseconds)"
