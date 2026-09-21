#!/usr/bin/env bash
set -u
cd /home/xwj/workspace/MoE-Ascend-Opt || exit 1
result_dir=experiments/iscas2027/results
while [ ! -f "$result_dir/provenance.exit" ]; do
    for stage in ablation_qwen3_v3 ablation_minimax_v3 quality official_qwen3 official_minimax; do
        if [ -f "$result_dir/$stage.exit" ] && [ "$(cat "$result_dir/$stage.exit")" != 0 ]; then
            echo "Prerequisite stage failed: $stage"
            exit 1
        fi
    done
    sleep 10
done
if [ "$(cat "$result_dir/provenance.exit")" != 0 ]; then exit 1; fi
python experiments/iscas2027/run_resident_serving.py > "$result_dir/resident_serving.log" 2>&1
printf '%s\n' "$?" > "$result_dir/resident_serving.exit"
