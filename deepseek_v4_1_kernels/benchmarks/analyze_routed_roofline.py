"""Combine a single-case routed GEMM workload ledger and msprof Roofline CSVs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


def analyze(profile, workload):
    def rows(name):
        return list(csv.DictReader((profile / (name + ".csv")).open()))

    def numbers(data, key):
        return [float(row[key]) for row in data if row.get(key) not in (None, "", "NA")]

    def mean(data, key):
        values = numbers(data, key)
        return statistics.mean(values) if values else None

    records = json.loads(workload.read_text())["records"]
    if len(records) != 1:
        raise ValueError("one workload case required for an unambiguous PMU mapping")
    basic = rows("OpBasicInfo")
    if len(basic) != 1:
        raise ValueError("one profiled device task required")
    ledger = records[0]
    duration = float(basic[0]["Task Duration(us)"])
    pipes, conflicts, memory, cache = (rows(name) for name in (
        "PipeUtilization", "ResourceConflictRatio", "Memory", "L2Cache"))
    result = dict(
        profile=str(profile.resolve()), workload=str(workload.resolve()),
        task=basic[0], ledger=ledger,
        effective_TFLOPS=ledger["effective_flops"] / duration / 1e6,
        padded_cube_TFLOPS=ledger["padded_cube_flops"] / duration / 1e6,
        cube_compute_roof_us=ledger["padded_cube_flops"] / (294.912 * 1e6),
        effective_to_padded_flops=ledger["effective_flops"] / ledger["padded_cube_flops"],
        aiv_vector_ratio_mean=mean(pipes, "aiv_vec_ratio"),
        aic_cube_ratio_mean=mean(pipes, "aic_cube_ratio"),
        aiv_vector_conflict_ratio_mean=mean(conflicts, "aiv_vec_total_cflt_ratio"),
        aiv_bank_conflict_ratio_mean=mean(conflicts, "aiv_vec_bank_cflt_ratio"),
        aiv_bankgroup_conflict_ratio_mean=mean(conflicts, "aiv_vec_bankgroup_cflt_ratio"),
        aic_l2_read_hit_pct_mean=mean(cache, "aic_read_hit_rate(%)"),
        aiv_l2_read_hit_pct_mean=mean(cache, "aiv_read_hit_rate(%)"),
        aiv_l2_write_hit_pct_mean=mean(cache, "aiv_write_hit_rate(%)"),
        measured_front_of_l2_read_bytes=sum(numbers(memory, "read_main_memory_datas(KB)")) * 1024,
        measured_front_of_l2_write_bytes=sum(numbers(memory, "write_main_memory_datas(KB)")) * 1024,
        measured_hbm_bytes=None,
        hbm_limitation="Memory main_mem counters include L2 hits. No direct HBM read/writeback bytes are available in this export; no HBM bandwidth roof is asserted.",
        arithmetic_limitation="ArithmeticUtilization aiv_vec_fops may equal UINT64_MAX on arch22; do not use it as a valid FLOP count.",
    )
    total = result["measured_front_of_l2_read_bytes"] + result["measured_front_of_l2_write_bytes"]
    result["front_of_l2_GB_per_s"] = total / duration / 1000
    result["ledger_relative_difference"] = total / ledger["issued_total_bytes"] - 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.profile, args.workload), indent=2) + "\n")


if __name__ == "__main__":
    main()
