"""Summarize DSpark event records and Ascend kernel_details.csv by graph.

Native ACL launches have Model ID=UINT32_MAX even inside a captured graph.
Assign them by device time between the first and last static graph tasks;
validate the routed-GEMM coverage instead of silently dropping native tasks.
Task sums are resource occupancy, not an additive latency decomposition.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scripts.benchmarks.benchmark_dsv41_decode import distribution


def family(kind):
    if "quant_grouped_gemm" in kind:
        return "routed_mxfp4_gemm"
    if kind.startswith("hcom_"):
        return "communication"
    if kind.startswith("quantize_bf16") or "w8a8_quantize" in kind:
        return "w8a8_activation_quantization"
    # DeepJIT exports C++-mangled device names (blocked/rolling/macro).
    # Check quantization first: it shares the w8a8 prefix with GEMM.
    if "w8a8" in kind:
        return "dense_shared_w8a8_gemm"
    if "w8a16" in kind:
        return "dense_shared_w8a16_gemm"
    if "draft_page_metadata" in kind:
        return "page_metadata"
    if any(k in kind for k in ("route_", "router_kernel", "swiglu", "Swiglu")):
        return "moe_routing_activation"
    if any(k in kind for k in ("sparse_mla", "swa_mla", "draft_swa", "qli_kernel", "qli_score", "qli_rank_merge", "attention_kernel")):
        return "attention_indexer"
    if "engram" in kind:
        return "engram"
    if "mhc_" in kind:
        return "mhc"
    if kind in ("MatMulV2", "dense_projection") or "projection_kernel" in kind:
        return "other_dense_matmul"
    if any(k in kind for k in ("ArgMax", "_fused_correct_drafts", "_finalize_accept_lens")):
        return "sampling_acceptance"
    if any(k in kind for k in ("ced_", "compressor_", "rope_", "position_quant", "scatter_kernel", "cache_loc", "swa_locations")):
        return "kv_rope_compressor"
    return "other_torch_and_sampling"


def union_us(rows):
    intervals = sorted((r["start"], r["end"]) for r in rows)
    total, end = 0.0, float("-inf")
    for start, stop in intervals:
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize_tasks(rows, steps):
    kinds, families = defaultdict(list), defaultdict(list)
    total_us = sum(r["duration"] for r in rows)
    for row in rows:
        kinds[row["Type"]].append(row)
        families[family(row["Type"])].append(row)

    def group(values):
        return dict(
            calls=len(values), calls_per_step=len(values) / steps,
            sum_ms_per_step=sum(v["duration"] for v in values) / steps / 1000,
            task_time_share_pct=100 * sum(v["duration"] for v in values) / total_us if total_us else 0,
            mean_us=statistics.fmean(v["duration"] for v in values),
            duration_us=distribution(v["duration"] for v in values),
        )

    top = []
    for kind, values in sorted(kinds.items(), key=lambda kv: sum(r["duration"] for r in kv[1]), reverse=True):
        metrics = {}
        for name in ("aic_mac_ratio", "aic_scalar_ratio", "aic_mte1_ratio", "aic_mte2_ratio", "aic_fixpipe_ratio", "aiv_vec_ratio", "aiv_scalar_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio", "cube_utilization(%)"):
            pairs = [(float(r[name]), r["duration"]) for r in values if r.get(name) not in (None, "", "N/A")]
            if pairs:
                metrics[name] = sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
        top.append(dict(type=kind, family=family(kind), **group(values), metrics_duration_weighted=metrics))
    return dict(families={k: group(v) for k, v in families.items()}, kernels=top)


def summarize_trace(path, *, skip_steps=0):
    with path.open() as source:
        rows = list(csv.DictReader(source))
    for r in rows:
        r["start"] = float(r["Start Time(us)"])
        r["duration"] = float(r["Duration(us)"])
        r["end"] = r["start"] + r["duration"]
    rows.sort(key=lambda r: r["start"])
    runs = []
    for r in rows:
        if r["Model ID"] in ("4294967295", "N/A", ""):
            continue
        if not runs or runs[-1]["model_id"] != r["Model ID"]:
            runs.append(dict(model_id=r["Model ID"], static=[]))
        runs[-1]["static"].append(r)
    if not runs:
        raise ValueError(f"no captured graph tasks in {path}")
    for run in runs:
        run["start"] = min(r["start"] for r in run["static"])
        run["end"] = max(r["end"] for r in run["static"])
        run["tasks"] = [r for r in rows if run["start"] <= r["start"] < run["end"]]
        run["routed_gemms"] = sum("quant_grouped_gemm" in r["Type"] for r in run["tasks"])
    by_id = defaultdict(list)
    for run in runs:
        by_id[run["model_id"]].append(run)
    models = sorted(by_id, key=lambda k: statistics.median(r["routed_gemms"] for r in by_id[k]), reverse=True)
    assert len(models) >= 2, (path, models)
    assert statistics.median(r["routed_gemms"] for r in by_id[models[0]]) > statistics.median(r["routed_gemms"] for r in by_id[models[1]]) > 0
    roles = {model: ("target_verify" if i == 0 else "draft" if i == 1 else "commit") for i, model in enumerate(models)}
    # The fused draft metadata is the first captured operation, before any
    # Torch task with a static Model ID. Its native ACL launch has no Model ID;
    # anchor this known prefix to the following draft, preserving earlier
    # uncaptured preparation tasks outside the graph.
    for i, run in enumerate(runs):
        if roles[run["model_id"]] != "draft":
            continue
        previous_end = runs[i - 1]["end"] if i else float("-inf")
        prefix = [r for r in rows
                  if previous_end <= r["start"] < run["start"]
                  and "draft_page_metadata" in r["Type"]]
        if prefix:
            assert len(prefix) == 1, ("ambiguous native draft prefix", path, len(prefix))
            run["start"] = prefix[0]["start"]
            run["tasks"] = [r for r in rows if run["start"] <= r["start"] < run["end"]]
    raw_routed = sum("quant_grouped_gemm" in r["Type"] for r in rows)
    discarded_prefix = []
    first_draft = by_id[models[1]][0]["start"]
    if any(run["start"] < first_draft for run in runs):
        # Collection can begin while the preceding target/commit is in flight.
        # Keep complete draft->target pairs and explicitly account for that tail.
        discarded_prefix = [r for r in rows if r["start"] < first_draft]
        rows = [r for r in rows if r["start"] >= first_draft]
        runs = [run for run in runs if run["start"] >= first_draft]
        by_id = defaultdict(list)
        for run in runs:
            by_id[run["model_id"]].append(run)
    # Validate the complete capture before trimming profiler startup steps.
    total_routed = sum("quant_grouped_gemm" in r["Type"] for r in rows)
    assigned_routed = sum(r["routed_gemms"] for r in runs)
    assert assigned_routed == total_routed, ("native GEMM graph coverage", path, assigned_routed, total_routed)
    prefix_routed = sum("quant_grouped_gemm" in r["Type"] for r in discarded_prefix)
    assert assigned_routed + prefix_routed == raw_routed
    metadata_total = sum("draft_page_metadata" in r["Type"] for r in rows)
    metadata_assigned = sum("draft_page_metadata" in r["Type"] for run in runs for r in run["tasks"])
    assert metadata_assigned == metadata_total, ("native metadata graph coverage", path, metadata_assigned, metadata_total)
    captured_steps = len(by_id[models[1]])
    assert 0 <= skip_steps < captured_steps, (skip_steps, captured_steps)
    if skip_steps:
        begin = by_id[models[1]][skip_steps]["start"]
        rows = [r for r in rows if r["start"] >= begin]
        runs = [r for r in runs if r["start"] >= begin]
        by_id = defaultdict(list)
        for run in runs:
            by_id[run["model_id"]].append(run)
    graphs = {}
    for model, values in by_id.items():
        tasks = [r for run in values for r in run["tasks"]]
        graphs[roles[model]] = dict(
            model_id=model, steps=len(values),
            device_span_samples_ms=[(r["end"] - r["start"]) / 1000 for r in values],
            device_span_ms=distribution((r["end"] - r["start"]) / 1000 for r in values),
            occupied_union_ms=distribution(union_us(r["tasks"]) / 1000 for r in values),
            routed_gemms_per_run=[r["routed_gemms"] for r in values],
            **summarize_tasks(tasks, len(values)),
        )
    draft_runs = by_id[models[1]]
    target_runs = by_id[models[0]]
    assert len(draft_runs) == len(target_runs), (path, len(draft_runs), len(target_runs))
    combined = [(d["end"] - d["start"] + t["end"] - t["start"]) / 1000 for d, t in zip(draft_runs, target_runs)]
    assert all(d["start"] < t["start"] for d, t in zip(draft_runs, target_runs)), path
    assigned = {id(r) for run in runs for r in run["tasks"]}
    outside = [r for r in rows if id(r) not in assigned]
    host_path = path.parent / "operator_details.csv"
    host = []
    if host_path.exists():
        with host_path.open() as source:
            host_rows = list(csv.DictReader(source))
        host_groups = defaultdict(list)
        for r in host_rows:
            host_groups[r["Name"]].append(r)
        host = sorted([
            dict(name=name, calls=len(values),
                 self_ms_per_step=sum(float(r["Host Self Duration(us)"]) for r in values) / captured_steps / 1000,
                 total_ms_per_step=sum(float(r["Host Total Duration(us)"]) for r in values) / captured_steps / 1000)
            for name, values in host_groups.items()
        ], key=lambda r: r["self_ms_per_step"], reverse=True)[:25]
    stage_path = path.parent / "step_trace_time.csv"
    stage = []
    if stage_path.exists():
        with stage_path.open() as source:
            stage = [
                {k: float(v) / captured_steps / 1000 for k, v in r.items() if k not in ("Device_id", "Step")}
                for r in csv.DictReader(source)
            ]
    return dict(
        device_id=int(rows[0]["Device_id"]), source=str(path), steps=len(target_runs),
        captured_steps=captured_steps, skipped_profile_steps=skip_steps,
        graph_sum_ms=distribution(combined),
        graph_sum_samples_ms=combined,
        cycle_ms=distribution((b["start"] - a["start"]) / 1000 for a, b in zip(draft_runs, draft_runs[1:])),
        native_routed_coverage=dict(assigned=assigned_routed, total=total_routed, raw_total=raw_routed, discarded_prefix=prefix_routed),
        native_metadata_coverage=dict(assigned=metadata_assigned, total=metadata_total),
        discarded_prefix=dict(tasks=len(discarded_prefix), task_sum_ms=sum(r["duration"] for r in discarded_prefix) / 1000),
        outside_graphs=summarize_tasks(outside, len(target_runs)),
        host_top_operators=host, device_stage_ms_per_step=stage,
        host_and_stage_scope="whole capture, including skipped profiler steps",
        graphs=graphs, **summarize_tasks(rows, len(target_runs)),
    )


def summarize_events(info, concurrency, input_tokens, *, skip_tokens=16, max_context_growth=None, rid_to_rank=None):
    """Pair the same scheduler forward across all active DP ranks.

    Require the expected local batch and all per-request prefixes past startup;
    this excludes prefill interleaving and ragged tails. Preserve rank samples
    and take a max per step, never multiply latency by the number of ranks.
    """
    dp = info["attn_dp_size"]
    expected = Counter(i % dp for i in range(concurrency))
    states = info["internal_states"]
    rank_states = {}
    for state in states:
        rank = state.get("attn_dp_rank", state.get("dp_rank"))
        if rid_to_rank is not None:
            ranks = {rid_to_rank[q["rid"]]
                     for r in state.get("dspark_info_record", {}).get("records", [])
                     for q in r.get("reqs", []) if q.get("rid") in rid_to_rank}
            assert len(ranks) <= 1, ("one scheduler returned multiple DP ranks", ranks)
            if ranks:
                rank = ranks.pop()
        if rank is not None:
            assert rank not in rank_states
            rank_states[rank] = state
    rank_rows, result = {}, {}
    for rank, count in expected.items():
        # Internal states arrive in response order, not TP/DP rank order.
        # Join request IDs to the completed HTTP responses to identify ranks.
        assert rank in rank_states, ("missing DP mapping: supply request-ID to rank map", rank)
        state = rank_states[rank]
        rows = state["dspark_info_record"]["records"]
        kept = [r for r in rows if r["bs"] == count and len(r.get("reqs", [])) == count
                and all(q["prefix_len"] >= input_tokens + skip_tokens for q in r["reqs"])
                and (max_context_growth is None or all(q["prefix_len"] <= input_tokens + max_context_growth for q in r["reqs"]))
                and all(r.get(k) is not None for k in ("draft_gpu_ms", "target_verify_gpu_ms", "step_gpu_ms"))]
        rank_rows[rank] = {r["forward_ct"]: r for r in kept}
    common = sorted(set.intersection(*(set(v) for v in rank_rows.values())))
    assert common, ("no common full-batch event steps", {k: len(v) for k, v in rank_rows.items()})
    for rank, rows in rank_rows.items():
        selected = [rows[k] for k in common]
        reqs = [q for r in selected for q in r["reqs"]]
        result[str(rank)] = dict(
            steps=len(selected), local_batch=expected[rank],
            **{k: distribution(r[k] for r in selected if r.get(k) is not None) for k in ("draft_gpu_ms", "target_verify_gpu_ms", "step_gpu_ms", "step_cpu_ms")},
            forward_sum_ms=distribution(r["draft_gpu_ms"] + r["target_verify_gpu_ms"] for r in selected),
            prefix_tokens=distribution(q["prefix_len"] for q in reqs),
            accepted_tokens=distribution(q["acc_len"] for q in reqs),
            verify_graph_key_histogram=dict(Counter(r["verify_tokens_graph_key"] for r in selected)),
        )
    maxima = {}
    for field in ("draft_gpu_ms", "target_verify_gpu_ms", "step_gpu_ms", "forward_sum_ms"):
        maxima[field] = distribution(max(
            rows[k]["draft_gpu_ms"] + rows[k]["target_verify_gpu_ms"] if field == "forward_sum_ms" else rows[k][field]
            for rows in rank_rows.values()) for k in common)
    return dict(steps=len(common), forward_ct=common, expected_local_batches=dict(expected), per_rank=result, per_step_rank_max=maxima)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--concurrency", type=int, nargs="+", help="Analyze only these completed batch sizes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-tokens", type=int, default=16)
    parser.add_argument("--max-context-growth", type=int)
    parser.add_argument("--skip-profile-steps", type=int, default=0)
    args = parser.parse_args()
    report = {}
    for case in sorted(args.root.glob("c*.r*")):
        if args.concurrency and int(case.name.split(".")[0][1:]) not in args.concurrency:
            continue
        workload = json.loads((case / "workload.json").read_text())
        ranks = [summarize_trace(p, skip_steps=args.skip_profile_steps) for p in sorted(case.rglob("kernel_details.csv"))]
        events_only = workload.get("events_only", False)
        assert len(ranks) == (0 if events_only else 8), (case, len(ranks))
        if not events_only:
            assert all(r["captured_steps"] == workload["requested_profile"]["num_steps"] for r in ranks), (case, [r["captured_steps"] for r in ranks])
            assert all(r["graphs"]["target_verify"]["routed_gemms_per_run"] == [80] * r["steps"]
                       and r["graphs"]["draft"]["routed_gemms_per_run"] == [6] * r["steps"] for r in ranks), (case, "incomplete model graphs")
        item = dict(concurrency=workload["concurrency"], ranks=sorted(ranks, key=lambda r: r["device_id"]))
        if ranks:
            item["graph_sum_per_step_rank_max_ms"] = distribution(
                max(r["graph_sum_samples_ms"][i] for r in ranks) for i in range(ranks[0]["steps"])
            )
        event_path = case / "unprofiled-events.json"
        assert event_path.exists() or not events_only, "events-only capture requires device event records"
        if event_path.exists():
            rid_to_rank = {r["response"]["meta_info"]["id"]: r["response"]["meta_info"]["dp_rank"] for r in workload["requests"]}
            item["unprofiled_events"] = summarize_events(json.loads(event_path.read_text()), workload["concurrency"], workload["input_tokens"], rid_to_rank=rid_to_rank, skip_tokens=args.skip_tokens, max_context_growth=args.max_context_growth)
        report[case.name] = item
        print(case.name, "trace graph sum mean ms", [round(r["graph_sum_ms"]["mean"], 3) for r in item["ranks"]], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
