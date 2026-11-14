"""Combine matched decode event rounds, device task shares and hardware HBM.

This is an offline report: no NPU work is launched. Task sums include overlap
and collective waits; they are never substituted for unprofiled forward time.
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


def aggregate_tasks(ranks, roles):
    families, kernels = defaultdict(list), defaultdict(list)
    for rank in ranks:
        for role in roles:
            graph = rank["graphs"][role]
            for name, row in graph["families"].items():
                families[name].append(row)
            for row in graph["kernels"]:
                kernels[row["type"]].append(row)
    result = {}
    total = sum(r["sum_ms_per_step"] for values in families.values() for r in values) / len(ranks)
    for name, values in families.items():
        ms = sum(r["sum_ms_per_step"] for r in values) / len(ranks)
        result[name] = dict(ms_per_step_per_rank=ms,
                            calls_per_step_per_rank=sum(r["calls_per_step"] for r in values) / len(ranks),
                            task_time_share_pct=100 * ms / total)
    details = []
    for name, values in kernels.items():
        metrics = {}
        for field in {k for r in values for k in r["metrics_duration_weighted"]}:
            present = [r for r in values if field in r["metrics_duration_weighted"]]
            metrics[field] = sum(r["metrics_duration_weighted"][field] * r["sum_ms_per_step"] for r in present) / sum(r["sum_ms_per_step"] for r in present)
        calls = sum(r["calls_per_step"] for r in values) / len(ranks)
        ms = sum(r["sum_ms_per_step"] for r in values) / len(ranks)
        details.append(dict(type=name, family=values[0]["family"], ms_per_step_per_rank=ms,
                            calls_per_step_per_rank=calls, mean_us=ms * 1000 / calls,
                            metrics_duration_weighted=metrics))
    return dict(task_sum_ms_per_step_per_rank=total, families=result,
                kernels=sorted(details, key=lambda r: r["ms_per_step_per_rank"], reverse=True))


def hardware_memory(case):
    """Read CANN 9.1 HBMbwData, sum four channels, trim full-batch guards.

    CANN's bandwidth column uses MiB/s despite the exported MB/s label.
    Hardware timestamps are epoch ns. SSE uses this host's monotonic clock.
    """
    work = json.loads((case / "workload.json").read_text())
    anchor = work["clock_anchor"]
    offset = anchor["unix_ns"] - anchor["monotonic_ns"]
    begin = max(r["events"][0][0] for r in work["requests"]) + offset
    begin = max(begin, work["profile_started_unix_ns"])
    end = min(r["events"][-1][0] for r in work["requests"]) + offset
    databases = sorted(case.rglob("hbm.db"))
    assert len(databases) == 8, (case, len(databases))
    rows_by_device = {}
    for path in databases:
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
            rows = conn.execute("SELECT device_id,timestamp,bandwidth,hbmid,event_type FROM HBMbwData ORDER BY timestamp").fetchall()
        device = rows[0][0]
        assert device not in rows_by_device
        rows_by_device[device] = rows
        begin = max(begin, rows[0][1])
        end = min(end, rows[-1][1])
    begin += 200_000_000
    end -= 200_000_000
    assert end - begin > 1_000_000_000, (case, "short common HBM window", begin, end)
    per_device = {}
    for device, rows in rows_by_device.items():
        samples = defaultdict(dict)
        for _, timestamp, bandwidth, channel, event in rows:
            if begin <= timestamp <= end:
                key = (channel, event)
                assert key not in samples[timestamp]
                samples[timestamp][key] = bandwidth * 1024**2 / 1e9
        expected = {(channel, event) for channel in range(4) for event in ("read", "write")}
        assert len(samples) >= 100 and all(set(r) == expected for r in samples.values()), (case, device)
        per_device[str(device)] = dict(samples=len(samples), **{
            event + "_GBps": statistics.fmean(sum(v for (c, e), v in row.items() if e == event) for row in samples.values())
            for event in ("read", "write")})
    return dict(window_unix_ns=[begin, end], window_seconds=(end - begin) / 1e9,
                per_device=per_device,
                read_GBps_per_rank=statistics.fmean(r["read_GBps"] for r in per_device.values()),
                write_GBps_per_rank=statistics.fmean(r["write_GBps"] for r in per_device.values()))


def combine(events, profiles, *, warmup_rounds=1):
    result = {}
    for batch in sorted({r["concurrency"] for r in events.values()}):
        measured = [r["unprofiled_events"] for name, r in sorted(events.items())
                    if r["concurrency"] == batch and int(name.split(".r")[1]) > warmup_rounds]
        assert len(measured) == 3, (batch, "require three measured rounds", len(measured))
        latency = {}
        for field in ("draft_gpu_ms", "target_verify_gpu_ms", "forward_sum_ms", "step_gpu_ms"):
            means = [r["per_step_rank_max"][field]["mean"] for r in measured]
            latency[field] = dict(median_round_mean_ms=statistics.median(means), round_mean_ms=means,
                                  min_round_mean_ms=min(means), max_round_mean_ms=max(means))
        traces = [r for r in profiles.values() if r["concurrency"] == batch]
        assert len(traces) == 1 and len(traces[0]["ranks"]) == 8, (batch, "one eight-rank capture required")
        ranks = traces[0]["ranks"]
        prefixes = [s["prefix_tokens"] for r in measured for s in r["per_rank"].values()]
        result[str(batch)] = dict(batch=batch, latency=latency,
            steps_per_round=[r["steps"] for r in measured],
            context_min=min(r["min"] for r in prefixes), context_max=max(r["max"] for r in prefixes),
            tasks={name: aggregate_tasks(ranks, roles) for name, roles in
                   (("forward", ("draft", "target_verify")), ("draft", ("draft",)), ("target_verify", ("target_verify",)))})
    return result


def plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    batches = [r["batch"] for r in summary.values()]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for field, label in (("target_verify_gpu_ms", "Target"), ("draft_gpu_ms", "Draft"), ("forward_sum_ms", "Target + draft")):
        axes[0].plot(range(len(batches)), [r["latency"][field]["median_round_mean_ms"] for r in summary.values()], "o-", label=label)
    axes[0].set(ylabel="Unprofiled device latency (ms)", xlabel="Global batch")
    axes[0].set_xticks(range(len(batches)), batches)
    axes[0].legend(); axes[0].grid(alpha=.2)
    families = sorted({name for r in summary.values() for name in r["tasks"]["forward"]["families"]},
                      key=lambda name: sum(r["tasks"]["forward"]["families"].get(name, {}).get("ms_per_step_per_rank", 0) for r in summary.values()), reverse=True)
    bottom = [0.] * len(batches)
    for family in families:
        heights = [r["tasks"]["forward"]["families"].get(family, {}).get("task_time_share_pct", 0) for r in summary.values()]
        axes[1].bar(range(len(batches)), heights, bottom=bottom, label=family.replace("_", " "))
        bottom = [a+b for a,b in zip(bottom, heights)]
    axes[1].set(ylabel="Share of summed device task time (%)", xlabel="Global batch")
    axes[1].set_xticks(range(len(batches)), batches)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(output / f"latency-and-operators.{ext}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--system-memory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = combine(json.loads(args.events.read_text()), json.loads(args.profiles.read_text()))
    if args.system_memory:
        for batch, row in summary.items():
            row["hbm"] = hardware_memory(args.system_memory / f"c{batch}.r1")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "operators.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "family", "ms_per_step_per_rank", "share_pct", "calls_per_step_per_rank"])
        for batch, row in summary.items():
            for name, family in row["tasks"]["forward"]["families"].items():
                writer.writerow([batch, name, family["ms_per_step_per_rank"], family["task_time_share_pct"], family["calls_per_step_per_rank"]])
    plot(summary, args.output)
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
