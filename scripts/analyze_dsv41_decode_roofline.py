"""Offline roofline ledger from task-associated ordinary-msprof captures.

Report useful and issued Cube work separately. GM front traffic includes L2
hits; no kernel HBM traffic or Vector arithmetic ceiling is inferred.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def front_bytes(task):
    fields = [f"{actor}_{direction}_main_memory_datas(KB)"
              for actor in ("aic", "aiv") for direction in ("read", "write")]
    if any(task.get(k) in (None, "", "N/A") for k in fields):
        return None
    return sum(float(task[k]) for k in fields) * 1024


def analyze(path):
    summary = json.loads(path.read_text())
    assert summary["physical"] == 7
    result = {}
    for sample in summary["stages"]["native"]:
        for stage in sample:
            name = stage["name"].split("/")[0]
            assert len(stage["tasks"]) == 1, (name, "one kernel per ledger required")
            task = stage["tasks"][0]
            ledger = summary["ledger"][name]["ledger"]
            useful = ledger["useful_flops"]
            issued = ledger.get("w8a16_issued_flops", ledger.get("issued_cube_fp16_flops", useful))
            us = float(task["Task Duration(us)"])
            traffic = front_bytes(task)
            result.setdefault(name, dict(ledger=ledger, case=summary["ledger"][name]["case"], samples=[]))["samples"].append(
                dict(task=task, task_us=us, useful_tflops=useful / us / 1e6,
                     issued_tflops=issued / us / 1e6, front_l2_bytes=traffic,
                     useful_flops_per_front_l2_byte=useful / traffic if traffic else None,
                     front_l2_GBps=traffic / us / 1000 if traffic else None))
    for row in result.values():
        row["median"] = {key: statistics.median(s[key] for s in row["samples"])
                         for key in ("task_us", "useful_tflops", "issued_tflops", "front_l2_bytes", "useful_flops_per_front_l2_byte", "front_l2_GBps")
                         if all(s[key] is not None for s in row["samples"])}
    return result


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(9, 6))
    references = {k: v for k, v in rows.items() if k.startswith("reference_")}
    x = np.logspace(-1, 4, 200)
    if "reference_add" in references:
        bw = references["reference_add"]["median"]["front_l2_GBps"]
        ax.loglog(x, x * bw / 1000, "--", color="gray", label="Hot AIV Add GM-front reference (not a roof)")
    for kind, style in (("bf16", "-"), ("fp16", ":")):
        key = "reference_" + kind
        if key in references:
            ax.axhline(references[key]["median"]["useful_tflops"], linestyle=style, color="gray", label=f"4096^3 {kind.upper()} empirical compute")
    for name, row in rows.items():
        if name.startswith("reference_"):
            continue
        med = row["median"]
        if "useful_flops_per_front_l2_byte" not in med:
            continue
        ax.scatter(med["useful_flops_per_front_l2_byte"], med["useful_tflops"], marker="s" if name.startswith("gmm") else "o")
        ax.annotate(name, (med["useful_flops_per_front_l2_byte"], med["useful_tflops"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Useful FLOP / GM-front byte (includes L2 hits)", ylabel="Useful TFLOP/s", ylim=(.5, 500))
    ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(output.with_suffix("." + ext), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="Explicit completed ordinary-msprof capture directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = dict(operators=analyze(args.capture / "summary.json"), source=str(args.capture.resolve()),
                  limitations=["GM-front bytes include L2 hits; per-kernel HBM bytes unobserved",
                                "empirical references differ by actor/data path and are not strict ceilings",
                                "useful/issued dot work excludes decode, conversion, scalar scheduling and synchronization"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    plot(result["operators"], args.output)


if __name__ == "__main__":
    main()
