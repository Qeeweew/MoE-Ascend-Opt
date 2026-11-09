"""Compare explicitly paired ordinary-msprof captures without pooling stages."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def compare_pairs(pairs, *, threshold_pct=1.0, different_implementations=False):
    contexts = []
    for baseline_path, candidate_path in pairs:
        baseline, candidate = (json.loads(Path(path).read_text())
                               for path in (baseline_path, candidate_path))
        for field in ("case", "physical", "method", "ledger", "host_cpu_affinity", "seed", "warmup", "harness"):
            if baseline.get(field) != candidate.get(field):
                raise ValueError(f"paired captures differ in {field}")
        if any(baseline.get(field) is None for field in ("seed", "warmup")):
            raise ValueError("paired captures require recorded seed and warmup")
        if baseline["method"] != "ordinary msprof Task Duration(us)":
            raise ValueError("ordinary msprof kernel durations required")
        old_variants, new_variants = baseline["stages"], candidate["stages"]
        if len(old_variants) != 1 or len(new_variants) != 1:
            raise ValueError("each external capture must contain one implementation")
        old_samples, new_samples = next(iter(old_variants.values())), next(iter(new_variants.values()))
        if len(old_samples) != len(new_samples) or not old_samples:
            raise ValueError("paired captures require the same positive sample count")
        changes = {}
        for old_stages, new_stages in zip(old_samples, new_samples):
            if [stage["name"] for stage in old_stages] != [stage["name"] for stage in new_stages]:
                raise ValueError("paired captures differ in stage order")
            for old, new in zip(old_stages, new_stages):
                if len(old["tasks"]) != len(new["tasks"]) and not different_implementations:
                    raise ValueError("paired captures differ in task count")
                old_kinds = [task["Task Type"] for task in old["tasks"]]
                new_kinds = [task["Task Type"] for task in new["tasks"]]
                if old_kinds != new_kinds and not different_implementations:
                    raise ValueError("paired captures differ in task type/order")
                entries = [(old["name"] + "/sum", old["device_task_sum_us"], new["device_task_sum_us"])]
                entries += [(old["name"] + f"/task{index}", a, b)
                            for index, (a, b) in enumerate(zip(old["kernel_us"], new["kernel_us"]))]
                if different_implementations and old_kinds != new_kinds:
                    # A split/merge implementation has no index-wise task equivalence.
                    # Both complete per-task sequences remain in the source summaries.
                    entries = entries[:1]
                for name, a, b in entries:
                    values = changes.setdefault(name, dict(baseline_us=[], candidate_us=[], delta_pct=[]))
                    values["baseline_us"].append(a)
                    values["candidate_us"].append(b)
                    values["delta_pct"].append(100 * (b - a) / a)
        for values in changes.values():
            values["baseline_median_us"] = statistics.median(values["baseline_us"])
            values["candidate_median_us"] = statistics.median(values["candidate_us"])
            values["paired_median_delta_pct"] = statistics.median(values["delta_pct"])
            values["needs_review"] = values["paired_median_delta_pct"] > threshold_pct
        contexts.append(dict(baseline=str(baseline_path), candidate=str(candidate_path),
            baseline_artifact=baseline["artifact"], candidate_artifact=candidate["artifact"],
            physical=baseline["physical"], case=baseline["case"], changes=changes))
    if not contexts:
        raise ValueError("at least one explicit capture pair required")
    return dict(method="ordinary msprof Task Duration(us)", threshold_pct=threshold_pct,
                scope="matched external captures; raw index pairs retained; each context/stage/task assessed",
                contexts=contexts, needs_review=any(values["needs_review"]
                    for context in contexts for values in context["changes"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("BASELINE_SUMMARY", "CANDIDATE_SUMMARY"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--different-implementations", action="store_true",
                        help="compare semantic stage sums; retain each implementation's own task sequence")
    args = parser.parse_args()
    result = compare_pairs(args.pair, different_implementations=args.different_implementations)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(needs_review=result["needs_review"], contexts=len(result["contexts"]))))


if __name__ == "__main__":
    main()
