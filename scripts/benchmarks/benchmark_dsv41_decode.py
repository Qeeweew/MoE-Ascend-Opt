"""Measure streaming decode and optionally summarize native CPU MoE CSVs.

Run the server with NANOVLLM_MXFP4_PROFILE=/absolute/path/prefix, then pass
--profile-prefix with that prefix. Client and server must share CLOCK_MONOTONIC.
The steady interval starts after every request has received its first token
and ends when the first request finishes, excluding prefill and the ragged tail.
Full per-request TPOT also records pauses while other requests are prefilling.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.benchmarks.dsv41_benchmark_utils import fixed_length_prompts, flush_cache, prime_cache

PROMPTS = [
    "The capital of France is",
    "Explain how a CPU cache affects memory bandwidth, with a concrete example.",
    "Write a Python function that merges two sorted lists. Explain its complexity.",
    "Describe the difference between prefill and decode in language model inference.",
    "What causes seasons on Earth? Give a clear explanation.",
    "Explain why database indexes speed up lookups and slow down writes.",
    "Give a step-by-step method for debugging a slow web service.",
    "Explain matrix multiplication using a small numerical example.",
]


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "p90": values[int(0.9 * (len(values) - 1))],
        "p99": values[int(0.99 * (len(values) - 1))],
        "min": values[0],
        "max": values[-1],
    }


def summarize_dspark(info):
    """Upstream event intervals include CPU callbacks on the NPU stream.

    target_verify includes the folded accept/commit epilogue when enabled;
    adding a separate acceptance interval would count that work twice.
    """
    records = [
        row
        for state in info.get("internal_states", [])
        for row in state.get("dspark_info_record", {}).get("records", [])
    ]
    result = {"steps": len(records)}
    for field in ("step_cpu_ms", "step_gpu_ms", "draft_gpu_ms", "target_verify_gpu_ms"):
        result[field] = distribution(
            row[field] for row in records if row.get(field) is not None
        )
    accepted = [req["acc_len"] for row in records for req in row.get("reqs", [])]
    result["accepted_tokens_histogram"] = dict(Counter(accepted))
    result["mean_accepted_tokens"] = statistics.fmean(accepted) if accepted else None
    result["batch_histogram"] = dict(Counter(row["bs"] for row in records))
    return result


def request(url, path, body=None):
    req = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        raw = response.read().decode()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw


def generate(url, text, tokens, barrier=None, dp_rank=None, *, on_event=None):
    body = {
        "input_ids" if isinstance(text, list) else "text": text,
        "stream": True,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": tokens,
            "ignore_eos": True,
        },
    }
    if dp_rank is not None:
        body["routed_dp_rank"] = dp_rank
    req = urllib.request.Request(
        url + "/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    if barrier is not None:
        barrier.wait()
    start = time.monotonic_ns()
    events, final = [], None
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            final = json.loads(data)
            assert "error" not in final, final
            count = final.get("meta_info", {}).get("completion_tokens", 0)
            if count and (not events or count > events[-1][1]):
                events.append([time.monotonic_ns(), count])
                if on_event is not None:
                    on_event(events[-1], final)
    assert final is not None and events, final
    assert final["meta_info"]["completion_tokens"] == tokens, final
    if dp_rank is not None:
        assert final["meta_info"]["dp_rank"] in (None, dp_rank), final
    assert (final["meta_info"].get("finish_reason") or {}).get("type") != "abort", final
    elapsed = (events[-1][0] - events[0][0]) / 1e9
    return {
        "start_ns": start,
        "events": events,
        "ttft_ms": (events[0][0] - start) / 1e6,
        "decode_tokens_per_second": (tokens - events[0][1]) / elapsed,
        "tpot_ms": elapsed * 1000 / (tokens - events[0][1]),
        # SSE emits an accepted block, so pauses and tokens per event must be
        # considered together; dividing pauses by one token misstates DSpark TPOT.
        "stream_gap_ms": distribution((b[0] - a[0]) / 1e6 for a, b in zip(events, events[1:])),
        "stream_tokens_per_event": dict(Counter(b[1] - a[1] for a, b in zip(events, events[1:]))),
        "response": final,
    }


def summarize_profile(prefix, begin, end):
    groups = {}
    for path in prefix.parent.glob(prefix.name + ".*.csv"):
        with path.open() as source:
            for row in csv.DictReader(source):
                if not (begin <= int(row["start_ns"]) and int(row["end_ns"]) <= end):
                    continue
                key = "target" if int(row["topk"]) == 6 else "draft"
                groups.setdefault(key, []).append(row)
    result = {}
    for key, rows in groups.items():
        cpu_ms = sum(float(row["cpu_ms"]) for row in rows)
        weight_bytes = sum(int(row["weight_bytes"]) for row in rows)
        routes = sum(int(row["routes"]) for row in rows)
        unique = sum(int(row["active_experts"]) for row in rows)
        result[key] = {
            "calls": len(rows),
            "engines": len({row["engine"] for row in rows}),
            "rows_histogram": dict(Counter(int(row["rows"]) for row in rows)),
            "nodes": sorted({int(row["nodes"]) for row in rows}),
            "workers": sorted({int(row["workers"]) for row in rows}),
            "cpu_ms_sum": cpu_ms,
            "cpu_ms_per_call": cpu_ms / len(rows),
            "cpu_ms_median": statistics.median(float(row["cpu_ms"]) for row in rows),
            "cpu_ms_p90": sorted(float(row["cpu_ms"]) for row in rows)[
                int(0.9 * (len(rows) - 1))
            ],
            "active_experts_per_call": unique / len(rows),
            "routes_per_call": routes / len(rows),
            "routes_per_unique_expert": routes / unique if unique else None,
            "weight_bytes_sum": weight_bytes,
            "effective_weight_GBps": weight_bytes / cpu_ms / 1e6,
            "weight_GBps_over_wall": weight_bytes / (end - begin),
            "cpu_fraction_of_wall": cpu_ms * 1e6 / (end - begin),
            "active_experts_histogram": dict(Counter(int(row["active_experts"]) for row in rows)),
            "duplicate_route_fraction": 1 - unique / routes if routes else None,
            "by_engine": {},
        }
        if all("experts_m1" in row for row in rows):
            result[key]["expert_route_rows_histogram"] = {
                str(count): sum(int(row[f"experts_m{count}"]) for row in rows)
                for count in range(1, 9)
            } | {"9+": sum(int(row["experts_m9plus"]) for row in rows)}
        # Engine addresses identify layers only within one server process.
        # Preserve first execution order, without assuming a fixed layer count.
        for engine in dict.fromkeys(row["engine"] for row in rows):
            layer = [row for row in rows if row["engine"] == engine]
            ms = sum(float(row["cpu_ms"]) for row in layer)
            result[key]["by_engine"][engine] = {
                "calls": len(layer),
                "rows_histogram": dict(Counter(int(row["rows"]) for row in layer)),
                "active_experts": distribution(int(row["active_experts"]) for row in layer),
                "cpu_ms": distribution(float(row["cpu_ms"]) for row in layer),
                "effective_weight_GBps": sum(int(row["weight_bytes"]) for row in layer) / ms / 1e6,
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31086")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, choices=(0, 1), default=1)
    parser.add_argument("--prompt-offset", type=int, default=0)
    parser.add_argument("--input-tokens", type=int, help="Exact cold prompt length")
    parser.add_argument("--prompt-task", help="Final instruction for fixed-length prompts")
    parser.add_argument("--prime-cache", action="store_true", help="Prime each fixed-length prefix before decode; requires --input-tokens and --balance-dp")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument(
        "--prompt-file", type=Path,
        help="JSON list of text prompts; use --chat for official encoding",
    )
    parser.add_argument(
        "--balance-dp",
        action="store_true",
        help="Pin requests evenly to attention DP ranks",
    )
    parser.add_argument(
        "--chat", action="store_true", help="Use the official V4.1 chat encoder"
    )
    parser.add_argument(
        "--dp-rank",
        type=int,
        help="Pin requests to one attention DP rank for paired measurements",
    )
    parser.add_argument("--profile-prefix", type=Path)
    parser.add_argument(
        "--dspark-profile", action="store_true",
        help="Collect upstream DSpark event timing and acceptance records; launch with SGLANG_DSPARK_DEBUG_DUMP=all",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tokens < 2 or args.rounds < 1 or any(n < 1 for n in args.concurrency):
        parser.error("tokens >= 2, rounds >= 1 and positive concurrency are required")
    if args.dp_rank is not None and args.dp_rank < 0:
        parser.error("dp-rank must be nonnegative")
    if args.balance_dp and args.dp_rank is not None:
        parser.error("balance-dp and dp-rank are mutually exclusive")
    if args.input_tokens is not None and args.input_tokens < 128:
        parser.error("input-tokens must be at least 128")
    if args.prompt_file is not None and args.input_tokens is not None:
        parser.error("prompt-file and input-tokens are mutually exclusive")
    if args.prime_cache and not (args.input_tokens and args.balance_dp):
        parser.error("prime-cache requires input-tokens and balance-dp")
    report = {
        "server_info": request(args.url, "/server_info"),
        "prompt_offset": args.prompt_offset,
        "chat": args.chat,
        "dp_rank": args.dp_rank,
        "tokens": args.tokens,
        "warmup_rounds": args.warmup_rounds,
        "input_tokens": args.input_tokens,
        "balance_dp": args.balance_dp,
        "prompt_task": args.prompt_task,
        "prime_cache": args.prime_cache,
        "prompt_file": str(args.prompt_file) if args.prompt_file else None,
        "cases": [],
    }
    assert not report["server_info"].get("disable_cuda_graph", False)
    if args.dspark_profile and not any(
        state.get("dspark_info_record") is not None
        for state in report["server_info"].get("internal_states", [])
    ):
        parser.error("--dspark-profile requires DSpark with SGLANG_DSPARK_DEBUG_DUMP=all")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    save()
    prompts = json.loads(args.prompt_file.read_text()) if args.prompt_file else PROMPTS
    if not isinstance(prompts, list) or not prompts or not all(
        isinstance(p, str) and p for p in prompts
    ):
        parser.error("prompt-file must contain a nonempty JSON list of nonempty strings")
    report["prompt_texts"] = prompts
    if args.input_tokens:
        prompts = fixed_length_prompts(
            args.model_path, args.input_tokens, max(args.concurrency), task=args.prompt_task
        )
        report["input_ids"] = prompts
    elif args.chat:
        from scripts.benchmarks.dsv41_benchmark_utils import encode_chat

        prompts = [
            encode_chat(args.model_path, [{"role": "user", "content": text}])
            for text in prompts
        ]
    for concurrency in args.concurrency:
        # Warm the exact prompt mix and batch size before measured requests.
        for iteration in range(1 - args.warmup_rounds, args.rounds + 1):
            if args.dspark_profile:
                request(args.url, "/set_internal_state", {"server_args": {"dspark_clear_info_records": 1}})
            if args.input_tokens:
                flush_cache(args.url)
            case_prompts = [prompts[(i + args.prompt_offset) % len(prompts)] for i in range(concurrency)]
            priming = prime_cache(args.url, case_prompts, (report["server_info"].get("attn_dp_size") or 1)) if args.prime_cache else None
            barrier = threading.Barrier(concurrency)
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    pool.submit(
                        generate,
                        args.url,
                        case_prompts[i],
                        args.tokens,
                        barrier,
                        i % (report["server_info"].get("attn_dp_size") or 1)
                        if args.balance_dp
                        else args.dp_rank,
                    )
                    for i in range(concurrency)
                ]
                requests = [future.result() for future in futures]
            if args.input_tokens:
                assert all(
                    r["response"]["meta_info"]["prompt_tokens"] == args.input_tokens
                    for r in requests
                )
                assert all(
                    (r["response"]["meta_info"]["cached_tokens"] > 0 if args.prime_cache
                     else r["response"]["meta_info"]["cached_tokens"] == 0) for r in requests
                )
            begin = max(row["events"][0][0] for row in requests)
            end = min(row["events"][-1][0] for row in requests)
            if end <= begin:
                report["cases"].append({
                    "concurrency": concurrency,
                    "iteration": iteration,
                    "warmup": iteration == 0,
                    "status": "no_common_steady_decode_interval",
                    "requests": requests,
                })
                save()
            assert end > begin, "no common steady decode interval"
            steady_tokens = [
                max(count for timestamp, count in row["events"] if timestamp <= end)
                - max(count for timestamp, count in row["events"] if timestamp <= begin)
                for row in requests
            ]
            completed = sum(steady_tokens)
            aggregate = completed * 1e9 / (end - begin)
            case = {
                "concurrency": concurrency,
                "iteration": iteration,
                "warmup": iteration == 0,
                "priming": priming,
                "output_tokens": args.tokens,
                "steady_start_ns": begin,
                "steady_end_ns": end,
                "aggregate_decode_tokens_per_second": aggregate,
                "steady_tokens_per_request": steady_tokens,
                "steady_mean_per_request_tokens_per_second": aggregate / concurrency,
                "steady_mean_tpot_ms": 1000 * concurrency / aggregate,
                "steady_stream_gap_ms": distribution(
                    (b[0] - a[0]) / 1e6
                    for row in requests
                    for a, b in zip(row["events"], row["events"][1:])
                    if begin <= a[0] < b[0] <= end
                ),
                "per_request_decode_tokens_per_second": statistics.mean(
                    row["decode_tokens_per_second"] for row in requests
                ),
                "per_request_tpot_ms": statistics.mean(
                    row["tpot_ms"] for row in requests
                ),
                "cached_tokens_per_request": dict(Counter(
                    row["response"]["meta_info"]["cached_tokens"] for row in requests
                )),
                "dp_request_counts": dict(Counter(
                    row["response"]["meta_info"]["dp_rank"] for row in requests
                )),
                "requests": requests,
            }
            if args.profile_prefix:
                case["cpu_moe"] = summarize_profile(args.profile_prefix, begin, end)
                assert case["cpu_moe"].get("target", {}).get("calls", 0), (
                    "missing CPU profile"
                )
            if args.dspark_profile:
                state = request(args.url, "/server_info")
                case["dspark"] = summarize_dspark(state)
                assert case["dspark"]["steps"], "missing DSpark records: launch with SGLANG_DSPARK_DEBUG_DUMP=all"
                raw_path = args.output.with_name(
                    f"{args.output.stem}.c{concurrency}.r{iteration}.dspark.json"
                )
                raw_path.write_text(json.dumps(state["internal_states"], ensure_ascii=False) + "\n")
            report["cases"].append(case)
            save()
            print(
                json.dumps({k: v for k, v in case.items() if k not in ("requests", "cpu_moe", "priming")} | {
                    "priming_seconds": None if priming is None else priming["seconds"],
                    "cpu_moe": {k: {f: v for f, v in group.items() if f != "by_engine"}
                                for k, group in case.get("cpu_moe", {}).items()}
                }),
                flush=True,
            )
    report["status"] = "passed"
    save()


if __name__ == "__main__":
    main()
