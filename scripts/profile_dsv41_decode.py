"""Profile fixed-length DSpark requests after all DP requests decode.

Run separately from benchmark_dsv41_decode.py: profiler startup/export pauses
make this workload unsuitable for throughput comparisons. Optional upstream
SGLANG_DSPARK_DEBUG_DUMP=all records are saved before starting the profiler,
so their event timing is not contaminated by profiler collection or export.
By default batch 64 primes exact Radix prefixes before the measured requests;
the full input context remains in KV. Use server admission headroom and enough
output tokens to keep all requests active through the capture.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmark_dsv41_decode import generate, request
from dsv41_benchmark_utils import fixed_length_prompts, flush_cache, prime_cache

TASK = (
    "Explain in detail how CPU caches, memory bandwidth, matrix multiplication, "
    "and NUMA placement interact during language model inference. Give concrete "
    "examples and calculations. Write at least 2000 words."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31088")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--input-tokens", type=int, default=16384)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--start-after-tokens", type=int, default=128)
    parser.add_argument("--num-profile-steps", type=int, default=8)
    parser.add_argument("--events-only", action="store_true",
                        help="Collect a complete unprofiled cohort for matched forward-latency A/B")
    parser.add_argument("--prime-cache-min-concurrency", type=int, default=64,
                        help="Prime Radix prefixes from this concurrency (default 64); 0 keeps cold inputs")
    parser.add_argument("--reuse-primed-cache", action="store_true",
                        help="Prime the largest cohort once, retaining its fixed prefixes between decode rounds")
    parser.add_argument("--system-memory-seconds", type=int, default=0,
                        help="Collect hardware HBM at 100 Hz separately from task profiling")
    parser.add_argument("--system-devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.concurrency) < 1 or args.rounds < 1 or args.num_profile_steps < 1:
        parser.error("concurrency, rounds and num-profile-steps must be positive")
    if not 1 <= args.start_after_tokens < args.tokens - 64:
        parser.error("leave at least 64 output tokens after profiler starts")
    if args.system_memory_seconds < 0 or (args.system_memory_seconds and not args.events_only):
        parser.error("hardware memory sampling requires --events-only and positive seconds")
    args.output.mkdir(parents=True, exist_ok=True)
    info = request(args.url, "/server_info")
    assert not info.get("disable_cuda_graph"), "keep NPU Graph enabled"
    assert info["speculative_algorithm"] == "DSPARK"
    (args.output / "server_info.json").write_text(json.dumps(info, indent=2) + "\n")
    prompts = fixed_length_prompts(
        args.model_path, args.input_tokens, max(args.concurrency), task=TASK
    )
    (args.output / "input_ids.json").write_text(json.dumps(prompts) + "\n")
    dp_size = info["attn_dp_size"]
    has_events = any(s.get("dspark_info_record") for s in info["internal_states"])
    if args.events_only and not has_events:
        parser.error("--events-only requires server SGLANG_DSPARK_DEBUG_DUMP=all")
    shared_priming = None
    if args.reuse_primed_cache:
        flush_cache(args.url)
        shared_priming = prime_cache(args.url, prompts, dp_size)
        (args.output / "priming.json").write_text(json.dumps(shared_priming, indent=2) + "\n")
    for concurrency in args.concurrency:
        for iteration in range(1, args.rounds + 1):
            dest = args.output / f"c{concurrency}.r{iteration}"
            dest.mkdir(exist_ok=False)
            if not args.reuse_primed_cache:
                flush_cache(args.url)
            priming = shared_priming
            if priming is None and (
                args.prime_cache_min_concurrency > 0 and concurrency >= args.prime_cache_min_concurrency
            ):
                priming = prime_cache(args.url, prompts[:concurrency], dp_size)
            if has_events:
                request(args.url, "/set_internal_state", {
                    "server_args": {"dspark_clear_info_records": 1}
                })
            counts = [0] * concurrency
            lock = threading.Lock()
            ready = threading.Event()
            barrier = threading.Barrier(concurrency)

            def event(index, item, response):
                with lock:
                    counts[index] = item[1]
                    if min(counts) >= args.start_after_tokens:
                        ready.set()

            with ThreadPoolExecutor(concurrency) as pool:
                futures = [pool.submit(
                    generate, args.url, prompts[i], args.tokens, barrier, i % dp_size,
                    on_event=lambda item, response, i=i: event(i, item, response),
                ) for i in range(concurrency)]
                deadline = time.monotonic() + 600
                while not ready.wait(1):
                    for f in futures:
                        if f.done():
                            f.result()
                            raise RuntimeError("request finished before full-batch profiling")
                    if time.monotonic() > deadline:
                        raise TimeoutError("no full-batch steady decode window")
                assert not any(f.done() for f in futures), "ragged profile start"
                if has_events and not args.events_only:
                    # This readback finishes BEFORE profiler initialization. It
                    # contains only unprofiled decode steps for event analysis.
                    state = request(args.url, "/server_info")
                    (dest / "unprofiled-events.json").write_text(json.dumps(state) + "\n")
                with lock:
                    before_counts = counts.copy()
                profile = None if args.events_only else dict(
                    output_dir=str((dest / "trace").resolve()), start_step=1,
                    num_steps=args.num_profile_steps, activities=["CPU", "GPU"],
                    with_stack=False, record_shapes=False,
                )
                started_ns = time.time_ns()
                clock_anchor = dict(unix_ns=started_ns, monotonic_ns=time.monotonic_ns())
                memory_command = None
                memory_process = None
                if args.system_memory_seconds:
                    memory_command = ["msprof", f"--sys-devices={args.system_devices}",
                                      f"--sys-period={args.system_memory_seconds}",
                                      "--sys-hardware-mem=on", "--sys-hardware-mem-freq=100",
                                      "--ai-core=off", "--task-time=off", "--ascendcl=off",
                                      "--export=off", f"--output={(dest / 'system-memory').resolve()}"]
                    with (dest / "system-memory.log").open("w") as log:
                        memory_process = subprocess.Popen(memory_command, stdout=log, stderr=subprocess.STDOUT)
                response = None if args.events_only else request(args.url, "/start_profile", profile)
                ended_ns = time.time_ns()
                assert response is None or not isinstance(response, dict) or response.get("success", True), response
                with lock:
                    after_counts = counts.copy()
                rows = [f.result() for f in futures]
            if memory_process is not None:
                if memory_process.wait(timeout=120):
                    raise RuntimeError(f"hardware memory collection failed: {dest}")
                # Parse only: avoid exporting a large system timeline. CANN's
                # decoded HBMbwData retains the hardware timestamps and units.
                with (dest / "system-memory-parse.log").open("w") as log:
                    subprocess.run(["msprof", "--parse=on", f"--output={(dest / 'system-memory').resolve()}"],
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
            assert all(r["response"]["meta_info"]["prompt_tokens"] == args.input_tokens for r in rows)
            assert all((r["response"]["meta_info"]["cached_tokens"] > 0 if priming
                        else r["response"]["meta_info"]["cached_tokens"] == 0) for r in rows)
            case = dict(
                concurrency=concurrency, iteration=iteration,
                input_tokens=args.input_tokens, output_tokens=args.tokens,
                priming=priming,
                events_only=args.events_only,
                reuse_primed_cache=args.reuse_primed_cache,
                requested_profile=profile, profile_response=response,
                profile_started_unix_ns=started_ns, profile_returned_unix_ns=ended_ns,
                clock_anchor=clock_anchor, system_memory_command=memory_command,
                completion_tokens_before_profile=before_counts,
                completion_tokens_after_profile=after_counts, requests=rows,
            )
            (dest / "workload.json").write_text(json.dumps(case, indent=2) + "\n")
            if has_events:
                final_state = request(args.url, "/server_info")
                (dest / "all-events.json").write_text(json.dumps(final_state) + "\n")
                if args.events_only:
                    # No profiler ran: all cohort steps remain valid event samples.
                    (dest / "unprofiled-events.json").write_text(json.dumps(final_state) + "\n")
            print(json.dumps({k: v for k, v in case.items() if k not in ("requests", "priming")} | {
                "priming_seconds": None if priming is None else priming["seconds"],
            }), flush=True)


if __name__ == "__main__":
    main()
