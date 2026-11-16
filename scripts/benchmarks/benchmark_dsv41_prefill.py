"""Cold-cache fixed-prompt prefill: one output token, warmup then measured rounds."""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.benchmarks.dsv41_benchmark_utils import fixed_length_prompts, flush_cache


def request(url, path, body=None):
    req = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as response:
        raw = response.read().decode()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31086")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--input-tokens", type=int, nargs="+", default=[8192])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, choices=(0, 1), default=1)
    parser.add_argument("--max-total-input-tokens", type=int)
    parser.add_argument(
        "--batch-submit",
        action="store_true",
        help="Submit one batched HTTP request with round-robin DP routing",
    )
    parser.add_argument("--resume", action="store_true", help="Keep completed rounds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.input_tokens) < 128 or min(args.concurrency) < 1 or args.rounds < 1:
        parser.error("input-tokens >= 128, concurrency >= 1 and rounds >= 1 required")
    if args.max_total_input_tokens is not None and args.max_total_input_tokens < min(
        args.input_tokens
    ) * min(args.concurrency):
        parser.error("max-total-input-tokens must allow at least one case")
    server = request(args.url, "/server_info")
    assert not server.get("disable_cuda_graph", False), "keep NPU Graph enabled"
    ranks = (server.get("attn_dp_size") or 1)
    report = {"server_info": server, "output_tokens": 1, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.output.exists():
        report = json.loads(args.output.read_text())
        assert report.get("batch_submit", False) == args.batch_submit, (
            "cannot resume a different submission mode"
        )
        for key in (
            "tp_size",
            "ep_size",
            "attn_dp_size",
            "chunked_prefill_size",
            "context_length",
        ):
            assert report["server_info"][key] == server[key], (
                "cannot resume a different server configuration"
            )
    report.update(
        requested_input_tokens=args.input_tokens,
        requested_concurrency=args.concurrency,
        max_total_input_tokens=args.max_total_input_tokens,
        warmup_rounds=args.warmup_rounds,
        batch_submit=args.batch_submit,
    )
    report.pop("status", None)
    completed = {
        (c["input_tokens"], c["concurrency"], c["iteration"]) for c in report["cases"]
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    save()
    for length in args.input_tokens:
        prompts = fixed_length_prompts(args.model_path, length, max(args.concurrency))
        for concurrency in args.concurrency:
            if (
                args.max_total_input_tokens
                and length * concurrency > args.max_total_input_tokens
            ):
                continue
            for iteration in range(1 - args.warmup_rounds, args.rounds + 1):
                if (length, concurrency, iteration) in completed:
                    continue
                flush_cache(args.url)
                barrier = threading.Barrier(concurrency)

                def validate(response, expected_rank=None, length=length):
                    meta = response["meta_info"]
                    assert (
                        meta["prompt_tokens"] == length and meta["cached_tokens"] == 0
                    ), response
                    assert meta["completion_tokens"] == 1 and (
                        expected_rank is None or meta["dp_rank"] in (None, expected_rank)
                    ), response
                    assert response["text"].strip() == "42", response
                    return response

                def generate(index, barrier=barrier, prompts=prompts):
                    barrier.wait()
                    response = request(
                        args.url,
                        "/generate",
                        {
                            "input_ids": prompts[index],
                            "routed_dp_rank": index % ranks,
                            "sampling_params": {
                                "temperature": 0,
                                "max_new_tokens": 1,
                                "ignore_eos": True,
                            },
                        },
                    )
                    return validate(response, index % ranks)

                started_unix_ns = time.time_ns()
                start = time.monotonic()
                if args.batch_submit:
                    payload = {
                        "input_ids": prompts[:concurrency],
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": 1,
                            "ignore_eos": True,
                        },
                    }
                    if concurrency == 1:
                        payload["routed_dp_rank"] = 0
                    responses = request(args.url, "/generate", payload)
                    assert isinstance(responses, list) and len(responses) == concurrency
                else:
                    with ThreadPoolExecutor(concurrency) as pool:
                        responses = list(pool.map(generate, range(concurrency)))
                seconds = time.monotonic() - start
                finished_unix_ns = time.time_ns()
                for response in responses:
                    validate(response)
                counts = Counter(r["meta_info"]["dp_rank"] for r in responses)
                assert sorted(counts.values()) == sorted(
                    Counter(i % ranks for i in range(concurrency)).values()
                ), counts
                case = {
                    "input_tokens": length,
                    "concurrency": concurrency,
                    "iteration": iteration,
                    "warmup": iteration == 0,
                    "started_unix_ns": started_unix_ns,
                    "finished_unix_ns": finished_unix_ns,
                    "seconds": seconds,
                    "input_tokens_per_second": length * concurrency / seconds,
                    "dp_request_counts": dict(counts),
                    "responses": responses,
                }
                report["cases"].append(case)
                save()
                print(
                    json.dumps({k: v for k, v in case.items() if k != "responses"}),
                    flush=True,
                )
    report["status"] = "passed"
    save()


if __name__ == "__main__":
    main()
