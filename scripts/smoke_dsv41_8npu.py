"""HTTP smoke for serve_dsv41_8npu.sh with Graph, DSpark and bounded replay.

Run against the isolated test server after starting the normal launcher. This
checks startup and finite generation, not model quality or cross-batch parity.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def http(url, path, payload=None, *, timeout=600):
    request = urllib.request.Request(
        url + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    return json.loads(data) if data else None


def run(args, report):
    deadline = time.monotonic() + args.startup_timeout
    while True:
        try:
            with urllib.request.urlopen(args.url + "/health", timeout=2) as response:
                if response.status == 200:
                    break
        except (OSError, urllib.error.URLError):
            if time.monotonic() >= deadline:
                raise TimeoutError("eight-card server did not become ready") from None
        time.sleep(1)
    report["server_info"] = info = http(args.url, "/server_info")
    for key, expected in (
        ("tp_size", 8), ("attn_dp_size", 8), ("ep_size", 8),
        ("disable_cuda_graph", False), ("disable_radix_cache", False),
        ("enable_decoder_swa_bounded_replay", True),
        ("enable_encoder_swa_bounded_replay", True),
    ):
        if info.get(key) != expected:
            raise AssertionError(f"server {key}: {info.get(key)!r}, expected {expected!r}")
    if str(info.get("speculative_algorithm")).upper() != "DSPARK":
        raise AssertionError("the smoke requires the default DSpark profile")

    def generate(label, rank, *, text=None, input_ids=None):
        payload = dict(
            routed_dp_rank=rank, return_logprob=True,
            sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True),
        )
        payload["input_ids" if input_ids is not None else "text"] = (
            input_ids if input_ids is not None else text
        )
        result = http(args.url, "/generate", payload, timeout=args.request_timeout)
        meta = result["meta_info"]
        if meta["completion_tokens"] != 16 or meta["dp_rank"] != rank:
            raise AssertionError(result)
        if (meta.get("finish_reason") or {}).get("type") == "abort":
            raise AssertionError(result)
        probabilities = meta.get("output_token_logprobs", [])
        if len(probabilities) != 16 or not all(
            item[0] is not None and math.isfinite(item[0]) for item in probabilities
        ):
            raise AssertionError(f"invalid output log probabilities: {result}")
        return dict(label=label, rank=rank, response=result)

    with ThreadPoolExecutor(max_workers=16) as pool:
        report["short_requests"] = list(pool.map(
            lambda index: generate(f"short-{index}", index % 8,
                                   text=f"Request {index}: compute 17 + 25."),
            range(16),
        ))
    print("PASS 16 short requests across all eight attention DP ranks", flush=True)

    from dsv41_benchmark_utils import fixed_length_prompts, flush_cache

    prompts = fixed_length_prompts(args.model_path, 4096, 8)
    flush_cache(args.url)
    with ThreadPoolExecutor(max_workers=8) as pool:
        report["prefill_requests"] = list(pool.map(
            lambda rank: generate(f"prefill-{rank}", rank, input_ids=prompts[rank]),
            range(8),
        ))
    print("PASS eight 4096-token prefill requests", flush=True)
    report["prefix_replay"] = generate("prefix-replay", 0, input_ids=prompts[0])
    if report["prefix_replay"]["response"]["meta_info"].get("cached_tokens", 0) <= 0:
        raise AssertionError("repeated prompt did not exercise prefix-cache replay")
    print("PASS cached-prefix request with finite generation", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31088")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = dict(status="failed", url=args.url, scope="startup and finite HTTP generation")
    started = time.monotonic()
    try:
        run(args, report)
        report["status"] = "passed"
    except BaseException as error:
        report["error"] = str(error)
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
