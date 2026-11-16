"""HTTP smoke for serve_dsv41_cpu_offload.sh with Graph, DSpark and bounded replay.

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


def check_responses(args, model, report):
    payload = dict(model=model, input="简短回答：17 + 25 等于多少？",
                   max_output_tokens=32, temperature=0, store=False)
    result = http(args.url, "/v1/responses", payload, timeout=args.request_timeout)
    report["responses"] = result
    if result.get("object") != "response" or result.get("status") not in ("completed", "incomplete"):
        raise AssertionError(f"invalid Responses result: {result}")
    if not any(part.get("text") for item in result.get("output", [])
               for part in (item.get("content") or []) if part.get("type") == "output_text"):
        raise AssertionError(f"empty Responses output: {result}")
    print("PASS Responses non-streaming output", flush=True)

    request = urllib.request.Request(
        args.url + "/v1/responses",
        data=json.dumps(dict(payload, stream=True)).encode(),
        headers={"Content-Type": "application/json"},
    )
    events = report["responses_stream"] = []
    with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise AssertionError(f"invalid Responses stream type: {response.headers}")
        for line in response:
            if line.startswith(b"data:"):
                data = line[len(b"data:"):].strip()
                if data and data != b"[DONE]":
                    events.append(json.loads(data))
    terminal = [event for event in events if event.get("type") in (
        "response.completed", "response.incomplete", "response.failed", "error")]
    if not terminal or terminal[-1].get("response", {}).get("status") not in ("completed", "incomplete"):
        raise AssertionError(f"invalid Responses terminal event: {events}")
    if not any(event.get("type") == "response.output_text.delta" and event.get("delta") for event in events):
        raise AssertionError(f"empty Responses stream: {events}")
    print("PASS Responses streaming output and terminal event", flush=True)


def run(args, report):
    deadline = time.monotonic() + args.startup_timeout
    while True:
        try:
            with urllib.request.urlopen(args.url + "/health", timeout=2) as response:
                if response.status == 200:
                    break
        except (OSError, urllib.error.URLError):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU-offload server did not become ready") from None
        time.sleep(1)
    report["server_info"] = info = http(args.url, "/server_info")
    for key, expected in (
        ("tp_size", 1), ("ep_size", 1),
        ("disable_cuda_graph", False), ("disable_radix_cache", False),
        ("enable_decoder_swa_bounded_replay", True),
        ("enable_encoder_swa_bounded_replay", True),
    ):
        if info.get(key) != expected:
            raise AssertionError(f"server {key}: {info.get(key)!r}, expected {expected!r}")
    if str(info.get("speculative_algorithm")).upper() != "DSPARK":
        raise AssertionError("the smoke requires the default DSpark profile")

    def generate(label, *, text=None, input_ids=None):
        payload = dict(
            return_logprob=True,
            sampling_params=dict(temperature=0, max_new_tokens=16, ignore_eos=True),
        )
        payload["input_ids" if input_ids is not None else "text"] = (
            input_ids if input_ids is not None else text
        )
        result = http(args.url, "/generate", payload, timeout=args.request_timeout)
        meta = result["meta_info"]
        if meta["completion_tokens"] != 16:
            raise AssertionError(result)
        if (meta.get("finish_reason") or {}).get("type") == "abort":
            raise AssertionError(result)
        probabilities = meta.get("output_token_logprobs", [])
        if len(probabilities) != 16 or not all(
            item[0] is not None and math.isfinite(item[0]) for item in probabilities
        ):
            raise AssertionError(f"invalid output log probabilities: {result}")
        return dict(label=label, response=result)

    with ThreadPoolExecutor(max_workers=2) as pool:
        report["short_requests"] = list(pool.map(
            lambda index: generate(f"short-{index}",
                                   text=f"Request {index}: compute 17 + 25."),
            range(4),
        ))
    print("PASS four short requests, concurrency two", flush=True)

    from scripts.benchmarks.dsv41_benchmark_utils import fixed_length_prompts, flush_cache

    prompts = fixed_length_prompts(args.model_path, 512, 2)
    flush_cache(args.url)
    with ThreadPoolExecutor(max_workers=2) as pool:
        report["prefill_requests"] = list(pool.map(
            lambda index: generate(f"prefill-{index}", input_ids=prompts[index]),
            range(2),
        ))
    print("PASS two 512-token prefill requests", flush=True)
    report["prefix_replay"] = generate("prefix-replay", input_ids=prompts[0])
    if report["prefix_replay"]["response"]["meta_info"].get("cached_tokens", 0) <= 0:
        raise AssertionError("repeated prompt did not exercise prefix-cache replay")
    print("PASS cached-prefix request with finite generation", flush=True)

    model = http(args.url, "/v1/models")["data"][0]["id"]
    chat = http(args.url, "/v1/chat/completions", dict(
        model=model, messages=[dict(role="user", content="用一句话解释CPU offload。")],
        max_tokens=32, temperature=0,
    ), timeout=args.request_timeout)
    message = chat["choices"][0]["message"]
    if not (message.get("content") or message.get("reasoning_content")):
        raise AssertionError(f"empty chat response: {chat}")
    report["chat"] = chat
    print("PASS Chat Completions response", flush=True)
    check_responses(args, model, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31086")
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
