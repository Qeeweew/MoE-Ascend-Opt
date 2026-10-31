"""Cold-cache fixed-prompt prefill: one output token, warmup then measured rounds."""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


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
    parser.add_argument("--url", default="http://127.0.0.1:31088")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--input-tokens", type=int, nargs="+", default=[8192])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.input_tokens) < 128 or min(args.concurrency) < 1 or args.rounds < 1:
        parser.error("input-tokens >= 128, concurrency >= 1 and rounds >= 1 required")
    from sglang.srt.entrypoints.openai.encoding_dsv41 import encode_messages
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    paragraph = (
        "A computer processes data using memory and arithmetic. Cache stores recently used values. "
        "Sequential memory access helps bandwidth. This paragraph supplies background context.\n"
    )
    target = max(args.input_tokens)
    unit = tokenizer.encode(paragraph, add_special_tokens=False)
    copies = (target + len(unit) - 1) // len(unit) + 1
    middle = tokenizer.encode(paragraph * copies, add_special_tokens=False)
    while len(middle) < target:
        copies += max(1, copies // 8)
        middle = tokenizer.encode(paragraph * copies, add_special_tokens=False)
    server = request(args.url, "/server_info")
    assert not server.get("disable_cuda_graph", False), "keep NPU Graph enabled"
    ranks = server["attn_dp_size"]
    report = {"server_info": server, "output_tokens": 1, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    for length in args.input_tokens:
        content = (
            tokenizer.decode(middle[: length - 100])
            + "\nCompute 17 + 25. Answer with the number only."
        )
        encoded = tokenizer.encode(
            encode_messages(
                [{"role": "user", "content": content}], thinking_mode="chat"
            ),
            add_special_tokens=False,
        )
        assert len(encoded) <= length, "input is too short for the chat template"
        encoded = middle[: length - len(encoded)] + encoded
        assert len(encoded) == length
        for concurrency in args.concurrency:
            for iteration in range(args.rounds + 1):
                request(args.url, "/flush_cache", {})
                barrier = threading.Barrier(concurrency)

                def generate(index):
                    barrier.wait()
                    response = request(
                        args.url,
                        "/generate",
                        {
                            "input_ids": encoded,
                            "routed_dp_rank": index % ranks,
                            "sampling_params": {
                                "temperature": 0,
                                "max_new_tokens": 1,
                                "ignore_eos": True,
                            },
                        },
                    )
                    meta = response["meta_info"]
                    assert (
                        meta["prompt_tokens"] == length and meta["cached_tokens"] == 0
                    ), response
                    assert (
                        meta["completion_tokens"] == 1
                        and meta["dp_rank"] == index % ranks
                    ), response
                    assert response["text"].strip() == "42", response
                    return response

                start = time.monotonic()
                with ThreadPoolExecutor(concurrency) as pool:
                    responses = list(pool.map(generate, range(concurrency)))
                seconds = time.monotonic() - start
                case = dict(
                    input_tokens=length,
                    concurrency=concurrency,
                    iteration=iteration,
                    warmup=iteration == 0,
                    seconds=seconds,
                    input_tokens_per_second=length * concurrency / seconds,
                    responses=responses,
                )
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
