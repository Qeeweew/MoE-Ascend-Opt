"""Existing-server DP4/TP2 or DP8/TP1 + EP8 bounded replay HTTP regression.

Run against each of the four CED/encoder-replay combinations. Raw responses
and timings go to --output; this is a finite regression, not a quality eval.
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from dsv41_benchmark_utils import fixed_length_prompts, flush_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31088")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dp", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()

    def request(path, body=None):
        req = Request(
            args.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=1800) as response:
            return json.load(response)

    info = request("/server_info")
    assert (info["tp_size"], info["attn_dp_size"], info["ep_size"]) == (8, args.dp, 8)
    assert not info.get("disable_cuda_graph", False)
    report = {"server_info": info, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    def generate(case):
        ids, dp, label, hot = case
        start = time.monotonic()
        response = request(
            "/generate",
            {
                "input_ids": ids,
                "routed_dp_rank": dp,
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                "return_logprob": True,
                "logprob_start_len": len(ids),
            },
        )
        record = {
            "label": label,
            "dp": dp,
            "seconds": time.monotonic() - start,
            "response": response,
        }
        meta = response["meta_info"]
        record["dp"] = meta["dp_rank"]
        record["routed_dp_rank"] = dp
        record["cached_tokens"] = meta["cached_tokens"]
        assert (dp is None or meta["dp_rank"] == dp) and (
            meta["prompt_tokens"] == len(ids)
        ), record
        assert response["text"].strip() == "42", record
        if hot is not None:
            assert (meta["cached_tokens"] > 0) == hot, record
        return record

    def run(cases):
        with ThreadPoolExecutor(len(cases)) as pool:
            for result in pool.map(generate, cases):
                report["cases"].append(result)
                save()
                print(
                    json.dumps({k: v for k, v in result.items() if k != "response"}),
                    flush=True,
                )

    save()
    prompts = [
        fixed_length_prompts(args.model_path, n, 1)[0]
        for n in ((513, 769, 4097, 8193) * (args.dp // 4))
    ]
    # Each single-DP request also exercises other idle peers at the CED switch.
    for dp, ids in enumerate(prompts):
        flush_cache(args.url)
        run([(ids, dp, "cold-single", False)])
        run([(ids, dp, "hot-single", True)])
    flush_cache(args.url)
    run([(ids, dp, "cold-uneven-dp", False) for dp, ids in enumerate(prompts)])
    run([(ids, dp, "hot-uneven-dp", True) for dp, ids in enumerate(prompts)])
    flush_cache(args.url)
    same_dp = fixed_length_prompts(args.model_path, 1025, 6)
    run([(ids, 0, "cold-batch-six", False) for ids in same_dp])
    run([(ids, 0, "hot-batch-six", True) for ids in same_dp])
    flush_cache(args.url)
    long_prompt = fixed_length_prompts(args.model_path, 32769, 1)[0]
    run([(long_prompt, 3, "cold-long-chunked", False)])
    run([(long_prompt, 3, "hot-long-chunked", True)])
    if info["load_balance_method"] == "round_robin":
        # Default routing rotates across independent DP caches. The first
        # request on each rank is cold; the first revisit must hit that rank.
        flush_cache(args.url)
        seen = set()
        for _ in range(args.dp + 1):
            run([(prompts[2], None, "default-round-robin-repeat", None)])
            meta = report["cases"][-1]["response"]["meta_info"]
            rank = meta["dp_rank"]
            assert (meta["cached_tokens"] > 0) == (rank in seen), meta
            seen.add(rank)
        assert seen == set(range(args.dp)), seen
    # Keep verify peers active through many Graph replays and an SWA ring wrap
    # while another DP rank enters a chunked CED prefill.
    from sglang.srt.entrypoints.openai.encoding_dsv41 import encode_messages
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    counting = tokenizer.encode(
        encode_messages(
            [
                {
                    "role": "user",
                    "content": "Write the integers from 1 to 1000 in order, separated by commas. No commentary.",
                }
            ],
            thinking_mode="chat",
        ),
        add_special_tokens=False,
    )
    flush_cache(args.url)
    with ThreadPoolExecutor(2) as pool:
        start = time.monotonic()
        future = pool.submit(
            request,
            "/generate",
            {
                "input_ids": counting,
                "routed_dp_rank": 3,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 320,
                    "ignore_eos": True,
                },
            },
        )
        # Let the short prompt reach decode before admitting the long peer.
        time.sleep(0.5)
        peer = generate((long_prompt, 0, "prefill-with-verify-peer", False))
        response = future.result()
    record = {
        "label": "decode-ring-wrap",
        "dp": 3,
        "seconds": time.monotonic() - start,
        "response": response,
    }
    assert response["meta_info"]["completion_tokens"] == 320, record
    numbers = [int(v) for v in re.findall(r"\d+", response["text"])]
    # The last number can be cut by max_new_tokens. All preceding numbers
    # must remain consecutive across replay, peer prefill and ring wrap.
    assert len(numbers) >= 64 and numbers[:-1] == list(range(1, len(numbers))), record
    report["cases"].extend([peer, record])
    report["status"] = "passed"
    save()


if __name__ == "__main__":
    main()
