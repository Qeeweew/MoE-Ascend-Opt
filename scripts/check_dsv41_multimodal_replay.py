"""Existing-server V4.1 image replay regression, including cached visual rows."""

import argparse
import base64
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

from dsv41_benchmark_utils import fixed_length_prompts, flush_cache


def main():
    from PIL import Image
    from sglang.srt.entrypoints.openai.encoding_dsv41 import encode_messages
    from sglang.srt.multimodal.deepseek_v41_image_processing import (
        num_image_tokens,
        plan_image_grid,
    )
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31088")
    parser.add_argument("--model-path", default="/mnt/models/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--output", type=Path, required=True)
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
    assert info["enable_encoder_swa_bounded_replay"]
    assert info["enable_decoder_swa_bounded_replay"]
    assert not info["disable_cuda_graph"]
    report = {"server_info": info, "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    config = json.loads((Path(args.model_path) / "config.json").read_text())
    image_token = config["image_token_id"]
    vision = config["vision_config"]
    shape = SimpleNamespace(
        vision_patch_size=vision["patch_size"],
        vision_downsample_ratio=vision["downsample_ratio"],
        vision_max_n_token=vision["max_image_tokens"],
        vision_min_pixels=vision["min_pixels"],
        vision_max_wh_ratio=vision["max_wh_ratio"],
    )
    rows, columns, _, _ = plan_image_grid(32, 32, shape)
    image_tokens = num_image_tokens(rows, columns)
    images = {}
    for color in ("red", "blue"):
        stream = io.BytesIO()
        Image.new("RGB", (32, 32), color).save(stream, format="PNG")
        images[color] = (
            "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
        )

    def image_case(label, start, colors, dp=0):
        content = [
            {
                "type": "text",
                "text": "Background notes about memory and arithmetic. " * (start + 32),
            }
        ]
        for index, color in enumerate(colors):
            if index:
                content.append({"type": "text", "text": "Next image:"})
            content.append({"type": "image_url", "image_url": {"url": images[color]}})
        content.append(
            {
                "type": "text",
                "text": "What color is the last image? Answer with one color word.",
            }
        )
        ids = tokenizer.encode(
            encode_messages(
                [{"role": "user", "content": content}], thinking_mode="chat"
            ),
            add_special_tokens=False,
        )
        excess = ids.index(image_token) - start
        assert excess >= 0 and start > 64
        ids = ids[:64] + ids[64 + excess :]
        spans, expanded = [], 0
        for i, token in enumerate(ids):
            if token == image_token:
                begin = i + expanded
                spans.append((begin, begin + image_tokens))
                expanded += image_tokens - 1
        assert len(spans) == len(colors)
        return {
            "label": label,
            "input_ids": ids,
            "image_data": [images[c] for c in colors],
            "expected": colors[-1],
            "dp": dp,
            "spans": spans,
            "prompt_tokens": len(ids) + expanded,
        }

    def generate(case, hot=False, max_cached=None):
        started = time.monotonic()
        body = {
            "input_ids": case["input_ids"],
            "routed_dp_rank": case["dp"],
            "sampling_params": {"temperature": 0, "max_new_tokens": 16},
        }
        if case.get("image_data"):
            body["image_data"] = case["image_data"]
        response = request("/generate", body)
        meta = response["meta_info"]
        record = {
            "label": case["label"],
            "hot": hot,
            "dp": case["dp"],
            "seconds": time.monotonic() - started,
            "spans": case.get("spans", []),
            "response": response,
        }
        assert meta["prompt_tokens"] == case["prompt_tokens"], record
        assert meta["dp_rank"] == case["dp"], record
        assert case["expected"] in response["text"].strip().lower(), record
        cached = meta["cached_tokens"]
        if hot:
            assert cached > 0, record
            record["replay_interval"] = [max(0, cached - 128), cached]
            record["overlapping_image_spans"] = sum(
                max(0, cached - 128) < end and start < cached
                for start, end in case.get("spans", [])
            )
        elif max_cached is not None:
            assert cached <= max_cached, record
        else:
            assert cached == 0, record
        return record

    def append(record):
        report["cases"].append(record)
        save()
        print(
            json.dumps({k: v for k, v in record.items() if k != "response"}), flush=True
        )

    save()
    try:
        cases = [
            image_case("image-in-replay", 196, ["red"]),
            image_case("two-images-in-replay", 170, ["red", "blue"]),
            image_case("chunked-image-replay", 4300, ["blue"]),
        ]
        for case in cases:
            flush_cache(args.url)
            append(generate(case))
            hot = generate(case, hot=True)
            assert hot["overlapping_image_spans"] >= (
                2 if len(case["spans"]) == 2 else 1
            ), hot
            append(hot)
        # Identical text with different pixels must not reuse visual main KV.
        flush_cache(args.url)
        red = image_case("changed-image-red", 196, ["red"])
        blue = image_case("changed-image-blue", 196, ["blue"])
        append(generate(red))
        append(generate(blue, max_cached=red["spans"][0][0] // 128 * 128))
        append(generate(blue, hot=True))
        # Exercise the OpenAI adapter as well as native image_data ingress.
        flush_cache(args.url)
        response = request(
            "/v1/chat/completions",
            {
                "model": args.model_path,
                "temperature": 0,
                "max_completion_tokens": 16,
                "chat_template_kwargs": {"thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": images["red"]}},
                            {
                                "type": "text",
                                "text": "What color is this image? Answer with one color word.",
                            },
                        ],
                    }
                ],
            },
        )
        assert "red" in response["choices"][0]["message"]["content"].lower(), response
        append({"label": "openai-image-ingress", "response": response})
        flush_cache(args.url)
        text = fixed_length_prompts(args.model_path, 513, 1)[0]
        mixed = [
            {
                "label": "mixed-text",
                "input_ids": text,
                "prompt_tokens": len(text),
                "expected": "42",
                "dp": 0,
            },
            image_case("mixed-image-red", 196, ["red"], 1),
            image_case("mixed-two-images", 170, ["red", "blue"], 2),
            image_case("mixed-chunked-image", 4300, ["blue"], 3),
        ]
        if info["attn_dp_size"] == 8:
            mixed += [
                {**case, "dp": case["dp"] + 4, "label": case["label"] + "-dp8"}
                for case in mixed
            ]
        for hot in (False, True):
            with ThreadPoolExecutor(len(mixed)) as pool:
                for record in pool.map(
                    lambda case, hot=hot: generate(case, hot=hot), mixed
                ):
                    append(record)
        report["status"] = "passed"
    except BaseException as exc:
        report["status"], report["error"] = "failed", repr(exc)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
