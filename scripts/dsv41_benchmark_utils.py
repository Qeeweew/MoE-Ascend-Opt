"""Fixed-length, distinct chat prompts shared by serving benchmarks."""

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path


@cache
def _recipe(model_path):
    from tokenizers import Tokenizer
    from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

    return DeepSeekRecipe("dsv41", Tokenizer.from_file(str(Path(model_path) / "tokenizer.json")))


def encode_chat(model_path, messages):
    """Use the same recipe/tokenizer contract as the current SGLang server."""
    return _recipe(str(model_path)).encode({"messages": messages, "thinking": False})


def flush_cache(url):
    """Wait for asynchronous request cleanup, then require a successful flush."""
    req = urllib.request.Request(
        url + "/flush_cache?timeout=60",
        data=b"{}",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=70) as response:
        return response.read().decode()


def prime_cache(url, prompts, dp_size):
    """Populate each rank's exact prefix with one output token per request.

    This is an explicit decode measurement condition: it avoids long cold
    prefill admission gaps but retains the full requested context in KV.
    """
    def generate(index):
        body = dict(input_ids=prompts[index], routed_dp_rank=index % dp_size,
                    sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True))
        req = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            result = json.load(response)
        meta = result["meta_info"]
        assert meta["completion_tokens"] == 1, result
        if dp_size > 1:
            assert meta["dp_rank"] == index % dp_size, result
        assert meta["prompt_tokens"] == len(prompts[index]) and meta["cached_tokens"] == 0, result
        return result

    start = time.monotonic()
    with ThreadPoolExecutor(len(prompts)) as pool:
        responses = list(pool.map(generate, range(len(prompts))))
    return dict(seconds=time.monotonic() - start, requests=responses)


def fixed_length_prompts(model_path, length, count, *, task=None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    paragraph = (
        "A computer processes data using memory and arithmetic. Cache stores recently used values. "
        "Sequential memory access helps bandwidth. This paragraph supplies background context.\n"
    )
    unit = tokenizer.encode(paragraph, add_special_tokens=False)
    background = tokenizer.encode(
        paragraph * ((length + len(unit) - 1) // len(unit) + 2),
        add_special_tokens=False,
    )
    content = tokenizer.decode(background[:length])
    prompts = []
    for index in range(count):
        encoded = encode_chat(
            model_path,
            [{
                "role": "user",
                "content": (
                    f"Request identifier: {index}.\n{content}\n"
                    + (task or "Compute 17 + 25. Answer with the number only.")
                ),
            }],
        )
        # Remove only background tokens, preserving the distinct request prefix,
        # final question and official assistant prefix. No common 128-token page
        # can be reused by the simultaneous requests on the same DP rank.
        excess = len(encoded) - length
        if excess < 0 or 64 + excess > len(encoded) - 32:
            raise ValueError("prompt length cannot preserve the chat boundaries")
        encoded = encoded[:64] + encoded[64 + excess :]
        assert len(encoded) == length
        prompts.append(encoded)
    assert len({tuple(p[:128]) for p in prompts}) == count
    return prompts
