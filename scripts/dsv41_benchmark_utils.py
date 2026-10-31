"""Fixed-length, distinct chat prompts shared by serving benchmarks."""

import urllib.request


def flush_cache(url):
    """Wait for asynchronous request cleanup, then require a successful flush."""
    req = urllib.request.Request(
        url + "/flush_cache?timeout=60",
        data=b"{}",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=70) as response:
        return response.read().decode()


def fixed_length_prompts(model_path, length, count):
    from sglang.srt.entrypoints.openai.encoding_dsv41 import encode_messages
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
        encoded = tokenizer.encode(
            encode_messages(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Request identifier: {index}.\n{content}\n"
                            "Compute 17 + 25. Answer with the number only."
                        ),
                    }
                ],
                thinking_mode="chat",
            ),
            add_special_tokens=False,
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
