"""MT-Bench multi-turn prompts for DSpark acceptance, without judge scoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import urllib.request


def request(url, path, body=None):
    req = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31088")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--question-ids", type=int, nargs="+")
    args = parser.parse_args()
    if args.workers < 1 or args.max_tokens < 1:
        parser.error("workers and max-tokens must be positive")
    from sglang.srt.entrypoints.openai.encoding_dsv41 import encode_messages

    questions = [json.loads(line) for line in args.questions.read_text().splitlines()]
    for question in questions:
        # LMSYS uses turns; HuggingFaceH4's raw MT-Bench mirror uses prompt.
        if "turns" not in question:
            question["turns"] = question["prompt"]
    if args.question_ids:
        questions = [q for q in questions if q["question_id"] in args.question_ids]
    if not questions:
        parser.error("no matching questions")
    args.output.mkdir(parents=True, exist_ok=False)
    info = request(args.url, "/server_info")
    if args.workers > info["attn_dp_size"]:
        parser.error("workers must not exceed the number of attention DP ranks")
    (args.output / "server_info_before.json").write_text(json.dumps(info, indent=2) + "\n")

    def conversation(question, rank):
        messages = []
        turns = []
        for turn, prompt in enumerate(question["turns"]):
            messages.append({"role": "user", "content": prompt})
            encoded = encode_messages(messages, thinking_mode="chat")
            start = time.monotonic()
            result = request(args.url, "/generate", {
                "input_ids" if isinstance(encoded, list) else "text": encoded,
                "routed_dp_rank": rank,
                "sampling_params": {"temperature": 0, "max_new_tokens": args.max_tokens},
            })
            meta = result["meta_info"]
            if (meta.get("finish_reason") or {}).get("type") == "abort":
                raise RuntimeError(result)
            turns.append({"turn": turn + 1, "elapsed_s": time.monotonic() - start,
                          "messages": list(messages), "result": result})
            messages.append({"role": "assistant", "content": result["text"]})
            # Preserve every completed turn if a later request fails.
            (args.output / f"question_{question['question_id']}.json").write_text(
                json.dumps({"question": question, "dp_rank": rank, "turns": turns},
                           indent=2, ensure_ascii=False) + "\n")
        return {"question_id": question["question_id"], "category": question["category"],
                "turns": turns}

    completed = []
    # One sequential queue per physical attention-DP rank avoids cross-client
    # state and preserves a real two-turn conversation for each question.
    def rank_queue(rank):
        return [conversation(q, rank) for q in questions[rank::args.workers]]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(rank_queue, rank) for rank in range(args.workers)]
        for future in as_completed(futures):
            completed.extend(future.result())
            print(f"completed {len(completed)}/{len(questions)} questions", flush=True)
    summary = {"status": "passed", "scope": "MT-Bench prompts, greedy, two turns, no judge score",
               "max_tokens": args.max_tokens, "questions": len(completed), "categories": {}}
    for category in ["overall", *sorted({q["category"] for q in completed})]:
        rows = [t["result"]["meta_info"] for q in completed
                if category == "overall" or q["category"] == category
                for t in q["turns"]]
        accepted = sum(r.get("spec_num_correct_drafts", 0) for r in rows)
        proposed = sum(r.get("spec_num_proposed_drafts", 0) for r in rows)
        verifies = sum(r.get("spec_verify_ct", 0) for r in rows)
        tokens = sum(r["completion_tokens"] for r in rows)
        record = {
            "turns": len(rows), "output_tokens": tokens, "accepted_drafts": accepted,
            "proposed_drafts": proposed, "verify_calls": verifies,
            "accept_rate": accepted / proposed if proposed else None,
            "tokens_per_verify": tokens / verifies if verifies else None,
            "retractions": sum(r.get("num_retractions", 0) for r in rows),
        }
        if category == "overall":
            summary["overall"] = record
        else:
            summary["categories"][category] = record
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "server_info_after.json").write_text(
        json.dumps(request(args.url, "/server_info"), indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
