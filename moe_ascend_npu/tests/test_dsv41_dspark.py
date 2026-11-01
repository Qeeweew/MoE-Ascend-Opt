"""910B DSpark helper interfaces and real acceptance commits under NPU Graph."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from moe_ascend_npu.patches.dsv41_dspark import apply


class CommitRecorder:
    def __init__(self, rows):
        self.committed = torch.zeros(rows, device="npu", dtype=torch.int32)

    def commit_after_verify(self, lengths):
        self.committed.copy_(lengths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.environ["MOE_DSV41_910B"] = "1"
    torch.set_num_threads(1)
    apply()
    from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
    from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
        ScheduleVerifyLensTopk,
    )
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
    from sglang.srt.speculative.dspark_components.dspark_planner import (
        DSparkScheduleConfig,
    )
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        TargetVerifyExecutor,
    )
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync

    records = []
    from sglang.kernels.ops.speculative.dspark.dspark_accept import _row_argmax

    # Real verification crosses 64 logits rows at local batch 11. Cover its
    # former CUDA dispatch boundary, first-index ties, NaN and infinities.
    fixture = torch.full((8, 65537), -10.0)
    fixture[0, 7] = fixture[0, 65536] = 20
    fixture[1].fill_(float("-inf"))
    fixture[2, 65536] = float("inf")
    fixture[3, 13] = fixture[3, 65536] = float("nan")
    fixture[4, 19] = float("nan")
    fixture[4, 20] = float("inf")
    logits = fixture.npu()
    torch.testing.assert_close(_row_argmax(logits, fused=True).cpu(), fixture.argmax(-1), rtol=0, atol=0)
    records.append({"kind": "argmax_ties_nonfinite", "status": "passed"})
    gamma, width, vocab = 5, 6, 129280
    sync = SpecTpSync(SimpleNamespace(world_size=1))
    for rows in (*range(1, 9), 16, 33, 64):
        backend = CommitRecorder(rows)
        runner = SimpleNamespace(
            attn_backend=backend,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="deepseek_v41")
            ),
        )
        executor = TargetVerifyExecutor(
            target_worker=SimpleNamespace(model_runner=runner),
            gamma=gamma,
            verify_num_draft_tokens=width,
            model_runner=runner,
            kv_injector=None,
            tp_sync=sync,
        )
        candidates = torch.randint(
            2, 1000, (rows, width), device="npu", dtype=torch.int64
        )
        logits = torch.empty((rows * width, vocab), dtype=torch.float32, device="npu")
        prefix = torch.arange(rows, device="npu", dtype=torch.int64) + 10
        block = DraftBlockResult(
            draft_tokens=candidates[:, 1:],
            corrected_logits=None,
            greedy_mask=torch.ones(rows, device="npu", dtype=torch.bool),
            temperatures=torch.ones(rows, device="npu"),
            greedy_draft=True,
        )

        def accept(
            executor=executor,
            rows=rows,
            candidates=candidates,
            logits=logits,
            block=block,
            prefix=prefix,
        ):
            return executor.accept_and_finalize(
                folded_accept=False,
                bs=rows,
                verify_ids_2d=candidates,
                target_logits=logits,
                draft_block=block,
                sampling_info=None,
                draft_input=None,
                layout=None,
                prefix_lens=prefix,
                draft_tokens=candidates[:, 1:],
            )

        predictions = torch.randint(1001, 2000, (rows, width))
        logits.fill_(-100)
        logits.scatter_(1, predictions.reshape(-1, 1).npu(), 100)
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            accept()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = accept()
        for turn in range(3):
            ids = torch.randint(2, 1000, (rows, width))
            desired = (torch.arange(rows) + turn * 2) % width
            predictions = torch.randint(1001, 2000, (rows, width))
            for request in range(rows):
                n = int(desired[request])
                predictions[request, :n] = ids[request, 1 : n + 1]
            candidates.copy_(ids)
            logits.fill_(-100)
            logits.scatter_(1, predictions.reshape(-1, 1).npu(), 100)
            graph.replay()
            torch.npu.synchronize()
            expected_bonus = predictions[torch.arange(rows), desired]
            expected_tokens = torch.cat(
                (ids[:, 1:], torch.zeros(rows, 1, dtype=torch.int64)), dim=1
            )
            expected_tokens[torch.arange(rows), desired] = expected_bonus
            torch.testing.assert_close(
                output.correct_len.cpu(), desired.int(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                output.bonus.cpu(), expected_bonus, rtol=0, atol=0
            )
            torch.testing.assert_close(
                output.out_tokens.cpu(), expected_tokens, rtol=0, atol=0
            )
            torch.testing.assert_close(
                output.commit_lens.cpu(), desired.int() + 1, rtol=0, atol=0
            )
            torch.testing.assert_close(
                backend.committed.cpu(), desired.int() + 1, rtol=0, atol=0
            )
            torch.testing.assert_close(
                output.new_seq_lens.cpu(), prefix.cpu() + desired + 1, rtol=0, atol=0
            )
        records.append(
            {
                "kind": "accept_finalize_commit_graph",
                "batch": rows,
                "verify_width": width,
                "vocab": vocab,
                "replays": 3,
                "status": "passed",
            }
        )
        del graph, output, logits

        # Exercise the actual SGLang cache-location helper selected on NPU.
        req_to_token = torch.arange(
            (rows + 1) * 128, device="npu", dtype=torch.int32
        ).view(rows + 1, 128)
        slots = torch.arange(1, rows + 1, device="npu", dtype=torch.int32)
        start = torch.arange(rows, device="npu", dtype=torch.int64) + 3
        result = assign_extend_cache_locs_func(
            slots, req_to_token, start, start + width, rows, width, "npu:0"
        )
        expected = req_to_token[
            slots.long()[:, None],
            start.long()[:, None] + torch.arange(width, device="npu"),
        ]
        torch.testing.assert_close(
            result.long(), expected.reshape(-1).long(), rtol=0, atol=0
        )
        records.append({"kind": "cache_locations", "batch": rows, "status": "passed"})

    cfg = DSparkScheduleConfig(gamma=5)
    confidence = torch.full((8, 5), 0.5, device="npu", dtype=torch.float32)
    ScheduleVerifyLensTopk.execute(confidence=confidence, budget=16, cfg=cfg)
    from moe_ascend_npu.patches.dsv41_dspark import _schedule
    cache_entries = _schedule.cache_info().currsize
    for budget in range(1, 49):
        actual = ScheduleVerifyLensTopk.execute(confidence=confidence, budget=budget, cfg=cfg)
        expected = ScheduleVerifyLensTopk.execute(confidence=confidence.cpu(), budget=budget, cfg=cfg)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert _schedule.cache_info().currsize == cache_entries, "budget changes retained new workspaces"
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        result = ScheduleVerifyLensTopk.execute(
            confidence=confidence, budget=16, cfg=cfg
        )
    for turn in range(3):
        values = torch.rand(8, 5).round() * 0.5
        confidence.copy_(values)
        graph.replay()
        torch.npu.synchronize()
        expected = ScheduleVerifyLensTopk.execute(confidence=values, budget=16, cfg=cfg)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    records.append(
        {
            "kind": "native_schedule_graph",
            "batch": 8,
            "gamma": 5,
            "replays": 3,
            "status": "passed",
        }
    )
    report = {"status": "passed", "cases": records}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
