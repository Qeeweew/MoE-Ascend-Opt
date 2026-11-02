"""Decode metadata: no CPU mirror, DP holes, page remaps and live Graph inputs."""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401


def main():
    assert len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")) == 1
    from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    device = torch.device("npu:0")
    context, slots = 1024, 96
    table_cpu = torch.arange(slots * context, dtype=torch.int32).view(slots, context)
    table_cpu[0].zero_()
    table = table_cpu.to(device)
    # Distinct FULL/SWA page IDs catch accidentally using the FULL page table.
    mapping_cpu = torch.arange(slots * context, dtype=torch.int64) + 128
    mapping = torch.cat((mapping_cpu, torch.tensor([-1]))).to(device)
    pool = SimpleNamespace(
        num_req_slots=slots,
        request_window=None,
        register_request_state_owner=lambda owner: None,
        translate_loc_from_full_to_swa=lambda indices: mapping[indices],
    )
    backend = DSV41AttentionBackend(
        SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    index_source_layer_ids=[], num_attention_heads=64
                ),
                context_len=context,
            ),
            server_args=SimpleNamespace(
                tp_size=8,
                attn_dp_size=8,
                max_running_requests=slots,
                chunked_prefill_size=8192,
            ),
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=table),
            device="npu:0",
        )
    )
    records = []
    stream = torch.npu.Stream()
    for batch in (1, 6, 8, 33, 70):
        requests = torch.arange(1, batch + 1, dtype=torch.int64)
        positions = (torch.arange(batch, dtype=torch.int64) * 17 + 127) % context
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=batch,
            input_ids=torch.ones(batch, dtype=torch.int64, device=device),
            req_pool_indices=requests.to(device),
            positions=positions.to(device),
            seq_lens=torch.full((batch,), -999, dtype=torch.int32, device=device),
            seq_lens_cpu=None,
            seq_lens_sum=0,
            out_cache_loc=table[requests.to(device), positions.to(device)].long(),
        )

        def stage(fb=fb):
            # Catch accidental readbacks even when a source tensor is on CPU.
            with patch.object(
                torch.Tensor, "cpu", side_effect=AssertionError("decode readback")
            ):
                backend.init_forward_metadata_out_graph(fb)

        stage()
        meta = backend.forward_metadata
        pointers = {
            name: getattr(meta, name).data_ptr()
            for name in (
                "cu",
                "lengths",
                "requests",
                "accepted",
                "starts",
                "table",
                "compressed_table",
                "full_slots",
                "swa_slots",
            )
        }
        with torch.npu.stream(stream):
            backend.init_forward_metadata_in_graph(fb)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            backend.init_forward_metadata_in_graph(fb)

        for mode in ("live", "holes", "idle", "reactivated"):
            requests = torch.arange(1, batch + 1, dtype=torch.int64)
            if mode == "holes":
                requests[::2] = 0
            if mode == "idle":
                requests.zero_()
            positions = (positions + 1) % context
            fb.req_pool_indices.copy_(requests)
            fb.positions.copy_(positions)
            if mode == "reactivated":
                table_cpu[1:, :] = table_cpu[1:, :].roll(128, dims=1)
                table.copy_(table_cpu)
            physical = table_cpu[requests, positions].long()
            if mode == "idle":
                fb.out_cache_loc = physical[:0].to(device)
            else:
                fb.out_cache_loc = physical.to(device)
            stage()
            graph.replay()
            torch.npu.synchronize()
            live = requests != 0
            prefix = torch.where(live, positions, 0)
            full_slots = torch.where(live, physical, -1)
            expected = {
                "cu": torch.arange(batch + 1, dtype=torch.int32),
                "lengths": (prefix + 1).int(),
                "starts": prefix,
                "requests": torch.where(
                    live, requests, slots + torch.arange(batch)
                ).int(),
                "accepted": live.int(),
                "full_slots": full_slots,
                "swa_slots": torch.where(live, mapping_cpu[physical], -1),
                "compressed_table": table_cpu[requests, ::128] // 128,
                "table": (mapping_cpu[table_cpu[requests, ::128].long()] // 128).int(),
            }
            for name, value in expected.items():
                actual = getattr(meta, name)
                torch.testing.assert_close(actual.cpu(), value, rtol=0, atol=0)
                assert actual.data_ptr() == pointers[name]
            for ratio in (1, 2):
                torch.testing.assert_close(
                    meta.cmp_lengths[ratio].cpu(), (prefix + 1).int() // ratio
                )
                torch.testing.assert_close(
                    meta.residual[ratio].cpu(), (prefix + 1).int() % ratio
                )
            records.append({"batch": batch, "mode": mode})
        del graph
    print(
        json.dumps(
            {
                "status": "passed",
                "physical": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                "cases": records,
            }
        )
    )


if __name__ == "__main__":
    main()
