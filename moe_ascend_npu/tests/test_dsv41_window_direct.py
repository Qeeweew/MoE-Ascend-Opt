"""Direct request-ring attention against staged storage and an independent oracle.

Run with MOE_DSV41_TEST_NPU=1, one ASCEND_RT_VISIBLE_DEVICES physical ID,
ASCEND_DEVICE_ID=0, and a qualified DSV41_NATIVE_DIR. No model load is needed.
"""

import os
import unittest
from types import SimpleNamespace

import torch


def _values(positions, request, attempt=0):
    positions = torch.as_tensor(positions, dtype=torch.float64)[:, None]
    features = torch.arange(512, dtype=torch.float64)[None, :]
    return (
        0.3
        * torch.sin(
            positions * 0.03125 + features * 0.071 + request * 0.3 + attempt * 0.43
        )
    ).bfloat16()


def _metadata():
    def tensor(values, dtype=torch.int64):
        return torch.tensor(values, dtype=dtype, device="npu")

    return SimpleNamespace(
        batch=3,
        rows=18,
        starts=tensor([255, 255, 0]),
        requests=tensor([1, 2, 3], torch.int32),
        # Graph padding retains a six-query total even though accepted is zero.
        lengths=tensor([261, 261, 6], torch.int32),
        accepted=tensor([6, 6, 0], torch.int32),
        table=torch.zeros((3, 8193), dtype=torch.int32, device="npu"),
        swa_slots=torch.empty(18, dtype=torch.int64, device="npu"),
        verify_commit_lens=tensor([6, 6, 0], torch.int32),
    )


@unittest.skipUnless(
    os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires a mapped 910B"
)
class DirectWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401

        physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        if not physical.isdigit() or os.environ.get("ASCEND_DEVICE_ID") != "0":
            raise RuntimeError(
                "bind one physical NPU with ASCEND_RT_VISIBLE_DEVICES=<id> "
                "and ASCEND_DEVICE_ID=0"
            )
        torch.npu.set_device(0)
        torch.set_num_threads(1)
        torch.manual_seed(1961)

    def test_attention_wrap_reject_graph_and_slot_reuse(self):
        from deepseek_v4_1_kernels.ops import PositionQuant, WindowAttention
        from deepseek_v4_1_kernels.tests.references.attention import attention_oracle
        from moe_ascend_npu.patches.dsv41_window import BF16RequestWindow

        write = PositionQuant()
        heads = 64  # Actual V4.1 attention DP8/TP1 shape.
        attention = WindowAttention(heads=heads)
        owners = [
            BF16RequestWindow(
                None,
                num_slots=4,
                layers=2,
                page_size=128,
                capacity=134,
                workspace_rows=4096,
                direct_ring=direct,
            )
            for direct in (False, True)
        ]
        metas = [_metadata(), _metadata()]
        q = (torch.randn(18, heads, 512) * 0.7).bfloat16().npu()
        values = torch.empty((18, 512), dtype=torch.bfloat16, device="npu")
        cu = torch.tensor([0, 6, 12, 18], dtype=torch.int32, device="npu")
        sinks = torch.randn(heads, device="npu")
        window_lengths = torch.zeros((18, 1), dtype=torch.int32, device="npu")
        storage = [
            torch.full((20, heads, 512), 83, dtype=torch.bfloat16, device="npu")
            for _ in owners
        ]
        outputs = [value[1:-1] for value in storage]

        def enqueue(index, commit=True):
            owner, meta = owners[index], metas[index]
            plan = owner.prepare(meta, width=6)
            cache = owner.buffer(0)
            write.scatter_bf16(values, meta.swa_slots, cache.squeeze(2))
            plan.pending[0].copy_(values)
            plan.pending[1].copy_(values)
            attention(
                q, cache, meta.table, cu, meta.lengths, sinks, window_lengths,
                out=outputs[index],
            )
            if commit:
                owner.commit_verify(meta)

        def check_oracle(index):
            owner, meta = owners[index], metas[index]
            owner.activate(meta.ring_plan)
            cache = owner.buffer(0).view(-1, 128, 1, 512).cpu()
            expected = attention_oracle(
                "swa",
                [
                    q.cpu(), cache, meta.table.cpu(), cu.cpu(), meta.lengths.cpu(),
                    sinks.cpu(), window_lengths.cpu(),
                ],
            )
            torch.testing.assert_close(outputs[index].cpu(), expected, atol=.003, rtol=.02)
            self.assertTrue(bool((storage[index][[0, -1]].cpu() == 83).all()))
            self.assertTrue(bool((outputs[index][12:].cpu() == 0).all()))
            self.assertTrue(bool((owner.ring[:, :256].cpu() == 0).all()))
            self.assertTrue(bool((owner.ring[:, 3 * 256:4 * 256].cpu() == 91).all()))
            return expected

        # AscendFlow workspaces must be warmed on the actual capture stream.
        values.zero_()
        for index in range(2):
            enqueue(index)
        torch.npu.synchronize()
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for index in range(2):
                enqueue(index)
                enqueue(index)
        stream.synchronize()
        graphs = []
        for index in range(2):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                enqueue(index)
            graphs.append(graph)
        stream.synchronize()

        def addresses():
            return [
                (
                    owner.ring.data_ptr(), meta.table.data_ptr(),
                    meta.swa_slots.data_ptr(), meta.ring_plan.pending.data_ptr(),
                )
                for owner, meta in zip(owners, metas)
            ]

        captured_addresses = addresses()
        for initial in (127, 128, 129, 255, 256, 257, 1048571):
            with self.subTest(initial=initial):
                histories = [{}, {}]
                starts = [initial, initial + 1]
                floors = [max(0, start - 256) for start in starts]
                for owner in owners:
                    owner.ring.fill_(91)
                    # Masked dummy table entries resolve to reserved page zero.
                    # Runtime never writes this reserved request's ring area.
                    owner.ring[:, :256].zero_()
                    owner.ring[:, -128:].zero_()
                for request in (1, 2):
                    positions = list(range(floors[request - 1], starts[request - 1]))
                    history = _values(positions, request)
                    histories[request - 1].update(zip(positions, history))
                    index = request * 256 + torch.tensor(positions, device="npu") % 256
                    for owner in owners:
                        for layer in range(2):
                            owner.ring[layer, index] = history.npu()

                for attempt, accepted in enumerate(
                    ((0, 0), (0, 0), (1, 6), (6, 1), (0, 0), (6, 6))
                ):
                    proposal = torch.cat(
                        [
                            _values(range(start, start + 6), request, attempt + 1)
                            for start, request in zip(starts, (1, 2))
                        ]
                        + [_values(range(6), 0, attempt + 1)]
                    )
                    values.copy_(proposal)
                    q.copy_((torch.randn(q.shape) * .7).bfloat16())
                    sinks.copy_(torch.randn(heads))
                    for meta in metas:
                        meta.starts.copy_(torch.tensor(starts + [0]))
                        meta.lengths.copy_(
                            torch.tensor([start + 6 for start in starts] + [6])
                        )
                        meta.verify_commit_lens.copy_(torch.tensor([*accepted, 0]))
                    visible = [
                        min(128, start + offset - floors[request] + 1)
                        for request, start in enumerate(starts)
                        for offset in range(6)
                    ]
                    window_lengths.copy_(torch.tensor(visible + [0] * 6)[:, None])
                    torch.npu.synchronize()
                    for index in range(2):
                        enqueue(index, commit=False)
                    torch.npu.synchronize()

                    # Check each visible row before testing the attention result.
                    for owner, meta in zip(owners, metas):
                        cache, table = owner.buffer(0).view(-1, 512).cpu(), meta.table.cpu()
                        for request, start in enumerate(starts):
                            current = {
                                start + offset: proposal[request * 6 + offset]
                                for offset in range(6)
                            }
                            for offset in range(6):
                                right = start + offset + 1
                                positions = list(range(max(floors[request], right - 128), right))
                                positions_tensor = torch.tensor(positions)
                                locations = (
                                    table[request, positions_tensor // 128].long() * 128
                                    + positions_tensor % 128
                                )
                                expected = torch.stack(
                                    [current.get(pos, histories[request].get(pos)) for pos in positions]
                                )
                                self.assertTrue(torch.equal(cache[locations], expected))
                    expected = check_oracle(1)
                    check_oracle(0)
                    self.assertTrue(torch.equal(outputs[0].cpu(), outputs[1].cpu()))
                    for graph in graphs:
                        graph.replay()
                    torch.npu.synchronize()
                    self.assertTrue(torch.equal(outputs[0].cpu(), outputs[1].cpu()))
                    torch.testing.assert_close(outputs[1].cpu(), expected, atol=.003, rtol=.02)
                    for value in storage:
                        self.assertTrue(bool((value[[0, -1]].cpu() == 83).all()))
                    for request, (start, count) in enumerate(zip(starts, accepted)):
                        for offset in range(count):
                            histories[request][start + offset] = proposal[request * 6 + offset]
                        starts[request] += count
                        positions = list(range(max(floors[request], starts[request] - 128), starts[request]))
                        index = (request + 1) * 256 + torch.tensor(positions, device="npu") % 256
                        expected = torch.stack([histories[request][pos] for pos in positions])
                        for owner in owners:
                            self.assertTrue(torch.equal(owner.ring[0, index].cpu(), expected))
                    self.assertEqual(captured_addresses, addresses())

        # Slot reuse runs a fresh eager prompt with floors, then resumes the
        # existing fixed-width Graph. Old-owner ring rows must stay invisible.
        start = 1048000
        prompt_values = torch.cat(
            [_values(range(start, start + 140), request, 123) for request in (1, 2)]
        ).npu()
        for owner in owners:
            owner.reset([1, 2])
            owner.ring[:, 256:768].fill_(77)
            meta = SimpleNamespace(
                batch=2, rows=280,
                starts=torch.full((2,), start, dtype=torch.int64, device="npu"),
                requests=torch.tensor([1, 2], dtype=torch.int32, device="npu"),
                lengths=torch.full((2,), start + 140, dtype=torch.int32, device="npu"),
                accepted=torch.full((2,), 140, dtype=torch.int32, device="npu"),
                table=torch.zeros((2, 8193), dtype=torch.int32, device="npu"),
                swa_slots=torch.empty(280, dtype=torch.int64, device="npu"),
            )
            plan = owner.prepare(
                meta, counts=[140, 140], floors=torch.tensor([start, start], device="npu")
            )
            self.assertFalse(plan.direct_ring)
            self.assertTrue(bool((plan.history_src.cpu() == -1).all()))
            write.scatter_bf16(prompt_values, meta.swa_slots, owner.buffer(0).squeeze(2))
            owner.commit(0, prompt_values)
            for request in (1, 2):
                positions = torch.arange(start, start + 140, device="npu")
                self.assertTrue(torch.equal(
                    owner.ring[0, request * 256 + positions % 256].cpu(),
                    prompt_values[(request - 1) * 140:request * 140].cpu(),
                ))
        for owner, meta in zip(owners, metas):
            meta.starts.copy_(torch.tensor([start + 140, start + 140, 0]))
            meta.lengths.copy_(torch.tensor([start + 146, start + 146, 6]))
            meta.verify_commit_lens.zero_()
            floor_meta = _metadata()
            floor_meta.starts.copy_(meta.starts)
            floor_meta.lengths.copy_(meta.lengths)
            plan = owner.prepare(
                floor_meta, width=6,
                floors=torch.tensor([start, start, 0], device="npu"),
            )
            self.assertFalse(plan.direct_ring)
        window_lengths.copy_(torch.tensor([128] * 12 + [0] * 6)[:, None])
        for attempt in range(3):
            values.copy_(torch.cat(
                [_values(range(start + 140, start + 146), request, attempt + 211) for request in (1, 2)]
                + [_values(range(6), 0, attempt + 211)]
            ))
            for graph in graphs:
                graph.replay()
            torch.npu.synchronize()
            self.assertTrue(torch.equal(outputs[0].cpu(), outputs[1].cpu()))
            for index, owner in enumerate(owners):
                check_oracle(index)
                positions = torch.arange(start + 12, start + 140, device="npu")
                for request in (1, 2):
                    self.assertTrue(torch.equal(
                        owner.ring[0, request * 256 + positions % 256].cpu(),
                        prompt_values[(request - 1) * 140 + 12:request * 140].cpu(),
                    ))
        self.assertEqual(captured_addresses, addresses())


if __name__ == "__main__":
    unittest.main()
