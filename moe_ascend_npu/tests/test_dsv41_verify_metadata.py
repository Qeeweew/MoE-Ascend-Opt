"""Verify page ownership, private-window addressing and changing Graph inputs."""

import os
import unittest
from types import SimpleNamespace

import torch

from moe_ascend_npu.patches.dsv41_verify import _metadata_in_graph
from moe_ascend_npu.patches.dsv41_window import BF16RequestWindow


def fixture(batch, capacity, device, private):
    pages = capacity // 128
    columns = torch.arange(pages, dtype=torch.int64)
    # Nonmonotonic physical pages ensure logical and physical coordinates
    # cannot accidentally substitute for one another.
    page_ids = torch.stack([
        torch.zeros(pages, dtype=torch.int64),
        *[((columns * 13 + req * 17) % (pages * 2) + 1)
          for req in range(1, batch + 1)],
    ])
    token_table = torch.zeros((batch + 1, capacity), dtype=torch.int32, device=device)
    token_table[:, ::128] = (page_ids * 128).to(device=device, dtype=torch.int32)
    meta = SimpleNamespace(batch=batch, rows=batch * 6, verify_width=6)
    shapes = dict(
        cu=((batch + 1,), torch.int32), lengths=((batch,), torch.int32),
        requests=((batch,), torch.int32), accepted=((batch,), torch.int32),
        starts=((batch,), torch.int64), verify_requests=((batch,), torch.int64),
        table=((batch, pages), torch.int32),
        compressed_table=((batch, pages), torch.int32),
        swa_slots=((batch * 6,), torch.int64),
        full_slots=((batch * 6,), torch.int64),
        verify_token_mask=((batch * 6,), torch.bool),
    )
    for name, (shape, dtype) in shapes.items():
        setattr(meta, name, torch.empty(shape, dtype=dtype, device=device))
    meta.cmp_lengths = {r: torch.empty(batch, dtype=torch.int32, device=device)
                        for r in (1, 2)}
    meta.residual = {r: torch.empty(batch, dtype=torch.int32, device=device)
                     for r in (1, 2)}

    def translate(locations):
        if private:
            raise AssertionError("private target must not read the paged-SWA mapping")
        return (locations // 128 * 3 + 7) * 128 + locations % 128

    window = None
    if private:
        # Exercise the real window metadata builder without allocating KV or
        # launching its separate movement operators.
        window = BF16RequestWindow.__new__(BF16RequestWindow)
        window.device = device
        window.page_size, window.capacity, window.num_slots = 128, 256, batch + 1
        window.workspace = SimpleNamespace(size=(1 + batch * 3) * 128)
        window.ring = torch.empty((3, 0, 512), dtype=torch.bfloat16, device=device)
    backend = SimpleNamespace(
        forward_metadata=meta, device=device, request_window=window,
        page_columns=torch.arange(0, capacity, 128, device=device),
        req_pool=SimpleNamespace(req_to_token=token_table),
        pool=SimpleNamespace(num_req_slots=batch + 1,
                             translate_loc_from_full_to_swa=translate),
    )
    return backend, page_ids


def update(backend, turn):
    meta = backend.forward_metadata
    batch, capacity = meta.batch, backend.req_pool.req_to_token.shape[1]
    requests = torch.arange(1, batch + 1, dtype=torch.int64).roll(turn)
    if batch > 1:
        requests[-1] = 0
    boundaries = [0, 1, 127, 128, 129, 255, 16384, capacity - 6]
    starts = torch.tensor([min(boundaries[(i + turn) % len(boundaries)], capacity - 6)
                           for i in range(batch)], dtype=torch.int64)
    slots = (torch.arange(batch * 6, dtype=torch.int64) + 128 + turn * 128)
    meta.verify_requests.copy_(requests)
    meta.starts.copy_(starts)
    meta.full_slots.copy_(slots)
    return requests, starts, slots


def check(test, backend, page_ids, inputs):
    meta = backend.forward_metadata
    requests, starts, slots = inputs
    live = requests != 0
    prefix = starts * live
    torch.testing.assert_close(meta.compressed_table.cpu(), page_ids[requests].int())
    torch.testing.assert_close(meta.lengths.cpu(), (prefix + 6).int())
    torch.testing.assert_close(meta.cu.cpu(), torch.arange(meta.batch + 1).int() * 6)
    torch.testing.assert_close(meta.verify_token_mask.cpu(), live.repeat_interleave(6))
    for ratio in (1, 2):
        torch.testing.assert_close(meta.cmp_lengths[ratio].cpu(), ((prefix + 6) // ratio).int())
        torch.testing.assert_close(meta.residual[ratio].cpu(), ((prefix + 6) % ratio).int())
    if backend.request_window is None:
        torch.testing.assert_close(meta.table.cpu(), (page_ids[requests] * 3 + 7).int())
        torch.testing.assert_close(meta.swa_slots.cpu(), (slots // 128 * 3 + 7) * 128 + slots % 128)
        return
    table, query_slots = meta.table.cpu(), meta.swa_slots.cpu().view(-1, 6)
    for i in range(meta.batch):
        # Each request owns three workspace pages, beginning after pad page 0.
        first = max(int(prefix[i]) - 128, 0) // 128 * 128
        base = (1 + i * 3) * 128
        for position in range(max(int(prefix[i]) - 128, 0), int(prefix[i]) + 6):
            actual = int(table[i, position // 128]) * 128 + position % 128
            test.assertEqual(actual, base + position - first)
        expected = (base + int(prefix[i]) - first + torch.arange(6)
                    if live[i] else torch.full((6,), -1))
        torch.testing.assert_close(query_slots[i], expected)


class VerifyMetadataTests(unittest.TestCase):
    def test_cpu_pages_windows_and_paged_fallback(self):
        for capacity in (512, 16384, 1048576):
            for batch in (1, 8, 17):
                for private in (False, True):
                    with self.subTest(capacity=capacity, batch=batch, private=private):
                        backend, pages = fixture(batch, capacity, torch.device("cpu"), private)
                        for turn in range(3):
                            inputs = update(backend, turn)
                            _metadata_in_graph(backend, None)
                            check(self, backend, pages, inputs)

    @unittest.skipUnless(os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires mapped NPU")
    def test_npu_graph_changing_requests_and_prefix(self):
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
        for private in (False, True):
            backend, pages = fixture(8, 1048576, torch.device("npu:0"), private)
            update(backend, 0)
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                _metadata_in_graph(backend, None)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                _metadata_in_graph(backend, None)
            pointers = {name: getattr(backend.forward_metadata, name).data_ptr()
                        for name in ("table", "compressed_table", "swa_slots", "requests")}
            for turn in range(9):
                inputs = update(backend, turn)
                graph.replay()
                torch.npu.synchronize()
                check(self, backend, pages, inputs)
                self.assertEqual(pointers, {name: getattr(backend.forward_metadata, name).data_ptr()
                                            for name in pointers})


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
