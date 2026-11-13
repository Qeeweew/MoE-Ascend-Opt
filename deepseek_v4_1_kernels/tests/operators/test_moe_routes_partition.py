"""Independent EP partition, untouched tails/canaries and changing Graph routes."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical):
        raise ValueError("explicit physical NPU binding required")
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.moe_routes import MoERoutes
    from deepseek_v4_1_kernels.ops.router import GroupedRouting

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(48173)
    operator = MoERoutes()
    records = []
    preparations = []
    for rows in (0, 1, 6, 43, 48, 1024, 4096, 32768):
        for local_experts in (48, 96, 192):
            slots, experts, topk = rows * 6, 384, 6
            routing = GroupedRouting(
                torch.empty((rows, topk), dtype=torch.int32, device="npu"),
                torch.ones((rows, topk), device="npu") / topk,
                torch.empty(experts, dtype=torch.int32, device="npu"),
                torch.empty(experts + 1, dtype=torch.int64, device="npu"),
                torch.empty(slots, dtype=torch.int64, device="npu"),
                torch.empty(4 * (experts + 1), dtype=torch.int64, device="npu"),
            )
            storages = []
            guard, sentinel = 32, -918273

            def guarded(shape, dtype):
                count = 1
                for extent in shape:
                    count *= extent
                storage = torch.full(
                    (count + 2 * guard,), sentinel, dtype=dtype, device="npu"
                )
                storages.append(storage)
                return storage[guard:-guard].view(shape)

            out = GroupedRouting(
                guarded((rows, topk), torch.int32),
                routing.weights,
                guarded((local_experts,), torch.int32),
                guarded((local_experts + 1,), torch.int64),
                guarded((slots,), torch.int64),
                guarded((4 * (local_experts + 1),), torch.int64),
            )
            addresses = [tensor.data_ptr() for tensor in (*routing, *out)]
            for first in (0, experts - local_experts):
                started = time.perf_counter()
                invoke = operator.bind_partition(routing, first, local_experts, out=out)
                if rows == 0 and first == 0:
                    first_prepare = time.perf_counter() - started
                    started = time.perf_counter()
                    operator.bind_partition(routing, first, local_experts, out=out)
                    preparations.append(
                        dict(
                            local_experts=local_experts,
                            first_prepare_seconds=first_prepare,
                            warm_prepare_seconds=time.perf_counter() - started,
                        )
                    )
                # Initialize all source fields before warmup; expected values
                # are built only from CPU IDs, independently of the device op.
                routing.ids.fill_(-1)
                routing.offsets.zero_()
                invoke()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    invoke()
                for mode in ("uniform", "owned", "outside", "holes", "empty"):
                    ids = torch.randint(
                        experts, (rows, topk), generator=rng, dtype=torch.int32
                    )
                    if mode == "owned":
                        ids.remainder_(local_experts).add_(first)
                    elif mode == "outside":
                        ids.fill_(experts - 1 if first == 0 else 0)
                    elif mode == "holes":
                        ids[::2] = -1
                        # The last valid expert exercises the exclusive upper bound.
                        if rows:
                            ids[-1, :3] = torch.tensor(
                                [first, first + local_experts - 1, -1]
                            )
                    elif mode == "empty":
                        ids.fill_(-1)
                    flat = ids.flatten()
                    valid_slots = torch.where(flat >= 0)[0]
                    order = valid_slots[torch.argsort(flat[valid_slots], stable=True)]
                    counts = torch.bincount(
                        flat[valid_slots].long(), minlength=experts
                    ).int()
                    offsets = torch.cat(
                        (torch.zeros(1, dtype=torch.int64), counts.cumsum(0))
                    )
                    routing.ids.copy_(ids)
                    routing.counts.copy_(counts)
                    routing.offsets.copy_(offsets)
                    routing.order.fill_(-1)
                    routing.order[: order.numel()].copy_(order)
                    expected_offsets = (
                        offsets[first : first + local_experts + 1] - offsets[first]
                    )
                    local_counts = counts[first : first + local_experts]
                    active = torch.where(local_counts > 0)[0]
                    total = int(expected_offsets[-1])
                    metadata = [active.numel(), total, 0, 1]
                    for expert in active.tolist():
                        metadata.extend(
                            (
                                expert,
                                int(expected_offsets[expert]),
                                int(local_counts[expert]),
                                0,
                            )
                        )
                    expected_ids = torch.where(
                        (ids >= first) & (ids < first + local_experts), ids - first, -1
                    )
                    expected_order = order[
                        int(offsets[first]) : int(offsets[first + local_experts])
                    ]
                    for execute in (invoke, graph.replay):
                        for storage in storages:
                            storage.fill_(sentinel)
                        execute()
                        torch.npu.synchronize()
                        for actual, expected in (
                            (out.ids, expected_ids),
                            (out.counts, local_counts),
                            (out.offsets, expected_offsets),
                            (out.order[:total], expected_order),
                            (out.metadata[: len(metadata)], torch.tensor(metadata)),
                        ):
                            torch.testing.assert_close(
                                actual.cpu(), expected, rtol=0, atol=0
                            )
                        assert bool((out.order[total:] == sentinel).all())
                        assert bool((out.metadata[len(metadata) :] == sentinel).all())
                        for storage in storages:
                            assert bool((storage[:guard] == sentinel).all())
                            assert bool((storage[-guard:] == sentinel).all())
                        assert addresses == [
                            tensor.data_ptr() for tensor in (*routing, *out)
                        ]
                    records.append(
                        dict(
                            rows=rows,
                            local_experts=local_experts,
                            first=first,
                            mode=mode,
                        )
                    )
                del graph
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(
            dict(
                status="passed",
                cases=records,
                checks=len(records) * 2,
                preparations=preparations,
            ),
            output,
            indent=2,
        )
        output.write("\n")
    print(
        f"PASS {len(records) * 2} eager/changed-route Graph partition checks",
        flush=True,
    )


if __name__ == "__main__":
    main()
