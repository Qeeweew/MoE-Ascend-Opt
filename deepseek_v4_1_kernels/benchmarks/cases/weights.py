"""MXFP4 startup repack checked by decoding the documented destination format."""

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import numpy as np
    import torch
    from functools import partial
    from deepseek_v4_1_kernels.tests.references.quant_packing import pack_experts
    from deepseek_v4_1_kernels.ops.mxfp4_weight import MXFP4WeightPacker
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import weight

    k, n, panel_k, block_n = case["k"], case["n"], case["panel_k"], case["block_n"]
    compact = case.get("compact", True)
    experts = case.get("experts", 1)
    if type(experts) is not int or experts < 1:
        raise ValueError("positive resident expert count required")
    codes_cpu = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scales_cpu = torch.randint(104, 144, (n, k // 32), dtype=torch.uint8)
    # Every expert has separate physical storage. Reusing the same values keeps
    # the independent reference bounded; it does not alias the NPU bank.
    codes = codes_cpu.npu().unsqueeze(0).expand(experts, -1, -1).contiguous()
    scales = scales_cpu.npu().unsqueeze(0).expand(experts, -1, -1).contiguous()
    packed = torch.empty(experts, k * n // 8, dtype=torch.int32, device="npu")
    scale_out = torch.empty(experts, k * n // 32, dtype=torch.uint8 if compact else torch.float16, device="npu")
    operator = MXFP4WeightPacker(k, n, panel_k=panel_k, block_n=block_n, compact_scales=compact)
    expected = weight(codes_cpu.numpy(), scales_cpu.numpy(), k)
    expected_packed, expected_scale = pack_experts(
        [(codes_cpu.numpy(), scales_cpu.numpy())], k=k, n=n, count=1,
        panel_k=panel_k, block_n=block_n, compact_scales=compact,
    )

    def validate():
        # The destination is panel-major KxN signed ranks, not checkpoint NxK E2M1.
        actual_packed = packed.cpu().numpy()
        actual_scales = scale_out.cpu().numpy()
        np.testing.assert_array_equal(actual_packed, np.broadcast_to(expected_packed, actual_packed.shape))
        np.testing.assert_array_equal(actual_scales, np.broadcast_to(expected_scale, actual_scales.shape))
        raw = actual_packed[0].view(np.uint8).reshape(k // panel_k, n // block_n, panel_k, block_n // 2)
        ranks = np.stack((raw & 15, raw >> 4), axis=-1).reshape(k // panel_k, n // block_n, panel_k, block_n)
        signed = ranks.astype(np.int16)
        signed[signed >= 8] -= 16
        magnitude = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.float64)[np.abs(signed)]
        magnitude = np.copysign(magnitude, signed)
        stored = actual_scales[0].reshape(k // panel_k, n // block_n, panel_k // 32, block_n)
        if compact:
            stored = (stored.reshape(*stored.shape[:-1], block_n // 32, 16, 2)
                      .swapaxes(-1, -2).reshape(stored.shape).copy())
            stored = (stored.astype(np.uint16) << 8).view(np.float16).astype(np.float64)
            stored = np.where(stored < 0, stored * -(2.0**-10), stored)
        decoded = (magnitude * np.repeat(stored.astype(np.float64), 32, axis=2))
        decoded = decoded.transpose(1, 3, 0, 2).reshape(n, k).astype(np.float16)
        np.testing.assert_array_equal(decoded, expected)

    calls = tuple(partial(operator, codes[index], scales[index],
                          packed=packed[index], s2=scale_out[index])
                  for index in range(experts))

    def invoke():
        for call in calls:
            call()

    tasks = (Task("*mxfp4_pack*"),) * experts
    return Workload((Variant("native", (Stage("pack", invoke, tasks),), validate,
                             (codes, scales, packed, scale_out, operator.tables)),),
                    ledger=dict(experts=experts, per_expert_codes_bytes=k*n//2,
                                per_expert_scale_bytes=k*n//32,
                                logical_payload_bytes=experts*(k*n + (2 if compact else 3)*k*n//32),
                                scope="one kernel per expert; device-resident input/output bank; host staging and H2D excluded",
                                reference="E2M1 formula after independent destination decode"))
