"""ABI4 device qualification independent of the installed CPU extension."""

import os

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.ops.mxfp4_prefill import MXFP4PrefillOps
from deepseek_v4_1_kernels.tests.references.mxfp4_prefill import dequantize


def payload(codes, scales):
    """Only construct the documented staging format; oracle decodes E2M1."""
    rank = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11, 10, 9], dtype=torch.uint8
    )
    signed = rank[(codes & 15).long()] | (rank[(codes >> 4).long()] << 4)
    values, exponents = [], []
    n, half_k = codes.shape
    for row in range(0, n, 8):
        for col in range(0, half_k * 2, 1024):
            width = min(1024, half_k * 2 - col)
            values.append(
                signed[row : row + 8, col // 2 : (col + width) // 2].flatten()
            )
            exponents.append(
                (
                    (scales[row : row + 8, col // 32 : (col + width) // 32].short() - 1)
                    & 255
                )
                .byte()
                .flatten()
            )
    return torch.cat(values), torch.cat(exponents)


def decoder(hidden, intermediate, shards):
    code_gu = torch.randint(0, 256, (2 * intermediate, hidden // 2), dtype=torch.uint8)
    scale_gu = (
        (torch.arange(2 * intermediate * hidden // 32) % 255)
        .byte()
        .view(2 * intermediate, hidden // 32)
    )
    code_down = torch.randint(0, 256, (hidden, intermediate // 2), dtype=torch.uint8)
    scale_down = (
        (torch.arange(hidden * intermediate // 32) % 255)
        .byte()
        .view(hidden, intermediate // 32)
    )
    layout, chunks, offset = [], [], 0
    for codes, scales, destination, base, stride in [
        (code_gu, scale_gu, 0, 0, hidden)
    ] + [
        (
            code_down[:, start // 2 : (start + intermediate // shards) // 2],
            scale_down[:, start // 32 : (start + intermediate // shards) // 32],
            1,
            start,
            intermediate,
        )
        for start in range(0, intermediate, intermediate // shards)
    ]:
        values, exponents = payload(codes, scales)
        layout.append(
            [
                codes.shape[0],
                codes.shape[1] * 2,
                offset,
                offset + values.numel(),
                destination,
                base,
                stride,
            ]
        )
        chunks.extend([values, exponents])
        offset += values.numel() + exponents.numel()
    op = MXFP4PrefillOps(layout, hidden, intermediate)
    packed = torch.cat(chunks).npu()
    gu = torch.empty(2 * intermediate, hidden, dtype=torch.bfloat16, device="npu")
    down = torch.empty(hidden, intermediate, dtype=torch.bfloat16, device="npu")
    expected = [dequantize(code_gu, scale_gu), dequantize(code_down, scale_down)]
    for replay in (False, True):
        gu.fill_(float("nan"))
        down.fill_(float("nan"))
        if replay:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                op.decode(packed, gu, down)
            gu.fill_(float("nan"))
            down.fill_(float("nan"))
            graph.replay()
        else:
            op.decode(packed, gu, down)
        for actual, reference in zip((gu, down), expected):
            torch.testing.assert_close(
                actual.cpu().view(torch.int16),
                reference.view(torch.int16),
                rtol=0,
                atol=0,
            )
    print(
        "PASS ABI4 all E8M0/signed-zero/full-tail decode eager/Graph",
        hidden,
        intermediate,
        shards,
        flush=True,
    )
    return op


def routes(op, rows):
    hidden, inter, topk = op.h, op.i, 2
    source = torch.randn(rows, hidden).bfloat16()
    x = source.npu()
    order = torch.arange(rows * topk, device="npu")
    weights_cpu = torch.rand(rows, topk)
    weights = weights_cpu.npu()
    gathered = torch.empty(rows * topk, hidden, dtype=torch.bfloat16, device="npu")
    gu_cpu = torch.randn(rows * topk, 2 * inter).bfloat16()
    gu = gu_cpu.npu()
    activation = torch.empty(rows * topk, inter, dtype=torch.bfloat16, device="npu")
    output = torch.empty(rows, hidden, dtype=torch.float32, device="npu")

    def run():
        output.zero_()
        op.gather(x, order, gathered, 0)
        op.activate(gu, activation)
        op.scatter(gathered, order, weights, output, 0)

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for changed in (False, True):
        data = -source if changed else source
        x.copy_(data)
        gathered.fill_(float("nan"))
        activation.fill_(float("nan"))
        output.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            gathered.cpu(), data.repeat_interleave(topk, 0), rtol=0, atol=0
        )
        g, u = gu_cpu.float().chunk(2, -1)
        ref = (torch.nn.functional.silu(g.clamp(max=10)) * u.clamp(-10, 10)).bfloat16()
        torch.testing.assert_close(
            activation.cpu().float(), ref.float(), rtol=0.01, atol=0.005
        )
        expected = data.float() * weights_cpu.sum(-1, keepdim=True)
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-5, atol=1e-5)
    print(
        "PASS gather/SwiGLU/duplicate-slot scatter changed Graph",
        rows,
        hidden,
        inter,
        flush=True,
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    assert os.environ.get("ASCEND_DEVICE_ID") == "0"
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(1616)
    for shards in (1, 2, 4, 8):
        decoder(1280, 2304, shards)
    op = decoder(256, 384, 4)
    for rows in (1, 6, 33, 257):
        routes(op, rows)
    print("PASS MXFP4 prefill DeepJIT qualification", flush=True)


if __name__ == "__main__":
    main()
