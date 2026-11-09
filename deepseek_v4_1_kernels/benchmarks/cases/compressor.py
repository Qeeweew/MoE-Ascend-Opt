"""Projected compressor prepare/commit with explicit state restoration."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch
    import inspect
    from deepseek_v4_1_kernels.ops.compressor import CompressorState, ProjectedCompressor
    from deepseek_v4_1_kernels.tests.references.compressor import oracle_prepare, oracle_commit

    counts, width, ratio = case["counts"], case["width"], case["ratio"]
    if not counts or any(count < 0 for count in counts) or not sum(counts):
        raise ValueError("positive compressor work required")
    rows, batch = sum(counts), len(counts)
    kv_cpu = torch.randn(rows, width).to(torch.bfloat16 if ratio == 1 else torch.float32)
    scores_cpu = None if ratio == 1 else torch.randn(rows, width)
    gamma_cpu = torch.randn(width)
    cu_cpu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
    requests_cpu = torch.arange(batch, dtype=torch.int32)
    accepted_cpu = torch.tensor(counts, dtype=torch.int32)
    kv, gamma, cu, requests, accepted = [v.npu() for v in (kv_cpu, gamma_cpu, cu_cpu, requests_cpu, accepted_cpu)]
    scores = None if scores_cpu is None else scores_cpu.npu()
    if "width" in inspect.signature(CompressorState.allocate).parameters:
        state = CompressorState.allocate(batch, width=width)
    else:
        if width != 512:
            raise ValueError("HEAD compressor supports width 512")
        state = CompressorState.allocate(batch)
    initial_pending, initial_lengths = state.pending.clone(), state.committed_lengths.clone()
    pending_cpu, lengths_cpu = initial_pending.cpu(), initial_lengths.cpu()
    operator = ProjectedCompressor(ratio, gamma, state)
    provisional = operator.prepare(kv, scores, cu, requests)
    commit_outputs = operator.commit(provisional, accepted)
    expected_prepare = oracle_prepare(ratio, kv_cpu, scores_cpu, gamma_cpu,
                                      pending_cpu, lengths_cpu, cu_cpu, requests_cpu)
    expected_commit = oracle_commit(ratio, kv_cpu, scores_cpu, pending_cpu, lengths_cpu,
                                    cu_cpu, requests_cpu, expected_prepare[-1], accepted_cpu)

    def restore():
        state.pending.copy_(initial_pending)
        state.committed_lengths.copy_(initial_lengths)

    def prepare():
        operator.prepare(kv, scores, cu, requests, out=provisional.latent, pooled=provisional.pooled,
                         positions=provisional.positions, rope_positions=provisional.rope_positions,
                         starts=provisional.starts)

    def commit():
        operator.commit(provisional, accepted, positions=commit_outputs[0],
                        rope_positions=commit_outputs[1], status=commit_outputs[2])

    def validate():
        actual = (provisional.latent, provisional.pooled, provisional.positions,
                  provisional.rope_positions, provisional.starts)
        for value, expected in zip(actual, expected_prepare):
            torch.testing.assert_close(value.cpu(), expected, rtol=0.015, atol=0.01)
        actual = (state.pending, state.committed_lengths, *commit_outputs)
        for value, expected in zip(actual, expected_commit):
            torch.testing.assert_close(value.cpu(), expected, rtol=0, atol=0)

    stages = (Stage("prepare", prepare, (Task("*compressor_prepare_kernel*"),)),
              Stage("commit", commit, (Task("*compressor_commit_kernel*"),)))
    buffers = (kv, scores, gamma, cu, requests, accepted, initial_pending, initial_lengths,
               state.pending, state.committed_lengths, provisional.latent, provisional.pooled,
               provisional.positions, provisional.rope_positions, provisional.starts, *commit_outputs)
    return Workload((Variant("native", stages, validate,
                             tuple(value for value in buffers if value is not None), restore),))
