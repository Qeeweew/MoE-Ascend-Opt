"""Project-owned QLI with explicit score/optional-merge task accounting."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch
    import inspect
    from deepseek_v4_1_kernels.ops.qli import QLIPlan
    from deepseek_v4_1_kernels.tests.support.qli_fixtures import make_case
    from deepseek_v4_1_kernels.tests.references.qli import compare, oracle

    counts, lengths = case["row_counts"], case["lengths"]
    if not counts or sum(counts) < 1:
        raise ValueError("positive QLI query work required")
    selected = []
    offset = 0
    for count in counts:
        if count:
            selected.extend((offset, offset + count // 2, offset + count - 1))
        offset += count
    selected = sorted(set(selected))
    ratio, mode = case.get("ratio", 1), case.get("mode", "off")
    residual = case.get("residual", [0] * len(counts))
    head = "heads" not in inspect.signature(QLIPlan).parameters

    def plan_factory(*args, **kwargs):
        if head:
            if (kwargs.pop("heads"), kwargs.pop("depth"), kwargs.pop("topk")) != (32, 128, 512):
                raise ValueError("HEAD QLI supports only H32/D128/top512")
        return QLIPlan(*args, **kwargs)

    plan, inputs, candidates = make_case(
        counts, lengths, ratio=ratio, residual=residual, mode=mode,
        heads=case["heads"], depth=case["depth"], topk=case.get("topk", 512),
        reference_rows=selected, page_size=case.get("page_rows", 128),
        cores=case.get("cores"), seed=torch.initial_seed(),
        candidate_blocks=case.get("candidate_blocks", 23),
        plan_factory=plan_factory,
    )
    cpu = [value.cpu() for value in inputs]
    cu = [0]
    for count in counts:
        cu.append(cu[-1] + count)
    scores, valid, expected_candidates = oracle(
        *cpu, plan.pages.cpu(), cu, lengths, residual, ratio, mode,
        None if candidates is None else candidates.cpu(), row_indices=selected,
    )

    def invoke():
        plan.run(*inputs, candidates=candidates)

    def validate():
        compare(plan.indices[selected], scores, valid)
        if mode == "source":
            actual = plan.candidate_out.cpu()
            for index, row in enumerate(selected):
                count = min(actual.shape[1], (valid[index] + 7) // 8)
                if set(actual[row, :count].tolist()) != set(expected_candidates[index, :count].tolist()):
                    raise AssertionError("QLI candidate set differs from independent reference")
                if not bool((actual[row, count:] == -1).all()):
                    raise AssertionError("QLI candidate padding was not written")

    tasks = [Task("*dsv41_qli_kernel*" if head else "*qli_score*", "MIX_AIC")]
    if not head and plan.key_splits > 1:
        tasks.append(Task("*qli_rank_merge*"))
    buffers = (*inputs, plan.indices, plan.workspace, plan.cu_q, plan.lengths,
               plan.residual, plan.pages, plan.candidate_out, candidates)
    return Workload(
        (Variant("native", (Stage("indexer", invoke, tuple(tasks)),), validate,
                 tuple(value for value in buffers if value is not None)),),
        ledger=dict(independent_reference_rows=selected,
                    precision="INT8 QK, FP16 ReLU/head weighting boundary, FP32 scores"),
    )
