"""V4.1 DSpark proposal, scheduling and accepted-prefix commits on 910B.

Keep SGLang's worker, proposal, acceptance, bonus and request accounting. The
target verifier publishes accepted lengths before the existing Engram history
commit; the same lengths commit the target backend's provisional C1/C2 state.
"""

from __future__ import annotations

import logging
import os
from functools import cache, wraps

import torch

logger = logging.getLogger(__name__)


def _attention_tp_init(original):
    """Retain upstream initialization, relaxing only its conservative TP gate.

    The resident 910B target and draft retain the full EP8 group. MoE-local SP
    partitions replicated attention tokens, sums expert partials once over
    EP8, then restores attention-TP copies. Uneven prefill retains the compact
    DP gather/sum path. Only vocabulary projection narrows the TP context.
    """
    import ast
    import inspect
    import textwrap

    source, first_line = inspect.getsourcelines(original)
    tree = ast.parse(textwrap.dedent("".join(source)))
    gates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Constant)
            and isinstance(child.value, str)
            and "attn_tp > 1 corrupts the" in child.value
            for child in ast.walk(node)
        )
        and any(isinstance(child, ast.Raise) for child in node.body)
    ]
    if len(gates) != 1:
        raise RuntimeError("DSpark TP gate changed; review the upstream initializer")
    gates[0].test = ast.BoolOp(
        op=ast.And(),
        values=[
            gates[0].test,
            ast.UnaryOp(
                op=ast.Not(),
                operand=ast.Call(
                    func=ast.Name(id="_dsv41_attention_tp", ctx=ast.Load()),
                    args=[ast.Name(id="self", ctx=ast.Load())],
                    keywords=[],
                ),
            ),
        ],
    )
    # The copied function lives outside the class body, so make its implicit
    # __class__ reference explicit without changing BaseSpecWorker dispatch.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "super"
            and not node.args
            and not node.keywords
        ):
            node.args = [
                ast.Name(id="DSparkWorkerV2", ctx=ast.Load()),
                ast.Name(id="self", ctx=ast.Load()),
            ]
    namespace = dict(original.__globals__, _dsv41_attention_tp=_attention_tp_enabled)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first_line - 1)
    exec(compile(tree, inspect.getfile(original), "exec"), namespace)  # noqa: S102
    return namespace[original.__name__]


def _attention_tp_enabled(worker):
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return (
        torch.device(worker.device).type == "npu"
        and worker.model_runner.model_config.hf_text_config.model_type == "deepseek_v41"
        and p.tp_size == 8
        and p.attn_dp_size == 4
        and p.attn_tp_size == 2
        and p.attn_cp_size == 1
        and p.moe_ep_size == 8
    )


@cache
def _schedule(device, stream, rows, gamma, maximum):
    from deepseek_v4_1_kernels.ops import DSparkSchedule

    operator = DSparkSchedule(device=device)
    survival = torch.empty(
        operator.workspace_shape(rows, gamma, maximum),
        device=device,
        dtype=torch.float32,
    )
    output = torch.empty(rows, device=device, dtype=torch.int32)
    return operator, survival, output


def _target_state_commit(backend, lengths, *, folded=False):
    commit = getattr(backend, "commit_after_verify", None)
    if commit is not None:
        if folded:
            commit(lengths, folded=True)
        else:
            commit(lengths.to(torch.int32).contiguous())
        return
    raise RuntimeError("910B V4.1 target backend is missing commit_after_verify")


def _install_verify_epilogue(worker):
    """Use SGLang's static epilogue and its ordinary eligibility/fallback rules."""
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        CommitInjectCtx,
        DsparkVerifyEpilogue,
    )

    if (
        not worker._hosts_draft
        or torch.device(worker.device).type != "npu"
        or not worker._verify_executor._target_is_dsv41
        or worker._verify_epilogue is not None
        or worker._verify_planner.mode_value != "static"
        or not worker._decode_graph_allowed
        or not worker._draft_is_moe
        or get_parallel().attn_dp_enabled
        or get_parallel().pp_size != 1
    ):
        return

    class VerifyEpilogue(DsparkVerifyEpilogue):
        commits_target_state = True

        def _accept(self, **kwargs):
            from moe_ascend_npu.patches.dsv41_verify import _commit_sources

            commit_lens = super()._accept(**kwargs)
            meta = worker.model_runner.attn_backend.forward_metadata
            # The upstream gate disables graph side effects for eager sampling
            # and grammar steps. Dummy requests must not commit any payload.
            commit_lens.mul_((meta.verify_requests != 0).int())
            meta.verify_commit_lens.copy_(commit_lens * self.inject_gate_buf)
            _commit_sources(meta)
            return commit_lens

    epilogue = VerifyEpilogue(
        max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
        verify_num_draft_tokens=worker.verify_num_draft_tokens,
        device=worker.device,
        tp_sync=worker._tp_sync,
        fused_argmax=True,
        simulated_correct_len=worker._simulated_correct_len,
        commit_ctx=CommitInjectCtx(
            draft_model=worker.draft_model,
            block_pos_offsets=worker._block_pos_offsets,
            resolve_pool=lambda: worker.draft_model_runner.token_to_kv_pool,
            resolve_req_to_token=lambda: (
                worker.model_runner.req_to_token_pool.req_to_token
            ),
            kv_injector=worker._kv_injector,
        ),
    )
    worker._verify_epilogue = worker._verify_executor.verify_epilogue = epilogue
    worker.model_runner.capture_tail_hooks.append(epilogue.capture_hook)
    logger.debug(
        "V4.1 DSpark: capture accept, C1/C2 commit and draft KV injection in target Graph"
    )


def apply():
    if os.environ.get("MOE_DSV41_910B") != "1":
        return
    from sglang.kernels.ops.speculative.dspark import dspark_accept
    from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
        MarkovGreedyStep,
    )
    from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
        ScheduleVerifyLensTopk,
    )
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        TargetVerifyExecutor,
    )
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

    if getattr(TargetVerifyExecutor.accept_and_finalize, "_dsv41_commits", False):
        return
    original_schedule = ScheduleVerifyLensTopk.execute
    original_accept = TargetVerifyExecutor.accept_and_finalize
    original_markov = MarkovSampleStep.execute
    original_greedy = MarkovGreedyStep.execute
    original_argmax = dspark_accept._row_argmax
    original_worker_init = _attention_tp_init(DSparkWorkerV2.__init__)

    @wraps(original_argmax)
    def row_argmax(logits, fused=False):
        # The CUDA-specialized fused reduction's medium-row path does not
        # compile on 910B. Torch-NPU handles all row counts and Graph replay.
        if logits.device.type == "npu":
            return torch.argmax(logits, dim=-1)
        return original_argmax(logits, fused=fused)

    def markov(cls, **kwargs):
        if kwargs["base_logits"].device.type == "npu":
            # Ascend's CUDA compatibility can make is_cuda true for NPU tensors.
            # Preserve upstream Philox/rounding/noise semantics using the
            # qualified Torch-NPU path, rather than dispatching to CUDA Triton.
            return cls.torch(**kwargs)
        return original_markov(**kwargs)

    def greedy(cls, **kwargs):
        if kwargs["base_logits"].device.type == "npu":
            return cls.torch(**kwargs)
        return original_greedy(**kwargs)

    def schedule(cls, *, confidence, budget, cfg):
        if confidence.device.type != "npu":
            return original_schedule(confidence=confidence, budget=budget, cfg=cfg)
        rows, gamma = confidence.shape
        maximum = cfg.resolved_max_verify_len()
        op, survival, output = _schedule(
            str(confidence.device),
            int(torch.npu.current_stream(confidence.device).npu_stream),
            rows,
            gamma,
            maximum,
        )
        return op(
            confidence.float().contiguous(),
            int(budget),
            min_verify_len=cfg.min_verify_len,
            max_verify_len=maximum,
            survival_eps=cfg.survival_eps,
            survival=survival,
            out=output,
        )

    @wraps(original_accept)
    def accept(self, *args, **kwargs):
        result = original_accept(self, *args, **kwargs)
        if self._target_is_dsv41 and result.commit_lens.device.type == "npu":
            # Includes the verified anchor and accepted draft prefix (1..6),
            # excludes the sampled bonus. SGLang commits Engram history using
            # exactly this tensor immediately after this method returns.
            _target_state_commit(
                self.model_runner.attn_backend,
                result.commit_lens,
                folded=kwargs.get("folded_accept", False)
                and getattr(self.verify_epilogue, "commits_target_state", False),
            )
        return result

    @wraps(original_worker_init)
    def worker_init(self, *args, **kwargs):
        original_worker_init(self, *args, **kwargs)
        _install_verify_epilogue(self)

    accept._dsv41_commits = True
    dspark_accept._row_argmax = row_argmax
    MarkovSampleStep.execute = classmethod(markov)
    MarkovGreedyStep.execute = classmethod(greedy)
    ScheduleVerifyLensTopk.execute = classmethod(schedule)
    TargetVerifyExecutor.accept_and_finalize = accept
    DSparkWorkerV2.__init__ = worker_init
    logger.debug(
        "V4.1 DSpark: Torch-NPU sampling/argmax, native budget scheduling and target-state commit"
    )
