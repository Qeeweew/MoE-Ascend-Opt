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


def _target_state_commit(backend, lengths):
    commit = getattr(backend, "commit_after_verify", None)
    if commit is not None:
        commit(lengths.to(torch.int32).contiguous())
        return
    raise RuntimeError("910B V4.1 target backend is missing commit_after_verify")


def apply():
    if os.environ.get("MOE_DSV41_910B") != "1":
        return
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

    if getattr(TargetVerifyExecutor.accept_and_finalize, "_dsv41_commits", False):
        return
    original_schedule = ScheduleVerifyLensTopk.execute
    original_accept = TargetVerifyExecutor.accept_and_finalize
    original_markov = MarkovSampleStep.execute
    original_greedy = MarkovGreedyStep.execute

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
            _target_state_commit(self.model_runner.attn_backend, result.commit_lens)
        return result

    accept._dsv41_commits = True
    MarkovSampleStep.execute = classmethod(markov)
    MarkovGreedyStep.execute = classmethod(greedy)
    ScheduleVerifyLensTopk.execute = classmethod(schedule)
    TargetVerifyExecutor.accept_and_finalize = accept
    logger.info(
        "V4.1 DSpark: Torch-NPU Markov sampling, native budget scheduling and target-state commit"
    )
