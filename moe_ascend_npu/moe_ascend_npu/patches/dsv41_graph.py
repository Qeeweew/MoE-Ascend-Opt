"""Refresh V4.1 DSpark's graph-resident batch inputs before each replay.

DSpark marks target batches as preplanned. The upstream NPU runner treats
every non-DFlash preplanned batch as having already populated its static
buffers, and only copies input IDs and positions. Our standalone attention
backend also needs current request IDs, lengths and cache locations. Reuse
the complete upstream load_batch path, including its padding policies and
replay metadata view, rather than maintain another partial buffer copier.
"""

from __future__ import annotations

import logging
import os
from functools import wraps

logger = logging.getLogger(__name__)


def apply():
    if os.environ.get("MOE_DSV41_910B") != "1":
        return
    # Host-free verify can return while target still reads request/cache state.
    # Use the upstream device-stream WAR fence before scheduler-side release or
    # mutation, including direct launches that do not use our startup script.
    os.environ["SGLANG_ENABLE_WAR_BARRIER"] = "1"
    from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
        NPUGraphRunner,
    )
    if getattr(NPUGraphRunner.execute, "_dsv41_dspark_refresh", False):
        return

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang.srt.model_executor.runner import decode_cuda_graph_runner
    from moe_ascend_npu.patches.dsv41_moe_sp import topology_enabled

    original_sizes = decode_cuda_graph_runner.get_batch_sizes_to_capture

    @wraps(original_sizes)
    def capture_sizes(model_runner, captured_req_width=1, *, gathered_buffer_required=None):
        # This resident path pads only the MoE collectives, preserving odd
        # attention rows. Other backends still require the upstream alignment.
        if (
            os.environ.get("MOE_DSV41_NPU_EXPERTS") == "1"
            and model_runner.model_config.hf_config.model_type == "deepseek_v41"
            and model_runner.spec_algorithm.is_dspark()
            and topology_enabled(get_parallel())
            and not get_exec().overlap.enable_two_batch_overlap
        ):
            gathered_buffer_required = False
        return original_sizes(
            model_runner, captured_req_width,
            gathered_buffer_required=gathered_buffer_required,
        )

    decode_cuda_graph_runner.get_batch_sizes_to_capture = capture_sizes

    def refresh_counts(forward_batch, runner):
        if (os.environ.get("MOE_DSV41_NPU_EXPERTS") == "1"
                and getattr(runner.model_config.hf_config, "model_type", None) == "deepseek_v41"
                and get_parallel().attn_dp_size > 1):
            from moe_ascend_npu.patches.dsv41_npu_moe import live_dp_counts

            source = forward_batch.global_num_tokens_gpu
            if source is None:
                raise ValueError("resident attention DP requires device real-row counts")
            live_dp_counts(source.device, get_parallel().attn_dp_size).copy_(source)

    original_sync = ForwardBatch.prepare_mlp_sync_batch

    @wraps(original_sync)
    def sync_batch(self, model_runner):
        # Preserve real counts before MAX_LEN preparation overwrites the
        # forward batch's collective geometry with padded counts.
        refresh_counts(self, model_runner)
        return original_sync(self, model_runner)

    ForwardBatch.prepare_mlp_sync_batch = sync_batch
    original = NPUGraphRunner.execute

    @wraps(original)
    def execute(self, forward_batch, pp_proxy_tensors=None):
        runner = self.model_runner
        hf_config = runner.model_config.hf_config
        refresh_counts(forward_batch, runner)
        if not (
            getattr(hf_config, "model_type", None) == "deepseek_v41"
            and runner.spec_algorithm.is_dspark()
            and forward_batch.forward_metadata_ready
        ):
            return original(self, forward_batch, pp_proxy_tensors)

        # Both NPUGraphRunner.execute and its base load_batch consult this
        # marker. Keep it false across both calls; preserve the caller's plan
        # record even if loading or replay raises. This uses load_batch's
        # complete build_replay_fb_view call (including global_num_tokens_cpu)
        # and does not enter the upstream DFlash-only replay branch.
        forward_batch.forward_metadata_ready = False
        try:
            return original(self, forward_batch, pp_proxy_tensors)
        finally:
            forward_batch.forward_metadata_ready = True

    execute._dsv41_dspark_refresh = True
    NPUGraphRunner.execute = execute
    logger.debug("V4.1 DSpark: refresh complete NPU Graph batch buffers on replay")
