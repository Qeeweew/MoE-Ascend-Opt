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

    original = NPUGraphRunner.execute
    if getattr(original, "_dsv41_dspark_refresh", False):
        return

    @wraps(original)
    def execute(self, forward_batch, pp_proxy_tensors=None):
        runner = self.model_runner
        hf_config = runner.model_config.hf_config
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
    logger.info("V4.1 DSpark: refresh complete NPU Graph batch buffers on replay")
