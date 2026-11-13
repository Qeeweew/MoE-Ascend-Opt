"""Drive expert-cache maintenance immediately before NPU graph replay."""

import logging

logger = logging.getLogger(__name__)


def apply():
    try:
        from sglang.srt.model_executor.runner import DecodeCudaGraphRunner as CudaGraphRunner
    except ImportError:
        from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

    def drive_cache(runner, forward_batch):
        server_args = runner.model_runner.server_args
        if getattr(server_args, "enable_moe_expert_cache", False):
            from moe_ascend_npu.cache import get_expert_cache_manager

            width = getattr(runner, "captured_req_width", None)
            if width is None:
                width = runner.num_tokens_per_bs
            valid_tokens = int(forward_batch.batch_size) * int(width)
            get_expert_cache_manager().before_replay(valid_tokens)

    boundary = "replay" if hasattr(CudaGraphRunner, "replay") else "execute"
    original_replay = getattr(CudaGraphRunner, boundary)

    def replay(self, forward_batch, *args, **kwargs):
        drive_cache(self, forward_batch)
        return original_replay(self, forward_batch, *args, **kwargs)

    setattr(CudaGraphRunner, boundary, replay)

    # Ascend overrides replay rather than delegating to CudaGraphRunner, so it
    # needs its own wrapper.  This import is still an upstream read-only class;
    # only the method object is monkey patched in this package.
    from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
        NPUGraphRunner,
    )

    original_npu_replay = getattr(NPUGraphRunner, boundary)

    def npu_replay(self, forward_batch, *args, **kwargs):
        drive_cache(self, forward_batch)
        return original_npu_replay(self, forward_batch, *args, **kwargs)

    setattr(NPUGraphRunner, boundary, npu_replay)
    logger.debug("CUDA/NPU graph replay: installed expert-cache step hooks")
