"""Drive expert-cache maintenance immediately before NPU graph replay."""

from sglang.srt.utils import logger


def apply():
    from moe_ascend_npu.patches.execution_context import install_model_forward_phase
    install_model_forward_phase()

    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

    def drive_cache(runner, forward_batch):
        server_args = runner.model_runner.server_args
        if getattr(server_args, "enable_moe_expert_cache", False):
            from moe_ascend_npu.cache import get_expert_cache_manager

            valid_tokens = int(forward_batch.batch_size) * int(runner.num_tokens_per_bs)
            manager = get_expert_cache_manager()
            manager._revision_from_graph = True
            try:
                manager.before_replay(valid_tokens)
            finally:
                manager._revision_from_graph = False

    # Revision audit observes capture calls, including future recaptures.
    import os
    audit_path = os.environ.get("AKMOE_CAPTURE_AUDIT_PATH")
    if audit_path:
        import json
        import time
        original_capture = CudaGraphRunner.capture
        def audited_capture(self, *args, **kwargs):
            with open(audit_path, "a") as stream:
                stream.write(json.dumps({"event":"capture", "time":time.time(),
                                         "pid":os.getpid()}) + "\n")
            result = original_capture(self, *args, **kwargs)
            import torch
            from pathlib import Path
            fields = {}
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, value, unit = line.split()
                    fields[key.rstrip(":") + "_bytes"] = int(value) * 1024
            with open(audit_path, "a") as stream:
                stream.write(json.dumps({"event":"capture_end", "time":time.time(),
                    "pid":os.getpid(), "allocated_bytes":torch.npu.memory_allocated(),
                    "peak_allocated_bytes":torch.npu.max_memory_allocated(), **fields}) + "\n")
            return result
        CudaGraphRunner.capture = audited_capture

    original_replay = CudaGraphRunner.replay

    def replay(self, forward_batch, *args, **kwargs):
        drive_cache(self, forward_batch)
        return original_replay(self, forward_batch, *args, **kwargs)

    CudaGraphRunner.replay = replay

    # Ascend overrides replay rather than delegating to CudaGraphRunner, so it
    # needs its own wrapper.  This import is still an upstream read-only class;
    # only the method object is monkey patched in this package.
    from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
        NPUGraphRunner,
    )

    original_npu_replay = NPUGraphRunner.replay

    def npu_replay(self, forward_batch, *args, **kwargs):
        drive_cache(self, forward_batch)
        return original_npu_replay(self, forward_batch, *args, **kwargs)

    NPUGraphRunner.replay = npu_replay
    logger.info("CUDA/NPU graph replay: installed expert-cache step hooks")
