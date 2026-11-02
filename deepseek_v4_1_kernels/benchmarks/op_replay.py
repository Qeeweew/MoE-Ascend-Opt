"""Host boundaries for msprof op kernel replay; no serving runtime changes."""

import ctypes as ct
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def kernel_replay_boundaries(runtime):
    """Retire preceding work before the profiler snapshots device allocations.

    msprof op 26.1 snapshots on the ACL default stream, even for a launch on
    another Torch stream. Waiting before that snapshot prevents it from saving
    an incomplete producer result and subsequently restoring it over the result.
    This host wait is outside the measured device kernel duration.
    """
    import ascendflow.runtime.torch as backend

    class ReplayKernel(backend.TensorKernel):
        def bind(self, *args, **kwargs):
            launch = super().bind(*args, **kwargs)

            def invoke():
                stream = runtime.torch.npu.current_stream(runtime.device_index)
                runtime.call(
                    "aclrtSynchronizeStream",
                    [ct.c_void_p],
                    ct.c_void_p(stream.npu_stream),
                )
                launch()

            return invoke

    with patch.object(backend, "TensorKernel", ReplayKernel):
        yield
