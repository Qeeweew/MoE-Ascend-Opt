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

    class ReplayLaunch(backend.KernelLaunch):
        def bind(self, *tensors):
            launch = super().bind(*tensors)

            def invoke():
                runtime.call("aclrtSynchronizeStream", [ct.c_void_p], self.stream)
                launch()

            return invoke

    with patch.object(backend, "KernelLaunch", ReplayLaunch):
        yield
