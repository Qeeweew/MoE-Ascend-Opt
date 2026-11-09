"""CPU simulation checks capture boundaries, state restoration and buffer ownership."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from deepseek_v4_1_kernels.benchmarks import capture
from deepseek_v4_1_kernels.benchmarks.workload import Stage, Task, Variant, Workload


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(task=0, validations=0, restores=0, pointer=123)

    class Cursor:
        stream_id = 7

        def __init__(self, stream):
            pass

        def read(self):
            return state.task

    monkeypatch.setattr(capture, "TaskCursor", Cursor)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        npu=SimpleNamespace(stream=lambda stream: nullcontext())))
    return state


def workload(state, *, submit=True):
    def restore():
        state.restores += 1
        state.task += 1  # Restore kernels must stay outside recorded boundaries.

    def invoke():
        state.task += int(submit)

    def validate():
        state.validations += 1

    buffer = SimpleNamespace(data_ptr=lambda: state.pointer)
    stage = Stage("compute", invoke, (Task("kernel"),))
    return Workload((Variant("native", (stage,), validate, (buffer,), restore),))


def test_capture_excludes_restoration_and_preserves_configured_sample_count(runtime):
    stream = SimpleNamespace(synchronize=lambda: None)
    plan = capture.collect(workload(runtime), stream, warmup=2, samples=3)
    assert len(plan["launches"]) == 3
    assert plan["samples_per_variant"] == 3
    assert runtime.validations == 2
    assert runtime.restores == 6  # Validation invocation + warmup + measured samples.
    for launch in plan["launches"]:
        entry = launch["stages"][0]
        assert entry["last_task_id"] - entry["before_task_id"] == 1


def test_noop_is_not_a_kernel_measurement(runtime):
    with pytest.raises(RuntimeError, match="missing task"):
        capture.collect(workload(runtime, submit=False),
                        SimpleNamespace(synchronize=lambda: None), warmup=1, samples=2)


def test_changed_buffer_addresses_fail(runtime):
    base = workload(runtime)

    def validate():
        runtime.pointer += 1

    variant = base.variants[0]
    changed = Workload((Variant(variant.name, variant.stages, validate,
                                variant.buffers, variant.restore),))
    with pytest.raises(RuntimeError, match="changed address"):
        capture.collect(changed, SimpleNamespace(synchronize=lambda: None), warmup=1, samples=2)
