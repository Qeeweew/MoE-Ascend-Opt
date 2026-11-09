"""The benchmark contract; importing it needs neither Torch nor an NPU."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

PLAN_SCHEMA = 2
DEFAULT_WARMUP = 16
DEFAULT_SAMPLES = 64


@dataclass(frozen=True)
class Task:
    """One device task, in submission order. Name uses shell glob syntax."""

    name: str
    kind: str = "AI_VECTOR_CORE"

    def __post_init__(self):
        if not self.name or self.name == "*" or not self.kind:
            raise ValueError("declare a specific kernel name and task type")


@dataclass(frozen=True)
class Stage:
    """One callable and the complete device-task sequence it submits."""

    name: str
    invoke: Callable[[], Any]
    tasks: tuple[Task, ...]

    def __post_init__(self):
        if not self.name or not self.tasks or not callable(self.invoke):
            raise ValueError("a stage needs a name, callable and device tasks")


@dataclass(frozen=True)
class Variant:
    """A prepared implementation; restore must reproduce the initial state."""

    name: str
    stages: tuple[Stage, ...]
    validate: Callable[[], None]
    buffers: tuple[Any, ...]
    restore: Callable[[], None] | None = None

    def __post_init__(self):
        if not self.name or not self.stages or not callable(self.validate):
            raise ValueError("a variant needs named stages and explicit validation")
        if len({stage.name for stage in self.stages}) != len(self.stages):
            raise ValueError("stage names must be unique within a variant")
        if not self.buffers:
            raise ValueError("retain and record the workload's device buffers")


@dataclass(frozen=True)
class Workload:
    variants: tuple[Variant, ...]
    ledger: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if len(self.variants) not in (1, 2):
            raise ValueError("one implementation or one explicit A/B pair required")
        if len({variant.name for variant in self.variants}) != len(self.variants):
            raise ValueError("variant names must be unique")


def sample_order(names: tuple[str, ...], samples: int):
    """Yield (pair index, variant); adjacent pairs alternate AB then BA."""
    if samples < 1 or (len(names) == 2 and samples % 2):
        raise ValueError("positive samples required; A/B requires an even count")
    for pair in range(samples):
        for name in names if pair % 2 == 0 else reversed(names):
            yield pair, name
