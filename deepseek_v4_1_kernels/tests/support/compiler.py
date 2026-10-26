"""Explicit immutable builds for test-only DSL probes."""

from deepseek_v4_1_kernels.builders.cache import cached_build
from deepseek_v4_1_kernels.paths import ROOT


def build_probe(name, output, *, entry=None, **parameters):
    from ascendflow.build import build_file

    entry = entry or name
    source = ROOT / "tests/probes" / f"{name}.py"
    return cached_build(
        name,
        source,
        entry,
        output,
        parameters,
        lambda target: build_file(
            source,
            target,
            entry=entry,
            parameters=parameters,
            shared=True,
            timeout_s=300,
        ),
    )
