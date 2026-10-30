"""Protect import isolation and production/test dependency boundaries."""

import ast
import subprocess
import sys

from deepseek_v4_1_kernels.paths import ROOT


def test_public_import_does_not_load_device_or_compiler():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
def forbid_compiler_examples(event, arguments):
    if event == 'open' and '/AscendFlow/examples/' in str(arguments[0]):
        raise AssertionError('MXFP4 must not read compiler examples')
sys.addaudithook(forbid_compiler_examples)
import deepseek_v4_1_kernels.ops
import deepseek_v4_1_kernels.builders.native
import deepseek_v4_1_kernels.builders.ascendflow
from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
import numpy as np
pack_experts([(np.zeros((64,16), dtype=np.uint8),
               np.full((64,1), 127, dtype=np.uint8))], n=64, k=32, count=1)
assert 'torch' not in sys.modules
assert 'torch_npu' not in sys.modules
assert 'ascendflow' not in sys.modules
""",
        ],
        check=True,
        cwd=ROOT.parent,
    )


def test_runtime_has_no_build_or_test_dependencies():
    for directory in ("ops", "runtime"):
        for path in (ROOT / directory).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(
                        (
                            "deepseek_v4_1_kernels.builders",
                            "deepseek_v4_1_kernels.tests",
                        )
                    ), path


def test_operator_sources_do_not_import_toolchain_examples():
    for path in (ROOT / "ascendflow_ops").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = (
                [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            assert not any(
                name == "examples" or name.startswith("examples.") for name in names
            ), path


def test_suites_do_not_import_other_test_scripts():
    for directory in ("operators", "integration", "checkpoint", "upstream", "compiler"):
        for path in (ROOT / "tests" / directory).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not any(
                        node.module.startswith("deepseek_v4_1_kernels.tests." + suite)
                        for suite in (
                            "operators.",
                            "integration.",
                            "upstream.",
                            "checkpoint.",
                            "compiler.",
                        )
                    ), path
