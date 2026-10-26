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
import deepseek_v4_1_kernels.ops
import deepseek_v4_1_kernels.builders.native
import deepseek_v4_1_kernels.builders.ascendflow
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
