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
import deepseek_v4_1_kernels.builders.w8a8
from deepseek_v4_1_kernels.tests.references.quant_packing import pack_experts
import numpy as np
pack_experts([(np.zeros((64,16), dtype=np.uint8),
               np.full((64,1), 127, dtype=np.uint8))], n=64, k=32, count=1, panel_k=32)
assert 'torch' not in sys.modules
assert 'torch_npu' not in sys.modules
assert 'ascendflow' not in sys.modules
""",
        ],
        check=True,
        cwd=ROOT.parent,
    )


def test_all_public_operators_import_without_ascendflow():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys
class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'ascendflow', 'xdsl', 'z3'}:
            raise AssertionError(f'production imported compiler dependency {fullname}')
sys.meta_path.insert(0, NoCompiler())
import deepseek_v4_1_kernels.ops as ops
for name in ops.__all__:
    getattr(ops, name)
assert not any(n.split('.')[0] in {'ascendflow', 'xdsl', 'z3'} for n in sys.modules)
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


def test_production_has_no_legacy_compiler_imports():
    for directory in ("ops", "runtime", "builders"):
        for path in (ROOT / directory).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else (
                    [item.name for item in node.names] if isinstance(node, ast.Import) else []
                )
                assert not any(name.split(".")[0] in {"ascendflow", "xdsl", "z3"}
                               or "ascendflow_ops" in name for name in names), path
    assert not (ROOT / "ascendflow_ops").exists()


def test_suites_do_not_import_other_test_scripts():
    for directory in ("operators", "integration", "checkpoint", "upstream"):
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
                        )
                    ), path
