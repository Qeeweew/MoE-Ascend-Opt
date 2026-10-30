"""Cache tracks nested DSL helpers without invalidating unrelated operators."""

import pytest
from deepseek_v4_1_kernels.builders import cache as af_cache


def test_nested_helpers_exclude_unrelated_dsl(tmp_path, monkeypatch):
    root = tmp_path / "kernels"
    source = root / "ascendflow_ops/current.py"
    helper = root / "ascendflow_ops/shared/gemm.py"
    layout = root / "ascendflow_ops/shared/layout.py"
    source.parent.mkdir(parents=True)
    helper.parent.mkdir(parents=True)
    source.write_text(
        "from deepseek_v4_1_kernels.ascendflow_ops.shared.gemm import tile\n"
    )
    helper.write_text(
        "from deepseek_v4_1_kernels.ascendflow_ops.shared.layout import geometry\n"
    )
    layout.write_text("geometry = 128\n")
    unrelated = source.parent / "different.py"
    unrelated.write_text("not even valid Python; this file must not be parsed\n")
    monkeypatch.setattr(af_cache, "ROOT", root)
    assert af_cache._dsl_dependencies(source) == {source, helper, layout}


def test_attention_helpers_are_local():
    """Both SWA entries and C1/C2 build without importing compiler examples."""
    root = af_cache.ROOT / "ascendflow_ops"
    assert af_cache._dsl_dependencies(root / "swa.py") == {
        root / "swa.py",
        root / "sparse_attention.py",
        root / "attention_gather.py",
    }
    assert af_cache._dsl_dependencies(root / "sparse_attention.py") == {
        root / "sparse_attention.py",
        root / "attention_gather.py",
    }


def test_projection_owns_its_gemm_helpers():
    assert af_cache._dsl_dependencies(
        af_cache.ROOT / "ascendflow_ops/projection.py"
    ) == {
        af_cache.ROOT / "ascendflow_ops/projection.py",
    }


def test_toolchain_example_dependency_is_rejected(tmp_path):
    source = tmp_path / "operator.py"
    source.write_text("from examples.moe.grouped_gemm import compute_expert\n")
    with pytest.raises(ValueError, match="owned by this project"):
        af_cache._dsl_dependencies(source)


def test_mxfp4_device_source_is_self_contained():
    source = af_cache.ROOT / "ascendflow_ops/mxfp4.py"
    assert af_cache._dsl_dependencies(source) == {source}
