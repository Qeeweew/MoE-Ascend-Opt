"""The optional compact row tile keeps the original K reduction partition."""

import pytest

from deepseek_v4_1_kernels.ops.mhc import MHC


@pytest.mark.parametrize("flag", [None, "0"])
def test_default_geometry_preserves_existing_workspaces(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("DSV41_MHC_PROJECT_BM64", raising=False)
    else:
        monkeypatch.setenv("DSV41_MHC_PROJECT_BM64", flag)
    assert MHC.project_geometry(9) == (128, 128, 10)
    assert MHC.project_geometry(48) == (128, 128, 10)
    assert MHC.project_geometry(64) == (128, 128, 10)


def test_compact_geometry_keeps_vector_and_prefill_boundaries(monkeypatch):
    monkeypatch.setenv("DSV41_MHC_PROJECT_BM64", "1")
    for m, expected in (
        (0, (128, 0, 10)),
        (1, (128, 128, 10)),
        (8, (128, 128, 10)),
        (9, (64, 64, 10)),
        (48, (64, 64, 10)),
        (64, (64, 64, 10)),
        (65, (128, 128, 10)),
        (96, (128, 128, 10)),
        (128, (128, 128, 10)),
        (257, (128, 384, 6)),
        (1024, (128, 1024, 2)),
        (8192, (128, 8192, 1)),
        (131073, (128, 131200, 1)),
    ):
        assert MHC.project_geometry(m) == expected


def test_geometry_opt_in_preserves_all_k_split_transitions(monkeypatch):
    samples = list(range(0, 2049)) + [8192, 32768, 131073]
    monkeypatch.setenv("DSV41_MHC_PROJECT_BM64", "0")
    baseline = {m: MHC.project_geometry(m) for m in samples}
    monkeypatch.setenv("DSV41_MHC_PROJECT_BM64", "1")
    for m in samples:
        geometry = MHC.project_geometry(m)
        assert geometry[2] == baseline[m][2]
        if not 9 <= m <= 64:
            assert geometry == baseline[m]
