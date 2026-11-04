"""Artifact loading and Python convenience API for the C++ grouped GEMM binding."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

_FIELDS = (
    "K",
    "N",
    "BM",
    "BN",
    "PACK_N",
    "PANEL_K",
    "STEP_K",
    "CK",
    "MICRO_K",
    "MICRO_K_MXFP4",
)


def _member(manifest):
    identity = json.loads(Path(manifest).read_text())
    if (
        identity.get("abi") != 1
        or identity.get("adaptive")
        or identity.get("grouplist_compaction")
    ):
        raise ValueError("rebuild fixed native grouped GEMM artifacts")
    path = Path(identity["library"]).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != identity["sha256"]:
        raise RuntimeError("immutable native library was modified")
    return SimpleNamespace(
        params=identity["params"], path=path, manifest=Path(manifest)
    )


def _config(geometries):
    return [p[key] for p in geometries for key in _FIELDS]


def select_geometry(geometries, *, rows, mean, bound, cores):
    """Expose the C++ policy for diagnostics; launch uses it inside C++ bind."""
    from deepseek_v4_1_kernels.runtime.native import load_library

    bm = load_library().quant_gmm_select(
        _config(geometries.values()), rows, mean, bound, cores
    )
    return geometries[bm]


class _Bound:
    kernel_names = ("quant_grouped_gemm",)

    def __init__(self, bound, manifest):
        self._bound, self.manifest = bound, manifest
        self.workspace, self.block_m = bound.workspace(), bound.block_m()

    def __call__(self):
        self._bound.run()


class NativeQuantGroupedGemm:
    """Fixed compute geometry, arbitrary per-expert M, FP16 A/C and FP32 accumulation.

    C++ owns validation, pointers, per-stream scratch, L2 bypass and submission.
    Keep the bound call alive for the entire captured Graph lifetime.
    """

    def __init__(self, manifest, *, weight_format="mxfp4", metadata=True, device=None):
        import torch

        from deepseek_v4_1_kernels.runtime.native import load_library, npu_device

        if weight_format not in ("mxfp4", "int4"):
            raise ValueError("weight_format must be mxfp4 or int4")
        self.manifest = Path(manifest).resolve(strict=True)
        member = _member(self.manifest)
        self.params, self.path = member.params, member.path
        self.k, self.n = self.params["K"], self.params["N"]
        self.weight_format, self.metadata, self.adaptive = (
            weight_format,
            bool(metadata),
            False,
        )
        self.device = npu_device(device or f"npu:{torch.npu.current_device()}")
        load_library()
        self._op = torch.classes.dsv41.QuantGemm(
            [str(self.path)],
            _config([self.params]),
            self.device.index,
            self.metadata,
            weight_format == "int4",
        )
        self.cores = self._op.cores()

    def bind(self, x, packed, scales, routing, *, out, workspace=None):
        return _Bound(
            self._op.bind(x, packed, scales, routing, out, 0.0, x.shape[0], workspace),
            self.manifest,
        )

    def geometry_for_rows(self, rows, active):
        return self.params

    def geometry_for_counts(self, counts):
        return self.params

    def __call__(self, x, packed, scales, routing, *, out=None):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(x, packed, scales, routing, out=out)()
        return out


class NativeGroupedGemm:
    """A prepared family; C++ selects BM using caller-known row bounds only."""

    def __init__(
        self,
        manifest,
        *,
        experts,
        weight_format="mxfp4",
        metadata=True,
        device=None,
        runtime=None,
    ):
        import torch

        from deepseek_v4_1_kernels.runtime.native import load_library, npu_device

        if weight_format not in ("mxfp4", "int4") or experts < 1:
            raise ValueError("positive experts and mxfp4/int4 format required")
        self.manifest = Path(manifest).resolve(strict=True)
        family = json.loads(self.manifest.read_text())
        if family.get("abi") != 1 or set(family["members"]) != {
            "16",
            "32",
            "64",
            "128",
            "256",
        }:
            raise ValueError("complete native grouped GEMM family required")
        self.variants = {
            int(bm): _member(path) for bm, path in family["members"].items()
        }
        self.params = self.variants[16].params
        self.k, self.n, self.experts = family["K"], family["N"], experts
        for bm, op in self.variants.items():
            if (op.params["K"], op.params["N"], op.params["BM"]) != (
                self.k,
                self.n,
                bm,
            ):
                raise ValueError("native family dimensions differ")
        self.device = npu_device(device or f"npu:{torch.npu.current_device()}")
        self.uses_metadata, self.weight_format = bool(metadata), weight_format
        self.runtime, self.adaptive = runtime, True
        load_library()
        self._op = torch.classes.dsv41.QuantGemm(
            [str(v.path) for v in self.variants.values()],
            _config(v.params for v in self.variants.values()),
            self.device.index,
            bool(metadata),
            weight_format == "int4",
        )
        self.cores = self._op.cores()

    @classmethod
    def prepared(cls, k, n, **kwargs):
        from deepseek_v4_1_kernels.paths import quant_family_path

        root = os.environ.get("DSV41_QUANT_GMM_DIR")
        manifest = quant_family_path(root, k=k, n=n)
        if not manifest.is_file():
            raise RuntimeError(
                f"Missing native grouped GEMM family {manifest}. Prebuild with: "
                f"python -m deepseek_v4_1_kernels.builders.quant_grouped_gemm "
                f"--family --k {k} --n {n}" + (f" --output {root}" if root else "")
            )
        return cls(manifest, **kwargs)

    def geometry_for_rows(self, rows, active):
        return self.variants[
            self._op.select_bm(rows, rows / active if active else 0.0, rows)
        ].params

    def geometry_for_counts(self, counts):
        rows, active = sum(counts), sum(v > 0 for v in counts)
        return self.variants[
            self._op.select_bm(
                rows, rows / active if active else 0.0, max(counts, default=0)
            )
        ].params

    def bind(
        self,
        x,
        packed,
        scales,
        routing,
        *,
        out,
        max_expert_rows=None,
        mean_expert_rows=None,
    ):
        if packed.shape[0] != self.experts:
            raise ValueError("expert count differs from the prepared family")
        # Bounds are caller metadata, never read back from NPU route counts.
        bound = x.shape[0] if max_expert_rows is None else max_expert_rows
        mean = (
            x.shape[0] / self.experts if mean_expert_rows is None else mean_expert_rows
        )
        call = self._op.bind(x, packed, scales, routing, out, mean, bound, None)
        return _Bound(call, self.variants[call.block_m()].manifest)

    def __call__(self, x, packed, scales, routing, *, out=None, **bounds):
        out = x.new_empty((x.shape[0], self.n)) if out is None else out
        self.bind(x, packed, scales, routing, out=out, **bounds)()
        return out
