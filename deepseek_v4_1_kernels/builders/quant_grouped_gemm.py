"""Build native MXFP4/signed INT4 group32 GMM into immutable artifact paths."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from deepseek_v4_1_kernels.builders.common import _hash, _write_json, run
from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import native_policy
from deepseek_v4_1_kernels.paths import CANN, ROOT, quant_family_path


def geometry(k, n, *, block_m=16, block_n=None, panel_k=None, step_k=None, pack_n=None):
    if block_m not in (16, 32, 64, 128, 256):
        raise ValueError("BM must be 16, 32, 64, 128 or 256")
    pack_n = (128 if n % 128 == 0 else 64) if pack_n is None else pack_n
    p = native_policy(
        k,
        n,
        block_m=block_m,
        block_n=pack_n,
        panel_k=panel_k,
    )
    if block_n is not None:
        p["BN"] = block_n
    elif block_m >= 128:
        p["BN"] = max(
            v for v in range(pack_n, 257, pack_n) if n % v == 0 and block_m * v <= 32768
        )
    if (
        p["BN"] not in (64, 128, 192, 256)
        or p["BN"] % pack_n
        or n % p["BN"]
        or block_m * p["BN"] > 32768
    ):
        raise ValueError("BN must combine complete storage blocks and fit L0C")
    parts = p["BN"] // pack_n
    split_n = parts % 2 == 0
    if step_k is None:
        # Increase the contiguous compressed read while preserving the payload
        # and both L1 slots. This is a compile-time resource check only.
        choices = []
        steps = [v for v in range(32, p["PANEL_K"] + 1, 32) if p["PANEL_K"] % v == 0]
        if block_m == 16 and not split_n and k % (2 * p["PANEL_K"]) == 0:
            steps.append(2 * p["PANEL_K"])
        for v in steps:
            try:
                choices.append(
                    geometry(
                        k,
                        n,
                        block_m=block_m,
                        block_n=p["BN"],
                        panel_k=p["PANEL_K"],
                        step_k=v,
                        pack_n=pack_n,
                    )
                )
            except ValueError:
                pass
        if not choices:
            raise ValueError("no compute step fits L1/UB")
        return max(choices, key=lambda q: q["STEP_K"])
    else:
        if (
            type(step_k) is not int
            or not 32 <= step_k <= 1024
            or step_k % 32
            or k % step_k
            or not (
                p["PANEL_K"] % step_k == 0
                or (step_k == 2 * p["PANEL_K"] and not split_n)
            )
        ):
            raise ValueError(
                "compute steps must split storage panels or join two AIV K halves"
            )
        p["STEP_K"] = step_k
    limit = min(256, 16384 // max(block_m, p["BN"]))
    p["CK"] = max(v for v in range(16, limit + 1, 16) if p["STEP_K"] % v == 0)
    if 4 * p["STEP_K"] * (block_m + p["BN"]) > 524288:
        raise ValueError("double-buffered A/B exceed L1")
    rows = p["STEP_K"] if split_n else p["STEP_K"] // 2
    width = pack_n
    local_parts = parts // 2 if split_n else parts
    decode_rows = rows * local_parts if rows % 32 == 0 else rows
    micros = [
        v
        for v in range(16, decode_rows + 1, 16)
        if decode_rows % v == 0 and (v == 16 or v % 32 == 0) and v * width // 128 <= 255
    ]

    def fits(micro, slots):
        return (
            local_parts
            * (
                rows * width
                + 4 * math.ceil(rows / 32) * width
                + slots * rows * width * 2
            )
            + 2 * micro * width
            + 1536
        ) <= 196608

    choices = [v for v in micros if fits(v, 1)]
    if not choices:
        raise ValueError("decoded panels exceed UB")
    p["PACK_N"] = pack_n

    buffered = [v for v in choices if fits(v, 2)]
    p["MICRO_K"] = max(buffered if buffered and k > step_k else choices)

    # MXFP4's three correction vectors keep opposite UB bank phases across
    # repeats. INT4 does not consume those vectors and can cast larger tiles.
    def fits_mxfp4(micro, slots):
        return (
            fits(micro, slots)
            and (
                local_parts
                * (
                    rows * width
                    + 4 * math.ceil(rows / 32) * width
                    + slots * rows * width * 2
                )
                + 6 * micro * width
                + 1536
            )
            <= 196608
        )

    mx_choices = [v for v in micros if fits_mxfp4(v, 1)]
    mx_buffered = [v for v in mx_choices if fits_mxfp4(v, 2)]
    p["MICRO_K_MXFP4"] = max(mx_buffered if mx_buffered and k > step_k else mx_choices)
    return {
        key: p[key]
        for key in (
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
    }


def configuration(k, n, *, block_m=16, block_n=None, panel_k=None, step_k=None):
    return geometry(
        k, n, block_m=block_m, block_n=block_n, panel_k=panel_k, step_k=step_k
    ), None


def _sources():
    paths = [
        ROOT / "CMakeLists.txt",
        ROOT / "native/quant_grouped_gemm/grouped_gemm.asc",
    ]
    return {str(p.relative_to(ROOT)): _hash(p) for p in paths}


def _artifact(
    output=None, *, k=5120, n=4608, block_m=16, block_n=None, panel_k=None, step_k=None
):
    params, _ = configuration(
        k, n, block_m=block_m, block_n=block_n, panel_k=panel_k, step_k=step_k
    )
    output = Path(output or ROOT / "build/quant_grouped_gemm").resolve()
    identity = dict(
        params=params,
        cann=str(CANN),
        sources=_sources(),
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    artifact = output / key
    return params, identity, artifact


def manifest_path(output=None, **geometry):
    """Resolve the exact source/geometry revision without compiling or loading NPU."""
    return _artifact(output, **geometry)[2] / "manifest.json"


def family_path(output=None, *, k, n):
    members = {
        str(bm): str(manifest_path(output, k=k, n=n, block_m=bm))
        for bm in (16, 32, 64, 128, 256)
    }
    identity = dict(abi=1, K=k, N=n, members=members)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(output or ROOT / "build/quant_grouped_gemm").resolve()
    return root / "families" / key / "manifest.json", identity


def build_family(output=None, *, k, n):
    for bm in (16, 32, 64, 128, 256):
        build(output, k=k, n=n, block_m=bm)
    path, identity = family_path(output, k=k, n=n)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise RuntimeError("immutable native family was modified")
    else:
        _write_json(path, identity)
    alias = quant_family_path(output, k=k, n=n)
    temporary = alias.with_name(f".{alias.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(path, alias.parent))
    temporary.replace(alias)
    return path


def verify_family(output=None, *, k, n):
    """Check published artifacts without importing Torch or initializing an NPU."""
    manifest, expected = family_path(output, k=k, n=n)
    if json.loads(manifest.read_text()) != expected:
        raise ValueError(f"native family identity changed: {manifest}")
    for bm, member in expected["members"].items():
        identity = json.loads(Path(member).read_text())
        params, source, _ = _artifact(output, k=k, n=n, block_m=int(bm))
        if (
            identity.get("abi") != 1
            or identity.get("params") != params
            or any(identity.get(key) != value for key, value in source.items())
        ):
            raise ValueError(f"native member identity changed: {member}")
        if _hash(Path(identity["library"])) != identity["sha256"]:
            raise ValueError(f"immutable native library changed: {member}")
    return manifest


def build(
    output=None, *, k=5120, n=4608, block_m=16, block_n=None, panel_k=None, step_k=None
):
    params, identity, artifact = _artifact(
        output,
        k=k,
        n=n,
        block_m=block_m,
        block_n=block_n,
        panel_k=panel_k,
        step_k=step_k,
    )
    artifact.mkdir(parents=True, exist_ok=True)
    with (artifact / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = artifact / "manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            library = Path(previous["library"])
            if _hash(library) != previous["sha256"]:
                raise RuntimeError("immutable native library was modified")
            return manifest
        started = time.monotonic()
        workspace = artifact / "cmake"
        workspace.mkdir(exist_ok=True)
        aliases = dict(
            PANEL_K="PK", STEP_K="SK", MICRO_K="MK", MICRO_K_MXFP4="MX_MK", PACK_N="PN"
        )
        run(
            [
                "cmake",
                "-S",
                str(ROOT),
                "-B",
                str(workspace),
                f"-DCANN_ROOT={CANN}",
                f"-DPython3_EXECUTABLE={sys.executable}",
                "-DDSV41_COMPONENTS=",
                *[f"-DGMM_{aliases.get(k, k)}={v}" for k, v in params.items()],
            ],
            workspace / "configure.log",
            started + 120,
        )
        run(
            ["cmake", "--build", str(workspace), "--target", "dsv41_quant_gmm", "-j2"],
            workspace / "build.log",
            time.monotonic() + 300,
        )
        if identity["sources"] != _sources():
            raise RuntimeError("sources changed while building; retry")
        binary = workspace / "libdsv41_quant_gmm.so"
        digest = _hash(binary)
        library = artifact / "versions" / digest / binary.name
        library.parent.mkdir(parents=True, exist_ok=True)
        if library.exists():
            if _hash(library) != digest:
                raise RuntimeError("immutable native library was modified")
        else:
            temp = library.with_name(f".{binary.name}.{os.getpid()}.tmp")
            shutil.copy2(binary, temp)
            temp.replace(library)
        _write_json(
            manifest,
            dict(
                identity,
                library=str(library),
                sha256=digest,
                seconds=time.monotonic() - started,
                abi=1,
            ),
        )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument(
        "--block-m",
        type=int,
        default=16,
        choices=(16, 32, 64, 128, 256),
        help="compile one M tile; decode stays BM16, larger tiles reuse weights",
    )
    parser.add_argument("--block-n", type=int)
    parser.add_argument("--panel-k", type=int)
    parser.add_argument("--step-k", type=int)
    parser.add_argument("--family", action="store_true", help="prebuild all M tiles")
    parser.add_argument(
        "--moe-tp",
        type=int,
        choices=(1, 2, 4, 8),
        help="prebuild both V4.1 projections for this NPU MoE TP",
    )
    args = parser.parse_args()
    if args.moe_tp is not None:
        from deepseek_v4_1_kernels.config import V41

        width = V41.intermediate // args.moe_tp
        for k, n in ((V41.hidden, 2 * width), (width, V41.hidden)):
            print(build_family(args.output, k=k, n=n), flush=True)
    elif args.family:
        print(build_family(args.output, k=args.k, n=args.n), flush=True)
    else:
        options = vars(args).copy()
        options.pop("family")
        options.pop("moe_tp")
        print(build(**options), flush=True)


if __name__ == "__main__":
    main()
