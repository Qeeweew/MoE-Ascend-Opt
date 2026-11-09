"""Compare published AF W8A8 binaries and native calls at identical addresses.

This adapter loads the frozen AF C ABI only. It neither imports its compiler nor
loads a second Torch registration library. The case pins both ready records by
SHA256; their constants and ABI are checked against the actual fixture.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
from pathlib import Path

from ..workload import Stage, Task, Variant, Workload
from .dense import w8a8


def _checked(status):
    if status:
        raise RuntimeError(f"frozen AF W8A8 ABI returned {status}")


def _bind(record, entry, tensors, rows, constants, resources):
    import torch
    from deepseek_v4_1_kernels.ops.w8a8 import _WORKSPACES

    ready_path = Path(record["ready"])
    payload = ready_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("frozen AF ready record changed")
    ready = json.loads(payload)
    observed = dict(ready["identity"]["constants"])
    if any(observed.get(key) != value for key, value in constants.items()):
        raise ValueError("frozen AF specialization differs from fixture")
    library_path = Path(ready["library"])
    if hashlib.sha256(library_path.read_bytes()).hexdigest() != ready["sha256"]:
        raise ValueError("frozen AF library changed")
    library = ct.CDLL(str(library_path))
    metadata_query = getattr(library, "kernel_metadata_" + entry)
    metadata_query.argtypes, metadata_query.restype = [], ct.c_char_p
    metadata = json.loads(metadata_query())
    if (metadata["version"], metadata["name"], metadata["target"]) != (2, entry, "dav-2201"):
        raise ValueError("frozen AF tensor ABI differs")
    config_query = getattr(library, "kernel_config_" + entry)
    config_query.argtypes, config_query.restype = [ct.POINTER(ct.c_int64)], ct.c_int
    config = (ct.c_int64 * 5)()
    _checked(config_query(config))
    if (config[0], config[1], config[3], config[4]) != (len(tensors), 1, *resources):
        raise ValueError("frozen AF tensor/parameter count or device resources differ")
    sizes = (ct.c_int64 * 1)(rows)
    workspace = None
    workspace_bytes = 0
    if config[2]:
        query = getattr(library, "workspace_size_packed_" + entry)
        query.argtypes = [ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_int64)]
        query.restype = ct.c_int
        size = ct.c_uint64()
        _checked(query(ct.byref(size), sizes))
        workspace_bytes = size.value
        key = (tensors[0].device.index, torch.npu.current_stream().npu_stream,
               workspace_bytes // 2)
        workspace = _WORKSPACES.get(key)
        if workspace is None or workspace.numel() * workspace.element_size() != workspace_bytes:
            raise ValueError("AF and native must use the exact same workspace allocation")
    pointers = (ct.c_void_p * len(tensors))(*(tensor.data_ptr() for tensor in tensors))
    launch = getattr(library, "launch_packed_" + entry)
    launch.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_void_p,
                       ct.POINTER(ct.c_int64)]
    launch.restype = ct.c_int

    def invoke():
        # Graph/capture owns the current stream; keep every ABI object alive.
        _ = library, tensors
        _checked(launch(torch.npu.current_stream().npu_stream, pointers,
                        None if workspace is None else workspace.data_ptr(), sizes))

    identity = dict(ready=str(ready_path.resolve()), ready_sha256=record["sha256"],
                    library=str(library_path), library_sha256=ready["sha256"],
                    constants=observed, metadata=metadata, workspace_bytes=workspace_bytes)
    return invoke, identity


def create(case):
    """One resident panel, alternating HEAD/native pairs on shared allocations.

    Payloads stay fixed during sampling. Changed-input replay is independently
    qualified by dense:w8a8; here both implementations consume identical bytes.
    """
    import torch

    variants = []
    baseline_stages, native_stages, ledgers = [], [], {}
    properties = torch.npu.get_device_properties(torch.npu.current_device())
    resources = (properties.cube_core_num, properties.vector_core_num)
    for item in case["cases"]:
        configuration = dict(item["case"], changed_input=False)
        fixture = w8a8(configuration)
        variant = fixture.variants[0]
        variants.append(variant)
        x, weight, weight_scales, quantized, input_scales, out = variant.buffers[:6]
        batches = configuration.get("batches", 1)
        constants = dict(K=configuration["k"], GROUP_SIZE=configuration.get("group_size", 256))
        if batches > 1:
            constants["BATCHES"] = batches
        quant_entry = "quantize_bf16_batched" if batches > 1 else "quantize_bf16_group"
        gemm_entry = "w8a8_batched" if batches > 1 else "w8a8_group"
        rows = configuration["rows"]
        quant, quant_identity = _bind(item["quantize"], quant_entry,
                                      (x, quantized, input_scales), rows, constants, resources)
        gemm, gemm_identity = _bind(item["gemm"], gemm_entry,
                                  (quantized, weight, input_scales, weight_scales, out), rows,
                                  dict(constants, N=configuration["n"],
                                       WEIGHT_LAYOUT=configuration.get("layout", "linear")), resources)
        name = item["name"]
        baseline_stages.extend((Stage(name + "/quantize", quant, (Task("*" + quant_entry + "*"),)),
                                Stage(name + "/gemm", gemm, (Task("*" + gemm_entry + "*", "MIX_AIC"),))))
        native_stages.extend(Stage(name + "/" + stage.name, stage.invoke, stage.tasks)
                             for stage in variant.stages)
        ledgers[name] = dict(case=configuration, reference=fixture.ledger,
                             frozen_quantize=quant_identity, frozen_gemm=gemm_identity)

    def validate():
        for variant in variants:
            variant.validate()

    buffers = tuple(buffer for variant in variants for buffer in variant.buffers)
    return Workload((Variant("head_af", tuple(baseline_stages), validate, buffers),
                     Variant("native", tuple(native_stages), validate, buffers)),
                    ledger=dict(cases=ledgers, shared_addresses=True,
                                payload_policy="fixed; adjacent AB/BA use identical tensor contents"))
