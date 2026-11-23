"""Check the actual installed sources and native publications before loading."""

import importlib.util
from importlib.metadata import version
import os
from pathlib import Path
import sys

import sglang
import torch
import torch_npu

physical = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
if len(physical) != 1 or not physical[0].isdigit():
    raise SystemExit("CPU offload requires exactly one physical NPU")
source = Path(sglang.__file__).resolve()
expected = Path(os.environ["DSV41_SGLANG_ROOT"]).resolve()
if not source.is_relative_to(expected / "python"):
    raise SystemExit(f"SGLang imported from {source}; install {expected}/python first")
if "moe_ascend_npu._bootstrap" in sys.modules:
    raise SystemExit("remove the legacy moe_ascend_npu.pth hook")
try:
    from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
except ImportError as error:
    raise SystemExit(
        f"Responses API dependencies are incompatible: {error}\n"
        "Install the current SGLang dependency: python -m pip install --no-deps openai==2.8.0"
    ) from error
spec = importlib.util.find_spec("nanovllm_ext")
if spec is None or Path(spec.origin).parent.resolve() != Path(os.environ["NANOVLLM_LIBRARY_DIR"]).resolve():
    raise SystemExit("build/select the CPU extension with python cpu_moe/build.py")
import nanovllm_ext
try:
    torch.classes.nanovllm.NpuCallbackManager
except RuntimeError as error:
    raise SystemExit("selected CPU-only extension; rebuild without --cpu-only for serving") from error
from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library

torch.npu.set_device(0)
native = load_library()
probe = torch.classes.nanovllm.MXFP4MoE(1, 5120, 2304, 1, [0], 1, 10.0, True)
g32 = torch.classes.nanovllm.QuaRotG32MoE(1, 5120, 2304, 1, [0], 1, 10.0)
if (probe.weight_format(), probe.packed_npu_abi(), g32.weight_format(), g32.packed_npu_abi()) != (
    "mxfp4", 4, "quarot_g32", 1
):
    raise SystemExit("rebuild the CPU extension with MXFP4 and G32 packed export support")
if os.environ.get("MOE_CPU_OFFLOAD_NPU_PREFILL", "1") == "1":
    from moe_ascend_npu.offload.native import load_library as load_prefill
    from moe_ascend_npu.offload.numa import NumaPinnedBuffer, prefill_numa_node

    if load_prefill().mxfp4_packed_abi() != 4:
        raise SystemExit("prefill packed ABI must be 4")
    owner = NumaPinnedBuffer(65536, prefill_numa_node("npu:0"))
    try:
        pattern = torch.arange(256, dtype=torch.uint8)
        owner.tensor[:256].copy_(pattern)
        device_copy = owner.tensor[:256].to("npu", non_blocking=True)
        if not torch.equal(device_copy.cpu(), pattern):
            raise SystemExit("NPU readback from the registered streaming ring differs")
    finally:
        owner.close()
print(f"SGLang: {source}\nCPU: {spec.origin}\nSGLang native ABI: {native.abi()}\n"
      f"Responses: {OpenAIServingResponses.__name__}, openai {version('openai')}", flush=True)
