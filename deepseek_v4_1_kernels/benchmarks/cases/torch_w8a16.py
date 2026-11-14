"""Fixed-address comparison with torch_npu's ACLNN W8A16 backend.

The public Torch operator has no out overload. Prepare its repeatable ACLNN V2
executor once, and verify the real public call before sampling each geometry.
No native kernel, tiling policy or collector is changed.
"""

import ctypes as ct
import hashlib
from pathlib import Path

from ..workload import Stage, Task, Variant, Workload
from .w8a16 import create as native_create, _paired_suite


def _check(status):
    if status:
        raise RuntimeError(f"ACLNN W8A16 returned {status}")


class _PreparedACLNN:
    def __init__(self, x, weight, scales, out):
        import torch

        # Installed CANN 9.1: acl_meta.h, aclnn_weight_quant_batch_matmul_v2.h.
        self.api = ct.CDLL("libopapi.so")
        self.meta = ct.CDLL("libnnopbase.so")
        create = self.meta.aclCreateTensor
        create.argtypes = [ct.POINTER(ct.c_int64), ct.c_uint64, ct.c_int,
                           ct.POINTER(ct.c_int64), ct.c_int64, ct.c_int,
                           ct.POINTER(ct.c_int64), ct.c_uint64, ct.c_void_p]
        create.restype = ct.c_void_p
        self.descriptors = []
        for tensor in (x, weight, scales, out):
            shape = (ct.c_int64 * 2)(*tensor.shape)
            strides = (ct.c_int64 * 2)(*tensor.stride())
            storage = shape if tensor.is_contiguous() else (ct.c_int64 * 2)(*reversed(tensor.shape))
            # acl_base_rt.h: BF16=27, INT8=2, FORMAT_ND=2.
            dtype = 2 if tensor.dtype == torch.int8 else 27
            descriptor = create(shape, 2, dtype, strides, 0, 2, storage, 2, tensor.data_ptr())
            if not descriptor:
                raise RuntimeError("aclCreateTensor failed")
            self.descriptors.append(descriptor)
        query = self.api.aclnnWeightQuantBatchMatmulV2GetWorkspaceSize
        query.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_void_p,
                                            ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_void_p)]
        query.restype = ct.c_int
        size, self.executor = ct.c_uint64(), ct.c_void_p()
        _check(query(*self.descriptors[:3], None, None, None, None, 256,
                     self.descriptors[3], ct.byref(size), ct.byref(self.executor)))
        repeat = self.meta.aclSetAclOpExecutorRepeatable
        repeat.argtypes, repeat.restype = [ct.c_void_p], ct.c_int
        _check(repeat(self.executor))
        self.workspace = torch.empty(size.value, device=x.device, dtype=torch.uint8)
        self.output = out
        self.tensors = (x, weight, scales, out)
        self.launch = self.api.aclnnWeightQuantBatchMatmulV2
        self.launch.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_void_p]
        self.launch.restype = ct.c_int

    def __call__(self):
        import torch

        _check(self.launch(self.workspace.data_ptr(), self.workspace.numel(), self.executor,
                           torch.npu.current_stream().npu_stream))

    def __del__(self):
        if getattr(self, "executor", None):
            destroy = self.meta.aclDestroyAclOpExecutor
            destroy.argtypes, destroy.restype = [ct.c_void_p], ct.c_int
            destroy(self.executor)
        if hasattr(self, "meta"):
            destroy = self.meta.aclDestroyTensor
            destroy.argtypes, destroy.restype = [ct.c_void_p], ct.c_int
            for descriptor in self.descriptors:
                destroy(descriptor)


def create(case):
    import torch
    import torch_npu
    from ..capture import TaskCursor
    from deepseek_v4_1_kernels.tests.references.w8a16 import torch_npu_reference

    if case.get("batches", 1) != 1:
        raise ValueError("torch_npu weight_quant_batchmatmul has a two-dimensional contract")
    fixture = native_create(dict(case, implementation="w8a16", dtype="bf16"))
    native = fixture.variants[0]
    x, packed, factors, _, _, *inputs = native.buffers
    m, k, n = case["rows"], case["k"], case["n"]
    # Startup conversion only. Uniform full-transpose layout for every shape,
    # matching ordinary Linear NK checkpoint storage; scales transpose too.
    wc = packed.cpu().permute(0, 2, 1).reshape(n, k).contiguous()
    sc = factors.cpu().permute(1, 0, 2).reshape(k // 256, n).contiguous()
    weight = wc.npu().T
    scales_cpu = sc.bfloat16()
    scales = scales_cpu.T.contiguous().npu().T
    prepared = _PreparedACLNN(x, weight, scales, torch.empty((m, n), device=x.device, dtype=x.dtype))
    selected = fixture.ledger["independent_reference_rows"]
    expected = [torch_npu_reference(source.cpu()[selected], wc, scales_cpu) for source in inputs]
    active = [0]

    def restore():
        active[0] = (active[0] + 1) % len(inputs)
        x.copy_(inputs[active[0]])

    def validate():
        actual = prepared.output.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("nonfinite torch_npu backend output")
        torch.testing.assert_close(actual[selected].float(), expected[active[0]].float(),
                                   rtol=0.008, atol=0.002)

    # Keep exact task boundaries for both startup probes in the ordinary-msprof
    # ledger. Offline review verifies operator/type/block-count/input-contract equality.
    cursor = TaskCursor(torch.npu.current_stream())
    first = cursor.read()
    prepared()
    middle = cursor.read()
    public = torch_npu.npu_weight_quant_batchmatmul(x, weight, scales,
                  antiquant_group_size=256, inner_precise=0)
    last = cursor.read()
    torch.npu.synchronize()
    torch.testing.assert_close(prepared.output.cpu().view(torch.int16),
                               public.cpu().view(torch.int16), rtol=0, atol=0)
    validate()
    buffers = (*native.buffers, weight, scales, prepared.output, prepared.workspace)
    baseline = Variant("torch_npu", (Stage("linear", prepared,
                       (Task("*WeightQuantBatchMatmulV2*", "MIX_AIC"),)),), validate, buffers, restore)
    # Record installed backend identities, not just the Python package version.
    library_paths = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                            if '/' in line and any(name in line for name in
                            ('libopapi.so', 'libnnopbase.so', 'libtorch_npu.so'))})
    identities = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in library_paths}
    return Workload((baseline, native), ledger=dict(fixture.ledger,
        torch_npu_version=torch_npu.__version__, torch_version=torch.__version__,
        torch_npu_libraries=identities, torch_npu_weight_stride=list(weight.stride()),
        torch_npu_scale_stride=list(scales.stride()), torch_npu_workspace_bytes=prepared.workspace.numel(),
        torch_npu_scale_contract="raw FP16 source rounded to BF16, BF16 product; differs from native FP16 product",
        torch_npu_public_bit_exact=True, torch_npu_probes=dict(stream=cursor.stream_id,
            prepared_before=first, prepared_last=middle, public_before=middle, public_last=last)))


def paired_suite(case):
    return _paired_suite([(entry["name"], create(entry["case"])) for entry in case["cases"]])
