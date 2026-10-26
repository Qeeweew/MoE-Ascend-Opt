"""910B INT8 query/key lightning indexer. No registration or implicit build.

The plan owns page tables, schedule, scratch and fixed-address outputs. CPU
sequence metadata is updated explicitly outside capture; only ``run`` belongs
inside a Graph. Keep the plan and captured input tensors alive with the Graph.
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.native import load_library


class _Tiling(C.Structure):
    _fields_ = [
        (x, C.c_uint32)
        for x in (
            "bSize",
            "n2Size",
            "gSize",
            "s1Size",
            "s2Size",
            "sparseCount",
            "usedCoreNum",
            "blockSize",
            "maxBlockNumPerBatch",
            "sparseMode",
            "cmpRatio",
            "returnValue",
        )
    ]
    _fields_ += [("maxSeqlenQ", C.c_int32)]
    _fields_ += [
        (x, C.c_uint32)
        for x in (
            "keyStride0",
            "keyDequantScaleStride0",
            "quantMode",
            "candidateMode",
            "candidateTopkBlocks",
            "candidateBlockSize",
        )
    ]


assert C.sizeof(_Tiling) == 76


def _cpu_i32(value, name):
    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
        raise ValueError(f"{name} must originate on CPU")
    result = torch.as_tensor(value, dtype=torch.int64, device="cpu")
    if result.numel() and (
        int(result.min()) < -2147483648 or int(result.max()) > 2147483647
    ):
        raise ValueError(f"{name} exceeds INT32")
    return result.to(torch.int32).contiguous()


class QLIPlan:
    """A fixed-shape TND/paged-K plan (32 Q heads, D128, topk512).

    ``pages`` is a CPU INT32 [requests,pages_per_request] logical-to-physical
    page table. ``lengths`` counts *compressed* K tokens; residual is 0..ratio-1.
    Query row j sees floor((length*ratio+residual-q_rows+j+1)/ratio) keys.
    candidate_mode is 'off', 'source' (2048 block IDs per row), or 'consumer'.
    Scale and head weight tensors are FP16, following the upstream INT8 ABI.
    Plans are not reentrant: use one plan per concurrently executing stream.
    """

    def __init__(
        self,
        cu_q,
        lengths,
        pages,
        *,
        ratio=1,
        residual=None,
        page_size=128,
        candidate_mode="off",
        cores=None,
        device="npu:0",
        library_dir=None,
    ):
        if ratio not in (1, 2):
            raise ValueError("ratio must be 1 or 2")
        if page_size < 16 or page_size % 16:
            raise ValueError("page_size must be a positive multiple of 16")
        if candidate_mode not in ("off", "source", "consumer"):
            raise ValueError("unknown candidate_mode")
        self.ratio, self.page_size = ratio, page_size
        self.mode = {"source": 1, "consumer": 2, "off": 3}[candidate_mode]
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError("QLI requires an NPU device")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        props = torch.npu.get_device_properties(self.device)
        available = props.cube_core_num
        self.cores = int(available if cores is None else cores)
        if self.cores < 1 or self.cores > min(available, 36):
            raise ValueError(f"cores must be in 1..{min(available, 36)}")
        root = Path(
            library_dir or os.environ.get("DSV41_NATIVE_DIR", ROOT / "build/native")
        )
        self._kernel = load_library((root / "libdsv41_qli.so").resolve())
        self._schedule = load_library((root / "libdsv41_schedule.so").resolve())
        self._launch = self._kernel.dsv41_qli_launch
        self._launch.argtypes = [C.c_void_p, C.c_uint32, C.POINTER(_Tiling)] + [
            C.c_void_p
        ] * 14
        self._launch.restype = None
        self._metadata = self._schedule.dsv41_qli_metadata
        self._metadata.argtypes = [
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_int,
            C.c_void_p,
        ]
        self._metadata.restype = C.c_int
        self._pages_shape = tuple(_cpu_i32(pages, "pages").shape)
        if len(self._pages_shape) != 2 or self._pages_shape[1] == 0:
            raise ValueError("pages must have shape [requests, positive page capacity]")
        self.batch = self._pages_shape[0]
        initial_cu = _cpu_i32(cu_q, "cu_q")
        if initial_cu.ndim != 1 or initial_cu.numel() != self.batch + 1:
            raise ValueError("cu_q must have requests+1 entries")
        self.rows = int(initial_cu[-1])
        if self.rows < 0:
            raise ValueError("negative query rows")
        self.cu_q = torch.empty(
            (self.batch + 1,), dtype=torch.int32, device=self.device
        )
        self.lengths = torch.empty((self.batch,), dtype=torch.int32, device=self.device)
        self.residual = torch.empty_like(self.lengths)
        self.pages = torch.empty(
            self._pages_shape, dtype=torch.int32, device=self.device
        )
        self.metadata = torch.empty((1024,), dtype=torch.int32, device=self.device)
        self.indices = torch.empty(
            (self.rows, 512), dtype=torch.int32, device=self.device
        )
        self.candidate_out = (
            torch.empty((self.rows, 2048), dtype=torch.int32, device=self.device)
            if self.mode == 1
            else None
        )
        # Upstream double-buffered S, W, and vec1 TopK scratch, respectively.
        self.workspace_bytes = self.cores * (
            2 * 4 * 2048 * 4 + 16 * 128 * 2 * 2 + 4 * 2 * 2 * 2048 * 4
        )
        self.workspace = torch.empty(
            (self.workspace_bytes,), dtype=torch.uint8, device=self.device
        )
        self._last_inputs = ()
        self._config = _Tiling(
            self.batch,
            1,
            32,
            self.rows,
            0,
            512,
            self.cores,
            page_size,
            self._pages_shape[1],
            3,
            ratio,
            0,
            self.rows,
            0,
            0,
            0,
            self.mode,
            2048,
            8,
        )
        self.update(cu_q, lengths, residual=residual, pages=pages)

    def update(self, cu_q, lengths, *, residual=None, pages=None):
        """Copy CPU metadata to stable NPU storage, outside capture.

        Copies are blocking on the calling stream. No temporary pinned-buffer
        lifetime is exposed. All previous runs/replays reading this metadata
        must have completed before this call. Synchronization between
        independent streams is the caller's job; no global sync is inserted.
        ``rows`` and request count stay fixed; request row partitions may change.
        """
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("update metadata outside Graph capture")
        cu = _cpu_i32(cu_q, "cu_q")
        kl = _cpu_i32(lengths, "lengths")
        rs = (
            torch.zeros_like(kl) if residual is None else _cpu_i32(residual, "residual")
        )
        if (
            cu.shape != (self.batch + 1,)
            or kl.shape != (self.batch,)
            or rs.shape != kl.shape
        ):
            raise ValueError("metadata shape mismatch")
        if (
            int(cu[0]) != 0
            or int(cu[-1]) != self.rows
            or bool((cu[1:] < cu[:-1]).any())
        ):
            raise ValueError(
                "cu_q must start at 0, be monotonic and keep total rows fixed"
            )
        if bool((kl < 0).any()) or bool(((rs < 0) | (rs >= self.ratio)).any()):
            raise ValueError("invalid K lengths or compression residual")
        if bool((kl > self._pages_shape[1] * self.page_size).any()):
            raise ValueError("K length exceeds page table capacity")
        if bool((cu[1:] - cu[:-1] > kl.to(torch.int64) * self.ratio + rs).any()):
            raise ValueError("query length exceeds original K length")
        pg = self._pages_cpu if pages is None else _cpu_i32(pages, "pages")
        if tuple(pg.shape) != self._pages_shape:
            raise ValueError("page table shape changed")
        # Only used entries need valid physical IDs; unused table cells may be -1.
        used = []
        for b, length in enumerate(kl.tolist()):
            needed = (length + self.page_size - 1) // self.page_size
            row = pg[b, :needed]
            if bool((row < 0).any()):
                raise ValueError("negative physical page ID in used table")
            used.extend(row.tolist())
        md = torch.zeros((1024,), dtype=torch.int32)
        if self.batch and self.rows:
            code = self._metadata(
                self.batch,
                self.cores,
                cu.data_ptr(),
                kl.data_ptr(),
                rs.data_ptr(),
                self.ratio,
                md.data_ptr(),
            )
            if code:
                raise ValueError(f"QLI schedule failed ({code})")
        self._max_page = max(used, default=-1)
        self._pages_cpu = pg.clone()
        self._lengths_cpu, self._cu_cpu, self._residual_cpu = (
            kl.clone(),
            cu.clone(),
            rs.clone(),
        )
        self._config.s2Size = int(kl.max()) if self.batch else 0
        self._config.s1Size = int((cu[1:] - cu[:-1]).max()) if self.batch else 0
        self._config.maxSeqlenQ = self._config.s1Size
        copies = [
            (self.cu_q, cu),
            (self.lengths, kl),
            (self.residual, rs),
            (self.metadata, md),
        ]
        if pages is not None:
            copies.append((self.pages, pg))
        for dst, src in copies:
            dst.copy_(src, non_blocking=False)

    def run(
        self,
        q,
        k,
        weights,
        q_scale,
        k_scale,
        *,
        candidates=None,
        out=None,
        candidate_out=None,
    ):
        """Enqueue INT8 QK/ReLU/head-reduction/topk on the current NPU stream.

        k: [physical_pages,page_size,128]; scales k: [physical_pages,page_size].
        Only physical page stride may be padded; q, weights and q_scale are
        contiguous [rows,32,128] / [rows,32]. Returns (indices,candidates_out).
        """
        output = self.indices if out is None else out
        candidate_output = (
            self.candidate_out if candidate_out is None else candidate_out
        )
        tensors = [
            (q, torch.int8, (self.rows, 32, 128), "q"),
            (weights, torch.float16, (self.rows, 32), "weights"),
            (q_scale, torch.float16, (self.rows, 32), "q_scale"),
            (output, torch.int32, (self.rows, 512), "out"),
        ]
        for value, dtype, shape, name in tensors:
            if (
                value.device != self.device
                or value.dtype != dtype
                or tuple(value.shape) != shape
                or not value.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be contiguous {dtype} {shape} on {self.device}"
                )
        if (
            k.dtype != torch.int8
            or k.device != self.device
            or k.ndim != 3
            or tuple(k.shape[1:]) != (self.page_size, 128)
            or k.stride(2) != 1
            or k.stride(1) != 128
            or k.stride(0) < self.page_size * 128
        ):
            raise ValueError("invalid paged K layout")
        if k.shape[0] <= self._max_page:
            raise ValueError("physical page ID exceeds K storage")
        if (
            k_scale.dtype != torch.float16
            or k_scale.device != self.device
            or tuple(k_scale.shape) != tuple(k.shape[:2])
            or k_scale.stride(1) != 1
            or k_scale.stride(0) < self.page_size
        ):
            raise ValueError("invalid K scale layout")
        for value, required, name in (
            (candidates, self.mode == 2, "candidates"),
            (candidate_output, self.mode == 1, "candidate_out"),
        ):
            if required and (
                value is None
                or value.device != self.device
                or value.dtype != torch.int32
                or tuple(value.shape) != (self.rows, 2048)
                or not value.is_contiguous()
            ):
                raise ValueError(f"{name} must be contiguous INT32 [rows,2048]")
        if self.mode != 2 and candidates is not None:
            raise ValueError("candidates require consumer mode")
        if self.mode != 1 and candidate_out is not None:
            raise ValueError("candidate_out requires source mode")
        if k.stride(0) > 0xFFFFFFFF or k_scale.stride(0) > 0xFFFFFFFF:
            raise ValueError("physical page stride exceeds ABI UINT32")

        # Outputs may be slices of a larger allocation (e.g. graph pools), but
        # must not overlap any live input, page metadata, or each other.
        def bounds(tensor):
            if tensor.numel() == 0:
                return 0, 0
            begin = tensor.data_ptr()
            extent = 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
            return begin, begin + extent * tensor.element_size()

        read = (
            q,
            k,
            weights,
            q_scale,
            k_scale,
            self.cu_q,
            self.lengths,
            self.residual,
            self.pages,
            self.metadata,
            candidates,
            self.workspace,
        )
        written = (output,) + ((candidate_output,) if self.mode == 1 else ())
        for pos, dst in enumerate(written):
            lo, hi = bounds(dst)
            for src in read + written[:pos]:
                if src is not None:
                    slo, shi = bounds(src)
                    if max(lo, slo) < min(hi, shi):
                        raise ValueError(
                            "QLI outputs must not alias input/workspace/output storage"
                        )
        self._config.keyStride0 = k.stride(0)
        self._config.keyDequantScaleStride0 = k_scale.stride(0)
        stream = torch.npu.current_stream(self.device)
        stream_id = int(stream.npu_stream)
        args = (
            q,
            k,
            weights,
            q_scale,
            k_scale,
            self.cu_q,
            self.lengths,
            self.residual,
            self.pages,
            self.metadata,
            candidates,
            output,
            candidate_output,
            self.workspace,
        )
        self._last_inputs = args
        # Raw C launches bypass dispatcher recording. Protect eager allocator
        # reuse; captured tensors additionally must live as long as the Graph.
        for tensor in args:
            if tensor is not None:
                tensor.record_stream(stream)
        if self.rows:
            self._launch(
                stream_id,
                self.cores,
                C.byref(self._config),
                *(tensor.data_ptr() if tensor is not None else 0 for tensor in args),
            )
        return output, candidate_output
