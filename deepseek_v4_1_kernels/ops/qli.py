"""910B INT8 query/key lightning indexer. No registration or implicit build.

The plan owns scratch and fixed-address outputs. It can upload CPU sequence
metadata or borrow the serving backend's live device tensors. Query ranges
are derived inside the kernel; there is no host scheduling table. Keep the
plan and captured input tensors alive with the Graph.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import load_library, record_inputs


@dataclass
class _Tiling:
    bSize: int
    n2Size: int
    gSize: int
    s1Size: int
    s2Size: int
    sparseCount: int
    usedCoreNum: int
    blockSize: int
    maxBlockNumPerBatch: int
    sparseMode: int
    cmpRatio: int
    returnValue: int
    maxSeqlenQ: int
    keyStride0: int
    keyDequantScaleStride0: int
    quantMode: int
    candidateMode: int
    candidateTopkBlocks: int
    candidateBlockSize: int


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
        self._library = load_library(native_library_path(directory=library_dir))
        self._launch = self._library.qli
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
        # Keep captured addresses fixed while uploading all sequence metadata
        # in one transfer. Align each view to 128 bytes for the native ABI.
        shapes = {
            "cu_q": (self.batch + 1,),
            "lengths": (self.batch,),
            "residual": (self.batch,),
            "pages": self._pages_shape,
        }
        offsets, size = {}, 0
        for name, shape in shapes.items():
            size = (size + 31) // 32 * 32
            count = 1
            for dimension in shape:
                count *= dimension
            offsets[name] = (size, count)
            size += count
        self._upload_cpu = torch.zeros(size, dtype=torch.int32, pin_memory=True)
        self._upload_npu = torch.empty(size, dtype=torch.int32, device=self.device)
        self._host_metadata = {}
        for name, shape in shapes.items():
            begin, count = offsets[name]
            self._host_metadata[name] = self._upload_cpu[
                begin : begin + count
            ].view(shape)
            setattr(self, name, self._upload_npu[begin : begin + count].view(shape))
        self._control_size = offsets["pages"][0]
        self._bound_metadata = False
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

        One packed copy is blocking on the calling stream. The plan owns its
        pinned staging buffer. All previous runs/replays reading this metadata
        must have completed before this call. Synchronization between
        independent streams is the caller's job; no global sync is inserted.
        ``rows`` and request count stay fixed; request row partitions may change.
        """
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("update metadata outside Graph capture")
        if self._bound_metadata:
            raise RuntimeError("bound device metadata must be updated by its owner")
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
        for name, value in (("cu_q", cu), ("lengths", kl), ("residual", rs)):
            self._host_metadata[name].copy_(value)
        if pages is not None:
            self._host_metadata["pages"].copy_(pg)
        count = self._upload_cpu.numel() if pages is not None else self._control_size
        self._upload_npu[:count].copy_(self._upload_cpu[:count], non_blocking=False)

    def bind_metadata(self, cu_q, lengths, pages, *, residual, page_count):
        """Use caller-owned device metadata, without host reads or a schedule.

        Bind before capture and keep these tensors alive with the plan. The
        owner updates them in stream order and guarantees valid Cu, causal
        lengths, residuals and page IDs in [0, page_count). No data-dependent
        host validation is performed; the serving allocator owns those bounds.
        """
        if torch.npu.is_current_stream_capturing() or self._last_inputs:
            raise RuntimeError("bind device metadata before Graph capture")
        if type(page_count) is not int or page_count < 1:
            raise ValueError("page_count must be positive")
        for value, shape, name in (
            (cu_q, (self.batch + 1,), "cu_q"),
            (lengths, (self.batch,), "lengths"),
            (residual, (self.batch,), "residual"),
            (pages, self._pages_shape, "pages"),
        ):
            if (
                value.device != self.device
                or value.dtype != torch.int32
                or tuple(value.shape) != shape
                or not value.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be contiguous INT32 {shape} on {self.device}"
                )
        self.cu_q, self.lengths, self.residual, self.pages = cu_q, lengths, residual, pages
        self._max_page = page_count - 1
        self._bound_metadata = True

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
            candidates,
            output,
            candidate_output,
            self.workspace,
        )
        # Captured tensors must live as long as the Graph; eager stream
        # lifetimes are recorded inside the extension.
        record_inputs(self, args, stream, attribute="_last_inputs")
        if self.rows:
            self._launch(
                self.cores,
                astuple(self._config),
                *args,
            )
        return output, candidate_output
