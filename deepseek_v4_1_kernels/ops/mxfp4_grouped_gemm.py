"""Prepared local MXFP4 x FP16 GMM; current stream, stable Graph workspace."""

from deepseek_v4_1_kernels.runtime.ascendflow import load_kernel


class MXFP4SwiGLU:
    """FP16 [gate,up,pad] -> [activation,zeros]; arithmetic stays in FP32 UB.

    Padded artifacts require logical_d matching their offline D specialization.
    """

    def __init__(self, runtime, library, *, logical_d=None, limit=10.0):
        self.kernel = load_kernel(runtime, library, "mxfp4_swiglu")
        specs = {item["name"]: item for item in self.kernel.metadata["tensors"]}
        self.input_width = specs["GateUp"]["shape"][1]
        self.output_width = specs["Y"]["shape"][1]
        self.d = self.output_width if logical_d is None else logical_d
        if (
            type(self.d) is not int
            or self.d <= 0
            or self.d % 32
            or 2 * self.d > self.input_width
            or self.d > self.output_width
        ):
            raise ValueError("logical activation width must fit the compiled storage")
        self.limit = float(limit)

    def bind(self, gate_up, *, out):
        return self.kernel.bind(GateUp=gate_up, Y=out)

    def __call__(self, gate_up, *, out=None):
        if out is None:
            out = gate_up.new_empty((gate_up.shape[0], self.output_width))
        self.kernel(GateUp=gate_up, Y=out)
        return out


class MXFP4GroupedGemm:
    """One precompiled E/K/N policy, with dynamic capacity and device group ends.

    P/S2 are the plain GEMM's v2 packed payloads stacked on the expert axis.
    GroupList is device int64 cumulative exclusive ends, without a leading 0.
    The caller guarantees 0 <= ends[0] <= ... <= ends[-1] <= capacity.
    Empty experts are skipped; unused output capacity is zero. No host readback,
    implicit packing, dtype conversion, communication or compilation occurs.
    """

    def __init__(
        self, runtime, library, *, logical_k=None, logical_n=None, metadata=False
    ):
        self.uses_metadata = bool(metadata)
        entry = "mxfp4_grouped_gemm_metadata" if metadata else "mxfp4_grouped_gemm"
        self.kernel = load_kernel(runtime, library, entry)
        self._metadata_by_stream = {}
        specs = {item["name"]: item for item in self.kernel.metadata["tensors"]}
        if "Active" in specs:
            raise ValueError("rebuild grouped GEMM without the obsolete plan ABI")
        self.experts = specs["P"]["shape"][0]
        self.storage_k = specs["A"]["shape"][1]
        self.storage_n = specs["C"]["shape"][1]
        self.k = self.storage_k if logical_k is None else logical_k
        self.n = self.storage_n if logical_n is None else logical_n
        if (
            type(self.k) is not int
            or type(self.n) is not int
            or not 0 < self.k <= self.storage_k
            or self.k % 32
            or not 0 < self.n <= self.storage_n
            or self.n % 16
        ):
            raise ValueError(
                "logical K/N must fit the compiled storage in group32/fractal16 units"
            )

    def bind(self, x, packed, scales, group_list=None, *, out, metadata=None):
        """Bind aligned tensors; supplied routing metadata launches only GEMM."""
        if self.k != self.storage_k or self.n != self.storage_n:
            raise ValueError(
                "bind requires aligned tensors; use the normal call for logical padding"
            )
        if metadata is not None:
            self._check_metadata(metadata, x.device, group_list)
            return self.kernel.bind(A=x, P=packed, S2=scales, Metadata=metadata, C=out)
        if not self.uses_metadata:
            return self.kernel.bind(
                A=x, P=packed, S2=scales, GroupList=group_list, C=out
            )
        # Separate bound calls own separate tables, including when they execute
        # concurrently. Every stream gets its own table and compiled binding.
        bindings = {}

        def invoke():
            import torch

            key = torch.npu.current_stream(x.device).npu_stream
            if key not in bindings:
                metadata = group_list.new_empty((4 * (self.experts + 1),))
                call = self.kernel.bind(
                    A=x, P=packed, S2=scales, Metadata=metadata, C=out
                )
                bindings[key] = (metadata, call)
            metadata, call = bindings[key]
            self._generate_metadata(group_list, x.shape[0], metadata)
            call()

        # Validate both signatures and preallocate outside capture on this stream.
        self._check_group_list(group_list, x.device)
        from deepseek_v4_1_kernels.runtime.native import require_disjoint

        require_disjoint((group_list,), (x, packed, scales, out))
        import torch

        metadata = group_list.new_empty((4 * (self.experts + 1),))
        bindings[torch.npu.current_stream(x.device).npu_stream] = (
            metadata,
            self.kernel.bind(A=x, P=packed, S2=scales, Metadata=metadata, C=out),
        )
        return invoke

    def _check_group_list(self, group_list, device):
        import torch

        from deepseek_v4_1_kernels.runtime.native import check_tensor

        check_tensor(group_list, torch.int64, (self.experts,), device, "GroupList")

    def _generate_metadata(self, group_list, capacity, metadata):
        import torch

        if not hasattr(torch.ops.dsv41, "mxfp4_metadata"):
            raise RuntimeError(
                "supply router metadata or rebuild native component mxfp4_metadata"
            )
        torch.ops.dsv41.mxfp4_metadata(group_list, metadata, capacity)

    def _check_metadata(self, metadata, device, group_list=None):
        import torch

        from deepseek_v4_1_kernels.runtime.native import check_tensor

        if not self.uses_metadata or group_list is not None:
            raise ValueError(
                "supplied metadata requires the metadata entry and no GroupList"
            )
        check_tensor(
            metadata, torch.int64, (4 * (self.experts + 1),), device, "metadata"
        )

    def _routing(self, x, group_list, metadata):
        if metadata is not None:
            self._check_metadata(metadata, x.device, group_list)
            return metadata
        return (
            self._prepare_metadata(group_list, x) if self.uses_metadata else group_list
        )

    def _prepare_metadata(self, group_list, x):
        import torch

        self._check_group_list(group_list, x.device)
        key = (x.device, torch.npu.current_stream(x.device).npu_stream)
        if key not in self._metadata_by_stream:
            self._metadata_by_stream[key] = group_list.new_empty(
                (4 * (self.experts + 1),)
            )
        metadata = self._metadata_by_stream[key]
        self._generate_metadata(group_list, x.shape[0], metadata)
        return metadata

    def __call__(self, x, packed, scales, group_list=None, *, out=None, metadata=None):
        if self.uses_metadata and group_list is not None:
            from deepseek_v4_1_kernels.runtime.native import require_disjoint

            require_disjoint((group_list,), (x, packed, scales, out))
        routing = self._routing(x, group_list, metadata)
        return self._compute(x, packed, scales, routing, out=out)

    def _compute(self, x, packed, scales, routing, *, out=None):
        if tuple(x.shape[1:]) != (self.k,):
            raise ValueError(
                "activation K differs from the prepared logical projection"
            )
        # Torch allocations in capture belong to its stable Graph memory pool.
        # The aligned path creates no extra activation/output tensor.
        if self.k != self.storage_k:
            import torch.nn.functional as F

            x = F.pad(x, (0, self.storage_k - self.k))
        if out is None:
            out = x.new_empty((x.shape[0], self.n))
        inputs = {"Metadata" if self.uses_metadata else "GroupList": routing}
        if self.n == self.storage_n:
            self.kernel(A=x, P=packed, S2=scales, C=out, **inputs)
        else:
            padded = x.new_empty((x.shape[0], self.storage_n))
            self.kernel(A=x, P=packed, S2=scales, C=padded, **inputs)
            out.copy_(padded[:, : self.n])
        return out


class MXFP4LocalExperts:
    """Two prepared GMMs and the DSv4.1 clipped SiLU, in sorted local row order.

    The two weight pairs are (P,S2). GMM1 columns are [gate_local,up_local];
    GMM2 returns this rank's down-projection contribution. EP combine and TP
    all-reduce belong to the caller. All expert arithmetic uses FP16 operands,
    FP32 GEMM accumulation, and FP32 activation statistics.
    """

    def __init__(
        self,
        gate_up,
        down,
        gate_up_weight,
        down_weight,
        *,
        limit=10.0,
        activation_op=None,
    ):
        if (
            gate_up.experts != down.experts
            or gate_up.k != down.n
            or gate_up.n != 2 * down.k
            or gate_up.uses_metadata != down.uses_metadata
            or limit <= 0
        ):
            raise ValueError(
                "inconsistent local gate/up/down geometry or activation limit"
            )
        self.gate_up, self.down = gate_up, down
        self.gate_up_weight, self.down_weight = gate_up_weight, down_weight
        self.limit = float(limit)
        aligned_boundaries = gate_up.k == gate_up.storage_k and down.n == down.storage_n
        if activation_op is None:
            from deepseek_v4_1_kernels.paths import ROOT

            if self.limit != 10.0:
                raise ValueError(
                    "custom clamp requires an explicitly compiled activation_op"
                )
            key = str(down.k)
            if aligned_boundaries and gate_up.n != gate_up.storage_n:
                key += f"-in{gate_up.storage_n}-out{down.storage_k}"
            activation_op = MXFP4SwiGLU(
                gate_up.kernel.runtime,
                ROOT / "build/af/mxfp4_swiglu" / key / "mxfp4_swiglu.so",
                logical_d=down.k,
            )
        if activation_op.d != down.k or activation_op.limit != self.limit:
            raise ValueError("activation geometry/clamp differs from the local experts")
        self.activation_op = activation_op
        self.padded_intermediates = (
            aligned_boundaries
            and (gate_up.n != gate_up.storage_n or down.k != down.storage_k)
            and (
                activation_op.input_width == gate_up.storage_n
                and activation_op.output_width == down.storage_k
            )
        )
        if not self.padded_intermediates and (
            activation_op.input_width != gate_up.n
            or activation_op.output_width != down.k
        ):
            raise ValueError("activation storage must match the two GEMM projections")

    def __call__(
        self,
        x,
        group_list=None,
        *,
        gate_up=None,
        activation=None,
        out=None,
        metadata=None,
    ):
        import torch

        if x.dtype != torch.float16:
            raise ValueError("local MXFP4 experts require explicit FP16 input")
        if self.gate_up.uses_metadata:
            from deepseek_v4_1_kernels.runtime.native import require_disjoint

            require_disjoint(
                (group_list, metadata),
                (x, *self.gate_up_weight, *self.down_weight, gate_up, activation, out),
            )
        routing = self.gate_up._routing(x, group_list, metadata)
        if self.padded_intermediates:
            from deepseek_v4_1_kernels.runtime.native import (
                check_tensor,
                require_disjoint,
            )

            for tensor, width, name in (
                (gate_up, self.gate_up.n, "gate_up"),
                (activation, self.down.k, "activation"),
            ):
                if tensor is not None:
                    check_tensor(
                        tensor, torch.float16, (x.shape[0], width), x.device, name
                    )
            require_disjoint(
                (gate_up, activation, out),
                (x, *self.gate_up_weight, *self.down_weight, routing),
            )
            # Keep the existing optional logical intermediate buffers observable.
            # The default path writes physical widths directly, without crop/pad.
            gu = x.new_empty((x.shape[0], self.gate_up.storage_n))
            self.gate_up.kernel(
                A=x,
                P=self.gate_up_weight[0],
                S2=self.gate_up_weight[1],
                C=gu,
                **{"Metadata" if self.gate_up.uses_metadata else "GroupList": routing},
            )
            if gate_up is not None:
                gate_up.copy_(gu[:, : self.gate_up.n])
            act = self.activation_op(gu)
            if activation is not None:
                activation.copy_(act[:, : self.down.k])
            if out is None:
                out = x.new_empty((x.shape[0], self.down.n))
            self.down.kernel(
                A=act,
                P=self.down_weight[0],
                S2=self.down_weight[1],
                C=out,
                **{"Metadata" if self.down.uses_metadata else "GroupList": routing},
            )
            return out
        gate_up = self.gate_up._compute(x, *self.gate_up_weight, routing, out=gate_up)
        activation = self.activation_op(gate_up, out=activation)
        return self.down._compute(activation, *self.down_weight, routing, out=out)
