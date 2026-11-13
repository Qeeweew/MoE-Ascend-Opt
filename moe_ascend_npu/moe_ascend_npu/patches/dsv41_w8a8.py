"""Target/draft dense projections and shared experts -> G256 W8A8.

Weights quantize as each local checkpoint matrix finishes loading. Only one
BF16 local matrix is staged; persistent parameters are INT8 from construction.
"""

from __future__ import annotations

import logging
import os
import weakref
from collections import Counter
from functools import wraps

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

logger = logging.getLogger(__name__)

_WO_A = weakref.WeakValueDictionary()
_SCRATCH = {}


def enabled():
    return os.environ.get("MOE_DSV41_W8A8") == "1"


def enabled_for(quant_config, prefix=""):
    if not enabled():
        return False
    # Keep target weights fixed when comparing the former BF16 exceptions.
    if "shared_experts" in prefix.split("."):
        return os.environ.get("MOE_DSV41_SHARED_W8A8", "1") == "1"
    if getattr(quant_config, "_moe_dsv41_is_draft", False):
        return os.environ.get("MOE_DSV41_DRAFT_W8A8", "1") == "1"
    return True


class QuantScratch:
    """One reusable quantization arena per stream, shared by every projection."""

    def __init__(self):
        self.q = self.scale = None
        # Captured graphs may still address an older generation after growth.
        self.retired = []
        self.captured = False

    def get(self, x):
        batched = x.ndim == 3
        m, k = x.shape[0], x.shape[-1]
        b = x.shape[1] if batched else 1
        count, groups = m * b * k, m * b * (k // 256)
        capturing = torch.npu.is_current_stream_capturing()
        if self.q is None or self.q.numel() < count:
            if capturing:
                raise RuntimeError("warm W8A8 scratch before Graph capture")
            if self.q is not None and self.captured:
                self.retired.append((self.q, self.scale))
            self.q = self.scale = None
            self.captured = False
            q = torch.empty(count, dtype=torch.int8, device=x.device)
            scale = torch.empty(count // 256, dtype=torch.float16, device=x.device)
            self.q, self.scale = q, scale
        self.captured |= capturing
        qshape = (b, m, k) if batched else (m, k)
        sshape = (b, k // 256, m) if batched else (k // 256, m)
        return self.q[:count].view(qshape), self.scale[:groups].view(sshape)


def scratch(x):
    key = (x.device.index, torch.npu.current_stream().npu_stream)
    if key not in _SCRATCH:
        _SCRATCH[key] = QuantScratch()
    return _SCRATCH[key].get(x)


class W8A8LinearMethod(UnquantizedLinearMethod):
    """Keep SGLang's checkpoint sharding and collectives around the new GEMM."""

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **attrs,
    ):
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            torch.int8,
            **attrs,
        )
        self.setup(layer, output_partition_sizes)

    def setup(self, layer, partitions):
        self.n, self.k = layer.weight.shape
        if self.k % 256 or self.n % 128:
            raise ValueError(f"W8A8 G256 requires K256/N128, got N{self.n}/K{self.k}")
        self.parts = tuple(partitions)
        self.loaded, self.pending = set(), None
        self.batches = 1
        self.layout = "NZ"
        layer.register_buffer(
            "w8a8_scale",
            torch.empty(
                (self.k // 256, self.n), dtype=torch.float16, device=layer.weight.device
            ),
            persistent=False,
        )
        original = layer.weight.weight_loader

        def load(param, value, *args, **kwargs):
            if self.pending is None:
                self.pending = torch.nn.Parameter(
                    torch.empty(
                        (self.n, self.k), device=param.device, dtype=torch.bfloat16
                    ),
                    requires_grad=False,
                )
                self.pending.__dict__.update(param.__dict__)
            result = original(self.pending, value, *args, **kwargs)
            shard = args[0] if args else kwargs.get("loaded_shard_id")
            if shard is None:
                self.loaded.update(range(len(self.parts)))
            else:
                if not isinstance(shard, int) or not 0 <= shard < len(self.parts):
                    raise ValueError(f"unknown W8A8 merged checkpoint shard: {shard}")
                self.loaded.add(shard)
            if len(self.loaded) == len(self.parts):
                from deepseek_v4_1_kernels.ops.w8a8 import (
                    fold_weight_scales_,
                    quantize_bf16_group,
                    w8a8_quant_rows,
                )

                quantize_bf16_group(
                    self.pending,
                    param,
                    layer.w8a8_scale,
                    K=self.k,
                    ROWS=w8a8_quant_rows(self.n),
                    GROUP_SIZE=256,
                )
                fold_weight_scales_(layer.w8a8_scale, group_size=256)
                self.pending = None
            return result

        layer.weight.weight_loader = load

    def process_weights_after_loading(self, layer):
        import torch_npu

        from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group

        if self.pending is not None or len(self.loaded) != len(self.parts):
            raise RuntimeError("incomplete W8A8 checkpoint matrix")
        if self.batches == 1:
            layer.weight.data = torch_npu.npu_format_cast(layer.weight.data, 29)
        else:
            # wo_a is read as a 3D checkpoint view by the official model.
            # Keep ND so that view remains a zero-copy operation.
            self.layout = "linear"
            _WO_A[layer.weight.data_ptr()] = layer
        self.op = W8A8Group(group_size=256, weight_layout=self.layout)

    def apply(self, layer, x, bias=None):
        shape = x.shape[:-1] + (self.n,)
        flat = x.reshape(-1, self.k)
        out = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
        return self.apply_into(layer, flat, out.view(-1, self.n), bias).view(shape)

    def apply_into(self, layer, x, output, bias=None):
        if x.numel() == 0:
            return output
        flat = x.reshape(-1, self.k)
        call = self.op.bind(
            flat,
            layer.weight,
            layer.w8a8_scale,
            out=output.view(-1, self.n),
            scratch=scratch(flat),
        )
        call()
        if bias is not None:
            output.add_(bias)
        return output

    def apply_with_addend(self, layer, x, addend, bias=None):
        return self.apply(layer, x, bias).add_(addend)

    def batched(self, layer, x):
        if x.shape[0] == 0:
            return x.new_empty((0, self.batches, self.n // self.batches))
        return self.op.bind(x, layer.weight, layer.w8a8_scale, scratch=scratch(x))()


def project_wo_a(x, weight):
    layer = _WO_A.get(weight.data_ptr())
    if layer is None:
        raise RuntimeError(
            "W8A8 wo_a weight was not finalized after checkpoint loading"
        )
    return layer.quant_method.batched(layer, x)


def apply():
    if not enabled():
        return
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM, MqaAttentionBase

    torch.npu.config.allow_internal_format = True

    original = MqaAttentionBase.__init__
    if getattr(original, "_dsv41_w8a8", False):
        return

    @wraps(original)
    def init(self, config, layer_id, quant_config, prefix, **kwargs):
        original(self, config, layer_id, quant_config, prefix, **kwargs)
        if self.is_dsv41 and enabled_for(quant_config):
            layer = self.wo_a
            # Upstream intentionally gives wo_a no FP8 quant method; its
            # forward reads the parameter directly for a batched contraction.
            layer.weight.data = torch.empty_like(layer.weight, dtype=torch.int8)
            method = W8A8LinearMethod()
            method.setup(layer, (layer.weight.shape[0],))
            method.batches = self.n_local_groups
            layer.quant_method = method

    init._dsv41_w8a8 = True
    MqaAttentionBase.__init__ = init

    original_post_load = DeepseekV4ForCausalLM.post_load_weights

    @wraps(original_post_load)
    def post_load(model, *args, **kwargs):
        result = original_post_load(model, *args, **kwargs)
        from sglang.srt.runtime_context import get_parallel

        summary = get_parallel().tp_rank == 0 and logger.isEnabledFor(logging.INFO)
        if not summary and not logger.isEnabledFor(logging.DEBUG):
            return result
        totals, seen = Counter(), set()
        for name, tensor in (*model.named_parameters(), *model.named_buffers()):
            if tensor.device.type != "npu":
                continue
            storage = tensor.untyped_storage()
            if storage.data_ptr() in seen:
                continue
            seen.add(storage.data_ptr())
            category = (
                "routed_mxfp4"
                if any(f".experts.{field}" in name for field in
                       ("gate_up_packed", "gate_up_scales", "down_packed", "down_scales"))
                else "g256_scales"
                if name.endswith("w8a8_scale")
                else "dense_int8"
                if tensor.dtype == torch.int8
                else str(tensor.dtype)
            )
            totals[category] += storage.nbytes()
        if summary:
            logger.info(
                "V4.1 NPU resident weights: %.2f GiB (MXFP4 experts %.2f GiB, INT8 dense %.2f GiB)",
                sum(totals.values()) / 2**30,
                totals["routed_mxfp4"] / 2**30,
                totals["dense_int8"] / 2**30,
            )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "W8A8 resident weights GiB by storage: %s; total=%.3f; allocated=%.3f reserved=%.3f",
                {k: round(v / 2**30, 4) for k, v in totals.items()},
                sum(totals.values()) / 2**30,
                torch.npu.memory_allocated() / 2**30,
                torch.npu.memory_reserved() / 2**30,
            )
        return result

    DeepseekV4ForCausalLM.post_load_weights = post_load
