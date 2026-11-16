"""Stable pinned contexts and ordered CPU work on Ascend streams/Graphs."""

from threading import Lock

import torch
import torch_npu

_managers = {}
_manager_lock = Lock()


def callback_manager(stream, device):
    key = (int(device), int(stream))
    with _manager_lock:
        if key not in _managers:
            _managers[key] = torch.classes.nanovllm.NpuCallbackManager(
                int(stream), int(device)
            )
        return _managers[key]


class CPUBridge:
    def __init__(self, handle):
        self.handle = handle
        self.contexts = {}
        self.eager_contexts = {}

    def context(self, x, ids):
        stream = int(torch_npu.npu.current_stream(x.device).npu_stream)
        key = (x.device.index, stream, x.shape[0], ids.shape[1], x.dtype)
        if key in self.contexts:
            return self.contexts[key]
        base = (x.device.index, stream, ids.shape[1], x.dtype)
        previous = self.eager_contexts.get(base)
        capturing = torch_npu.npu.is_current_stream_capturing()
        if previous is not None and previous[0] == x.shape[0]:
            context = previous[1]
        else:
            if previous is not None and not capturing:
                # Raw C callbacks and DMA borrow these addresses until the
                # completion event after H2D. Never evict captured contexts.
                previous[2].synchronize()
                del self.eager_contexts[base]
                previous = None
            callback_manager(stream, x.device.index)
            code = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}[x.dtype]
            context = torch.classes.nanovllm.MXFP4MoEContext(
                self.handle, x.shape[0], ids.shape[1], code
            )
        if capturing:
            self.contexts[key] = context
            if previous is not None and previous[1] is context:
                del self.eager_contexts[base]
        elif previous is None:
            self.eager_contexts[base] = (x.shape[0], context, torch_npu.npu.Event())
        return context

    def record_use(self, context, device):
        if not torch.npu.is_current_stream_capturing():
            for _, cached, event in self.eager_contexts.values():
                if cached is context:
                    event.record(torch.npu.current_stream(device))
                    break

    def apply(self, x, ids, weights):
        context = self.context(x, ids)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        torch.ops.nanovllm.mxfp4_moe_npu_out(
            x.contiguous(), ids, weights, context, out
        )
        self.record_use(context, x.device)
        return out

    def start(self, x, ids, weights):
        context = self.context(x, ids)
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        torch.ops.nanovllm.mxfp4_moe_npu_start(x.contiguous(), ids, weights, context)
        return context, out, x.dtype

    def finish(self, ticket):
        context, out, dtype = ticket
        torch.ops.nanovllm.mxfp4_moe_npu_wait_out(out, context)
        self.record_use(context, out.device)
        return out.to(dtype)
