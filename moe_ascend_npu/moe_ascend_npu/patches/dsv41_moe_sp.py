"""MoE-local token sharding for attention DP4/TP2 and resident EP8.

Split the replicated attention input locally, gather over EP8, compute each
rank's experts, then reduce-scatter over EP8 and restore local rows over TP2.
The residual/mHC layout and expert weights do not change. SUM_LEN retains its
compact upstream path rather than padding an uneven prefill to four times M.
"""

import os

import torch


def topology_enabled(parallel):
    return (
        os.environ.get("MOE_DSV41_MOE_SP", "1") == "1"
        and parallel.tp_size == 8
        and parallel.attn_dp_size == 4
        and parallel.attn_tp_size == 2
        and parallel.attn_cp_size == 1
        and parallel.moe_ep_size == 8
        and parallel.moe_tp_size == 1
        and parallel.moe_dp_size == 1
    )


def enabled(parallel, batch):
    return (
        topology_enabled(parallel)
        and batch.dp_padding_mode is not None
        and batch.dp_padding_mode.is_max_len()
    )


def workspace(role, x, rows):
    from moe_ascend_npu.patches.dsv41_dp_buffers import row_buffer

    stream = torch.npu.current_stream(x.device).npu_stream
    return row_buffer(role, x.device, stream, x.shape[1], x.dtype).get(rows)


def run(
    layer,
    local,
    batch,
    *,
    input_ids=None,
    input_ids_global=None,
    return_moe_output=False,
):
    from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper as geometry
    from sglang.srt.runtime_context import get_forward, get_parallel

    parallel = get_parallel()
    rows = geometry.get_local_dp_buffer_len()
    if local.shape[0] != rows:
        raise ValueError("MoE SP requires the published local token rows")
    global_rows = rows * parallel.attn_dp_size
    if geometry.get_global_dp_buffer_len() != global_rows:
        raise ValueError("MoE SP requires equal padded DP token segments")
    # This is a model output; a later MoE call must not overwrite it.
    if rows == 0:
        return torch.empty_like(local)

    tp = parallel.attn_tp_size
    shard_rows = (rows + tp - 1) // tp
    padded_rows = shard_rows * tp
    start = parallel.attn_tp_rank * shard_rows
    owned_rows = max(0, min(shard_rows, rows - start))
    shard = local.narrow(0, min(start, rows), owned_rows)
    shard_input = shard
    if owned_rows != shard_rows:
        shard_input = workspace("moe_sp_padded_input", local, shard_rows)
        if owned_rows:
            shard_input[:owned_rows].copy_(shard)
        shard_input[owned_rows:].zero_()
    shared = None
    if owned_rows and getattr(layer.mlp, "shared_experts", None) is not None:
        shared = layer.mlp._forward_shared_experts(shard)

    # Rank order is DP0/TP0, DP0/TP1, DP1/TP0, ...; concatenating
    # these halves preserves the original global DP token order.
    gathered = workspace("gather", local, global_rows)
    if padded_rows == rows:
        parallel.tp_group.all_gather_into_tensor(gathered, shard_input)
    else:
        # HCCL requires equal payloads. Compact the communication-only holes
        # before routing, retaining the original DP stride and input-ID order.
        padded_gather = workspace(
            "moe_sp_padded_gather", local, padded_rows * parallel.attn_dp_size
        )
        parallel.tp_group.all_gather_into_tensor(padded_gather, shard_input)
        gathered.view(parallel.attn_dp_size, rows, -1).copy_(
            padded_gather.view(parallel.attn_dp_size, padded_rows, -1)[:, :rows]
        )
    with get_forward().scoped(mlp_reduce_scatter=True):
        partial = layer.mlp(
            gathered,
            batch,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
            skip_shared_experts=True,
            return_moe_output=False,
        )
    if padded_rows != rows:
        padded_partial = workspace(
            "moe_sp_padded_partial", local, padded_rows * parallel.attn_dp_size
        ).view(parallel.attn_dp_size, padded_rows, -1)
        padded_partial[:, :rows].copy_(partial.view(parallel.attn_dp_size, rows, -1))
        padded_partial[:, rows:].zero_()
        partial = padded_partial.view(-1, local.shape[1])
    shard_output = workspace("moe_sp_shard", local, shard_rows)
    parallel.tp_group.reduce_scatter_tensor(shard_output, partial)
    if shared is not None:
        # EP8 already completed the expert sum. Add the replicated shared
        # expert exactly once on its token shard, before restoring TP copies.
        shard_output[:owned_rows].add_(shared)
    output = torch.empty(
        (padded_rows, local.shape[1]), dtype=local.dtype, device=local.device
    )
    parallel.attn_tp_group.all_gather_into_tensor(output, shard_output)
    return output[:rows]
