"""MoE-local token sharding for attention DP4/TP2 and resident EP8.

Split the replicated attention input locally, gather over EP8, compute each
rank's experts, then reduce-scatter over EP8 and restore local rows over TP2.
The residual/mHC layout and expert weights do not change. SUM_LEN retains its
compact upstream path rather than padding an uneven prefill to four times M.
"""

import os

import torch


def enabled(parallel, batch):
    return (
        os.environ.get("MOE_DSV41_MOE_SP", "1") == "1"
        and parallel.tp_size == 8
        and parallel.attn_dp_size == 4
        and parallel.attn_tp_size == 2
        and parallel.attn_cp_size == 1
        and parallel.moe_ep_size == 8
        and parallel.moe_tp_size == 1
        and parallel.moe_dp_size == 1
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
    if local.shape[0] != rows or rows % parallel.attn_tp_size:
        raise ValueError("MoE SP requires attention-TP-aligned local token rows")
    global_rows = rows * parallel.attn_dp_size
    if geometry.get_global_dp_buffer_len() != global_rows:
        raise ValueError("MoE SP requires equal padded DP token segments")
    # This is a model output; a later MoE call must not overwrite it.
    output = torch.empty_like(local)
    if rows == 0:
        return output

    shard_rows = rows // parallel.attn_tp_size
    shard_input = local.narrow(0, parallel.attn_tp_rank * shard_rows, shard_rows)
    shared = None
    if getattr(layer.mlp, "shared_experts", None) is not None:
        shared = layer.mlp._forward_shared_experts(shard_input)

    # Rank order is DP0/TP0, DP0/TP1, DP1/TP0, ...; concatenating
    # these halves preserves the original global DP token order.
    gathered = workspace("gather", local, global_rows)
    parallel.tp_group.all_gather_into_tensor(gathered, shard_input)
    with get_forward().scoped(mlp_reduce_scatter=True):
        partial = layer.mlp(
            gathered,
            batch,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
            skip_shared_experts=True,
            return_moe_output=False,
        )
    shard_output = workspace("moe_sp_shard", local, shard_rows)
    parallel.tp_group.reduce_scatter_tensor(shard_output, partial)
    if shared is not None:
        # EP8 already completed the expert sum. Add the replicated shared
        # expert exactly once on its token shard, before restoring TP copies.
        shard_output.add_(shared)
    parallel.attn_tp_group.all_gather_into_tensor(output, shard_output)
    return output
