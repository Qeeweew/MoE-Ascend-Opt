"""Independent compressed-payload accounting; no timing or device imports."""

import math
import numpy as np


def route_counts(batch, active, experts, topk=6):
    if not topk <= active <= min(experts, batch * topk):
        raise ValueError("active experts must be between top-k and route count")
    return np.bincount(np.arange(batch * topk) % active, minlength=experts)


def weight_traffic(counts, k, n, bm, *, scale_bytes=2):
    """Exact packed-code/scale bytes issued by complete K/N tiles, no padding."""
    code_per_expert, scale_per_expert = k * n // 2, k * n // 32 * scale_bytes
    active = int(np.count_nonzero(counts))
    visits = sum((int(c) + bm - 1) // bm for c in counts)
    return dict(
        unique_code_bytes=active * code_per_expert,
        unique_scale_bytes=active * scale_per_expert,
        unique_weight_bytes=active * (code_per_expert + scale_per_expert),
        issued_code_bytes=visits * code_per_expert,
        issued_scale_bytes=visits * scale_per_expert,
        issued_weight_bytes=visits * (code_per_expert + scale_per_expert),
        expert_tile_visits=visits,
    )


def panel_weight_traffic(counts, k, n, bm, params, *, scale_bytes=2):
    """Include scale groups shared by the two AIVs at an unaligned K split."""
    result = weight_traffic(counts, k, n, bm, scale_bytes=scale_bytes)
    sk, bn = params["STEP_K"], params["BN"]
    width = params.get("PACK_N", min(bn, 128))
    parts = bn // width
    split_n = parts % 2 == 0
    rows = sk if split_n else sk // 2
    local_parts = parts // 2 if split_n else parts
    issued_scales = (
        result["expert_tile_visits"]
        * (k // sk)
        * (n // bn)
        * 2
        * local_parts
        * math.ceil(rows / 32)
        * width
        * scale_bytes
    )
    result.update(
        issued_scale_bytes=issued_scales,
        issued_weight_bytes=result["issued_code_bytes"] + issued_scales,
    )
    return result
