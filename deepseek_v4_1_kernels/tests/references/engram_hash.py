"""Independent numerical references and fixtures for engram_hash."""

from __future__ import annotations

import torch


def oracle_hash(ids, positions, cu, slots, history, active, p):
    result = torch.empty((2, len(ids), 24), dtype=torch.int64)
    for b, slot in enumerate(slots.tolist()):
        for t in range(int(cu[b]), int(cu[b + 1])):
            off = t - int(cu[b])
            values, blocked = (
                [],
                not bool(active[t]) or slot < 0 or slot >= len(history),
            )
            for shift in range(4):
                token = (
                    (
                        int(ids[t - shift])
                        if shift <= off
                        else int(history[slot, 3 - (shift - off)])
                    )
                    if slot >= 0
                    else 0
                )
                blocked = (
                    blocked
                    or int(positions[t]) < shift
                    or token < 0
                    or token >= len(p["token_map"])
                    or token == p["image_id"]
                    or token >= 1_000_000
                )
                values.append(
                    int(p["pad_id"]) if blocked else int(p["token_map"][token])
                )
            for layer in range(2):
                rolling = values[0] * int(p["multipliers"][layer, 0])
                for shift in range(1, 4):
                    rolling ^= values[shift] * int(p["multipliers"][layer, shift])
                    for head in range(8):
                        col = (shift - 1) * 8 + head
                        result[layer, t, col] = rolling % int(
                            p["primes"][layer, shift - 1, head]
                        ) + int(p["offsets"][layer, col])
    return result


def oracle_commit(ids, cu, slots, accepted, history):
    result = history.clone()
    for b, slot in enumerate(slots.tolist()):
        n = int(accepted[b])
        if slot >= 0 and n:
            seq = torch.cat([history[slot, :3], ids[int(cu[b]) : int(cu[b]) + n]])
            result[slot, :3] = seq[-3:]
            result[slot, 3:] = 0
    return result


def oracle_gate(x, kv, qw, kw, active):
    h = x.float()
    rows, branches, hidden = x.shape
    key = kv[:, : branches * hidden].reshape(rows, branches, hidden).float()
    value = kv[:, branches * hidden :].float()
    rstd = torch.rsqrt(h.square().mean(-1) + 1e-20) * torch.rsqrt(
        key.square().mean(-1) + 1e-20
    )
    dot = (h * (qw.float() * kw.float()) * key).sum(-1) * rstd * (hidden**-0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    gate = gate.masked_fill(~active.bool()[:, None], 0)
    return (h + gate[:, :, None] * value[:, None, :]).bfloat16()
