"""Independent numerical references and fixtures for attention."""

from __future__ import annotations

import torch


def attention_data(mode, batch, total, max_seq, case, qlens):
    ratio = 1 if mode == "c1" else 2
    per_batch = max_seq // 128
    blocks = batch * per_batch
    q = torch.randn(total, 64, 512).bfloat16()
    kv = (torch.randn(blocks, 128, 1, 512) * 0.3).bfloat16()
    cmp = (torch.randn(blocks, 128 // ratio, 1, 512) * 0.3).bfloat16()
    tables = torch.randperm(blocks).int().reshape(batch, per_batch)
    cmp_tables = torch.randperm(blocks).int().reshape(batch, per_batch)
    cu = torch.tensor(
        [0] + list(torch.tensor(qlens).cumsum(0).tolist()), dtype=torch.int32
    )
    lengths = torch.tensor(
        [max(n, min(max_seq, 129 + b * 31)) for b, n in enumerate(qlens)],
        dtype=torch.int32,
    )
    if case == "empty":
        lengths.zero_()
    if case == "short":
        lengths = torch.tensor(qlens, dtype=torch.int32)
    if case == "full":
        lengths.fill_(max_seq)
    cmplen = lengths // ratio
    residual = lengths % ratio
    window = torch.zeros(total, 1, dtype=torch.int32)
    if case == "narrow":
        window[:, 0] = torch.arange(total) % 16 + 1
    indices = torch.full((total, 1, 512), -1, dtype=torch.int32)
    for b in range(batch):
        for token in range(int(cu[b]), int(cu[b + 1])):
            count = min(512, int(cmplen[b]))
            values = torch.randperm(int(cmplen[b]))[:count].int()
            if case == "duplicate" and count:
                values[::2] = 0
            if case == "padding":
                values = values[: count // 2]
            indices[token, 0, : len(values)] = values
    sinks = torch.randn(64)
    if case == "sinks":
        sinks[::2] = 100
        sinks[1::2] = -100
    args = [q, kv, tables, cu, lengths, sinks, window]
    if mode != "swa":
        args = [
            q,
            kv,
            cmp,
            indices,
            tables,
            cmp_tables,
            cu,
            lengths,
            cmplen,
            residual,
            window,
            sinks,
        ]
    return args


def attention_oracle(mode, args):
    if mode == "swa":
        q, kv, table, cu, lengths, sinks, window = args
    else:
        (
            q,
            kv,
            cmp,
            indices,
            table,
            cmp_table,
            cu,
            lengths,
            cmplen,
            residual,
            window,
            sinks,
        ) = args
    result = torch.empty_like(q)
    ratio = 1 if mode == "c1" else 2
    for b in range(len(lengths)):
        n = int(cu[b + 1] - cu[b])
        for j in range(n):
            t = int(cu[b]) + j
            right = max(0, int(lengths[b]) - n + j + 1)
            visible = min(128, right)
            if int(window[t, 0]) > 0:
                visible = min(visible, int(window[t, 0]))
            rows = [
                kv[int(table[b, p // 128]), p % 128, 0]
                for p in range(right - visible, right)
            ]
            if mode != "swa":
                cutoff = (
                    max(0, int(cmplen[b]) * ratio + int(residual[b]) - n + j + 1)
                    // ratio
                )
                count = min(512, int(cmplen[b]), cutoff)
                for index in indices[t, 0, :count].tolist():
                    if 0 <= index < cutoff:
                        rows.append(
                            cmp[
                                int(cmp_table[b, index // (128 // ratio)]),
                                index % (128 // ratio),
                                0,
                            ]
                        )
            if not rows:
                result[t].zero_()
                continue
            values = torch.stack(rows).float()
            scores = q[t].float() @ values.T * (512**-0.5)
            p = torch.cat([scores, sinks[:, None]], 1).softmax(-1)[:, :-1]
            result[t] = (p @ values).bfloat16()
    return result
