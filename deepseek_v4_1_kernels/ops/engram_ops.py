"""V4.1 n-gram IDs/history and original-basis Engram gate, all on device.

Projection remains an explicit BF16 GEMM boundary. Imports never build kernels.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import native_library_path
from deepseek_v4_1_kernels.runtime.native import (
    check_tensor as _tensor,
)
from deepseek_v4_1_kernels.runtime.native import load_library, record_inputs
from deepseek_v4_1_kernels.runtime.native import (
    require_disjoint as _disjoint,
)


class EngramOps:
    """Caller-owned tensors/streams; retain them for the whole captured Graph."""

    def __init__(self, *, library=None, device="npu:0"):
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError("requires NPU")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.library = load_library(native_library_path(library))

    def _launch(self, name, tensors, blocks, *integers):
        stream = torch.npu.current_stream(self.device)
        record_inputs(self, tensors, stream)
        getattr(self.library, f"engram_{name}")(
            min(40, blocks),
            *tensors,
            *integers,
        )

    def hash(self, ids, positions, cu, slots, history, active, parameters, *, out=None):
        """Read history without modifying it; return INT64 [2,T,24] layer-major.

        ids INT32[T], positions INT64[T], cu INT32[B+1], slots INT32[B],
        history INT32[S,8] (first3 oldest-first, last5 zero padding), active INT32[T].
        Unique live slots, valid monotonic cu and consecutive per-request positions
        are caller contracts. Each hash uses only its request's accepted history.
        """
        rows, batch = ids.numel(), slots.numel()
        _tensor(ids, torch.int32, (rows,), self.device, "ids")
        _tensor(positions, torch.int64, (rows,), self.device, "positions")
        _tensor(cu, torch.int32, (batch + 1,), self.device, "cu")
        _tensor(slots, torch.int32, (batch,), self.device, "slots")
        if history.ndim != 2 or history.shape[1] != 8:
            raise ValueError("history must be padded [slots,8], first3 oldest-first")
        _tensor(history, torch.int32, history.shape, self.device, "history")
        _tensor(active, torch.int32, (rows,), self.device, "active")
        if parameters.device != self.device:
            raise ValueError("hash parameters belong to another device")
        if out is None:
            out = torch.empty((2, rows, 24), device=self.device, dtype=torch.int64)
        _tensor(out, torch.int64, (2, rows, 24), self.device, "out")
        args = (
            ids,
            positions,
            cu,
            slots,
            history,
            active,
            parameters.token_map,
            parameters.multipliers,
            parameters.primes,
            parameters.offsets,
            out,
        )
        _disjoint((out,), args[:-1])
        if rows:
            self._launch(
                "hash",
                args,
                rows * 2,
                rows,
                batch,
                history.shape[0],
                parameters.token_map.numel(),
                parameters.pad_id,
                parameters.image_id,
                parameters.mm_shift,
            )
        return out

    def commit(self, ids, cu, slots, accepted, history):
        """Commit accepted query prefixes, excluding bonus; n=0 leaves a slot alone.

        All hashes/readers must precede commit on this stream. Live slots must be
        distinct, and 0<=accepted[b]<=cu[b+1]-cu[b]. No host sync or .item().
        Padded slots -1 are skipped. The five padding lanes are zeroed on writes.
        """
        rows, batch = ids.numel(), slots.numel()
        _tensor(ids, torch.int32, (rows,), self.device, "ids")
        _tensor(cu, torch.int32, (batch + 1,), self.device, "cu")
        _tensor(slots, torch.int32, (batch,), self.device, "slots")
        _tensor(accepted, torch.int32, (batch,), self.device, "accepted")
        if history.ndim != 2 or history.shape[1] != 8:
            raise ValueError("history must be padded [slots,8]")
        _tensor(history, torch.int32, history.shape, self.device, "history")
        args = (ids, cu, slots, accepted, history)
        _disjoint((history,), args[:-1])
        if batch:
            self._launch("commit", args, batch, rows, batch, history.shape[0])
        return history

    def gate(self, hidden, kv, q_weight, k_weight, active, *, out=None):
        """BF16 [T,B,D] + projected BF16 [T,(B+1)*D], per-branch FP32 RMS/dot.

        q/k_weight BF16[B,D], active INT32[T]. eps=1e-20; signed-square-root
        clamp=1e-6. No rotated checkpoint support, dtype fallback or hidden GEMM.
        """
        if hidden.ndim != 3:
            raise ValueError("hidden requires [T,branches,D]")
        rows, branches, hidden_size = hidden.shape
        if branches < 1 or hidden_size < 64 or hidden_size % 64:
            raise ValueError("positive branches and D aligned to 64 required")
        # Three BF16 and five FP32 planes, plus 256 bytes of statistics.
        if hidden_size * 26 + 256 > 192 * 1024:
            raise ValueError("Engram gate row exceeds the 910B UB budget")
        _tensor(hidden, torch.bfloat16, hidden.shape, self.device, "hidden")
        _tensor(
            kv, torch.bfloat16, (rows, (branches + 1) * hidden_size), self.device, "kv"
        )
        for weight, name in ((q_weight, "q_weight"), (k_weight, "k_weight")):
            _tensor(weight, torch.bfloat16, (branches, hidden_size), self.device, name)
        _tensor(active, torch.int32, (rows,), self.device, "active")
        if out is None:
            out = torch.empty_like(hidden)
        _tensor(out, torch.bfloat16, hidden.shape, self.device, "out")
        args = (hidden, kv, q_weight, k_weight, active, out)
        _disjoint((out,), args[:-1])
        if rows:
            self._launch(
                "gate",
                args,
                rows * branches,
                rows,
                hidden_size,
                branches,
                1 / math.sqrt(hidden_size),
            )
        return out


class HashParameters:
    """Startup-validated CPU parameters, copied once to the requested NPU."""

    def __init__(
        self,
        token_map,
        multipliers,
        primes,
        offsets,
        *,
        pad_id,
        image_id=129264,
        mm_shift=1_000_000,
        device="npu:0",
    ):
        tm = torch.as_tensor(token_map, dtype=torch.int64, device="cpu").contiguous()
        mult = torch.as_tensor(
            multipliers, dtype=torch.int64, device="cpu"
        ).contiguous()
        pr = torch.as_tensor(primes, dtype=torch.int64, device="cpu").contiguous()
        off = torch.as_tensor(offsets, dtype=torch.int64, device="cpu").contiguous()
        if (
            tm.ndim != 1
            or not tm.numel()
            or mult.shape != (2, 4)
            or pr.shape != (2, 3, 8)
            or off.shape != (2, 24)
        ):
            raise ValueError(
                "V4.1 hash requires map[V], multipliers[2,4], primes[2,3,8], offsets[2,24]"
            )
        maximum = max(int(tm.max()), int(pad_id))
        if int(tm.min()) < 0 or maximum >= 2**31 or not 0 <= pad_id < 2**31:
            raise ValueError("compressed IDs must be nonnegative INT32")
        if int(mult.min()) <= 0 or int(mult.max()) * maximum > 2**63 - 1:
            raise ValueError("hash products must fit nonnegative INT64")
        if int(pr.min()) <= 0 or int(off.min()) < 0:
            raise ValueError("positive primes/nonnegative offsets required")
        self.device = torch.device(device)
        if self.device.type != "npu":
            raise ValueError("requires NPU")
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        self.pad_id, self.image_id, self.mm_shift = (
            int(pad_id),
            int(image_id),
            int(mm_shift),
        )
        self.token_map = tm.int().to(self.device)
        self.multipliers = mult.to(self.device)
        self.primes = pr.to(self.device)
        self.offsets = off.to(self.device)
        # Startup-only synchronization permits later calls on arbitrary streams.
        torch.npu.synchronize(self.device)

    @staticmethod
    def model_arrays(model="/mnt/models/DeepSeek-V4.1-Flash-1017"):
        """Exact tokenizer normalization/seed/prime order, no SGLang import.

        CPU startup only. Returns arrays suitable for this constructor and
        verifies both declared table sizes and compressed vocabulary cardinality.
        """
        import json

        from tokenizers import Regex, Tokenizer, normalizers

        model = Path(model)
        config = json.loads((model / "config.json").read_text())
        c = config["text_config"]
        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        normalizer = normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), "\ue000"),
                normalizers.Strip(),
                normalizers.Replace("\ue000", " "),
            ]
        )
        keys, lookup = {}, []
        for token in range(tokenizer.get_vocab_size(with_added_tokens=True)):
            text = tokenizer.decode([token], skip_special_tokens=False)
            key = (
                tokenizer.id_to_token(token)
                if "\ufffd" in text
                else (normalizer.normalize_str(text) or text)
            )
            if key not in keys:
                keys[key] = len(keys)
            lookup.append(keys[key])
        if len(keys) != c["engram_compressed_vocab_size"]:
            raise ValueError(
                f"tokenizer compressed size {len(keys)} differs from checkpoint"
            )
        bound = max(1, ((2**63 - 1) // len(keys)) // 2)
        mult = np.stack(
            [
                np.random.default_rng(10007 * layer).integers(
                    0, bound, 4, dtype=np.int64
                )
                * 2
                + 1
                for layer in c["engram_layer_ids"]
            ]
        )

        # Trial division is startup-only for 48 small (~16M) primes.
        def is_prime(n):
            if n < 2:
                return False
            if n % 2 == 0:
                return n == 2
            d = 3
            while d * d <= n:
                if n % d == 0:
                    return False
                d += 2
            return True

        seen, prime_rows = set(), []
        for _ in range(2):
            row = []
            for _ in range(3):
                current = c["engram_vocab_size"] - 1
                for _ in range(8):
                    while not is_prime(current) or current in seen:
                        current += 1
                    seen.add(current)
                    row.append(current)
            prime_rows.append(row)
        primes = np.array(prime_rows, dtype=np.int64)
        offsets = np.stack([np.cumsum(np.r_[0, row[:-1]]) for row in primes])
        if primes.sum(1).tolist() != c["engram_num_embeddings"]:
            raise ValueError("prime layout differs from checkpoint table sizes")
        return {
            "token_map": lookup,
            "multipliers": mult,
            "primes": primes.reshape(2, 3, 8),
            "offsets": offsets,
            "pad_id": lookup[c["engram_pad_token_id"]],
            "image_id": config.get("image_token_id", -1),
        }
