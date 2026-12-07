"""Fixed-budget unified G32 expert cache pool and cost-aware EMA-LFU controller.

Unifies Decode/Verify resident expert execution (1C2V ``dsv41::int4_g32_a8``)
with Streaming Prefill co-residency (zero-PCIe resident skip + on-device
HBM->HBM warm-start promotion) under a strict zero-recapture NPU Graph protocol.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from threading import Lock, local
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch_npu  # noqa: F401

from moe_ascend_npu.offload.numa import (
    NumaPinnedBuffer,
    node_cpus,
    prefill_numa_node,
)
from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import npu_device

logger = logging.getLogger(__name__)

VALID_CACHE_POLICIES = ("cost_aware", "ema_lfu", "static", "off")

_MASK64 = (1 << 64) - 1
_SEED_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + _SEED_GAMMA) & _MASK64
    value = state
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31), state


def g32_packed_layout(hidden: int, intermediate: int) -> tuple[int, int, int, int, int, int]:
    """Exact 6-segment byte layout of one G32 packed expert matching 1C2V int4_g32_grouped."""
    if hidden <= 0 or hidden % 256 != 0 or intermediate < 256 or intermediate % 64 != 0:
        raise ValueError(
            f"G32 expert pool requires H%256==0 and I>=256 with I%64==0, got H={hidden}, I={intermediate}"
        )
    product = hidden * intermediate
    return (
        product,           # w13_codes:   uint8   [H * I]
        product // 16,     # w13_factors: uint8   [H * I // 16] (Option A raw signed int8 bytes)
        8 * intermediate,  # w13_units:   float32 [2 * I] -> 8 * I bytes
        product // 2,      # w2_codes:    uint8   [H * I // 2]
        product // 32,     # w2_factors:  uint8   [H * I // 32] (Option A raw signed int8 bytes)
        4 * hidden,        # w2_units:    float32 [H] -> 4 * H bytes
    )


def g32_slot_bytes(hidden: int, intermediate: int) -> int:
    """Total HBM bytes per G32 expert slot."""
    return sum(g32_packed_layout(hidden, intermediate))


def mxfp4_packed_layout(hidden: int, intermediate: int) -> tuple[int, int, int, int]:
    """Exact 4-segment byte layout of one MXFP4 expert matching 1C2V grouped_gemm_mxfp4."""
    if hidden <= 0 or hidden % 64 != 0 or intermediate <= 0 or intermediate % 64 != 0:
        raise ValueError(
            f"MXFP4 grouped expert pool requires H%64==0 and I%64==0, got H={hidden}, I={intermediate}"
        )
    product = hidden * intermediate
    return (
        product,        # w13_packed: int32 [2*I * H // 8] -> H * I bytes
        product // 16,  # w13_scales: uint8 [2*I * H // 32] -> H * I // 16 bytes
        product // 2,   # w2_packed:  int32 [H * I // 8]   -> H * I // 2 bytes
        product // 32,  # w2_scales:  uint8 [H * I // 32]  -> H * I // 32 bytes
    )


def expert_packed_layout(
    hidden: int, intermediate: int, weight_format: str = "quarot_g32"
) -> tuple[int, ...]:
    if weight_format == "mxfp4":
        return mxfp4_packed_layout(hidden, intermediate)
    if weight_format == "quarot_g32":
        return g32_packed_layout(hidden, intermediate)
    raise ValueError(f"unsupported cache pool weight_format={weight_format!r}")


def expert_slot_bytes(
    hidden: int, intermediate: int, weight_format: str = "quarot_g32"
) -> int:
    return sum(expert_packed_layout(hidden, intermediate, weight_format))


def _split_expert_panels(
    flat: torch.Tensor,
    layout: tuple[int, ...],
    weight_format: str,
) -> tuple[torch.Tensor, ...]:
    """View a flat packed byte slice as typed per-segment panel tensors."""
    if weight_format == "mxfp4":
        w13p, w13s, w2p, w2s = flat.split(layout)
        return (w13p.view(torch.int32), w13s, w2p.view(torch.int32), w2s)
    wc, wf, wu, dc, df, du = flat.split(layout)
    return (wc, wf, wu.view(torch.float32), dc, df, du.view(torch.float32))


def uniform_seed_owners(
    layer_ids: Sequence[int],
    num_experts: int,
    cache_slots: int,
) -> list[tuple[int, int]]:
    """Deterministically select ``cache_slots`` unique ``(layer_id, expert_id)`` pairs evenly across layers."""
    layers = sorted(int(layer) for layer in layer_ids)
    if not layers:
        raise ValueError("cannot seed expert cache without MoE layers")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    total_experts = len(layers) * num_experts
    if cache_slots < 0 or cache_slots > total_experts:
        raise ValueError(
            f"cache_slots={cache_slots} outside [0, {total_experts}]"
        )
    per_layer, remainder = divmod(cache_slots, len(layers))
    owners: list[tuple[int, int]] = []
    for pos, layer in enumerate(layers):
        quota = per_layer + (
            ((pos + 1) * remainder) // len(layers)
            - (pos * remainder) // len(layers)
        )
        experts = list(range(num_experts))
        state = (0xD1B54A32D192ED03 ^ (layer * _SEED_GAMMA)) & _MASK64
        for idx in range(num_experts - 1, 0, -1):
            value, state = _splitmix64(state)
            selected = value % (idx + 1)
            experts[idx], experts[selected] = experts[selected], experts[idx]
        owners.extend((layer, expert) for expert in experts[:quota])
    return owners


@dataclass(frozen=True)
class UnifiedCacheConfig:
    """Configuration for the unified Prefill/Decode G32 expert cache."""

    active_slots: int = 0
    spare_slots: int = 8
    cache_gb: float | None = None
    policy: str = "cost_aware"
    prefill_warmstart: bool = True
    update_interval: int = 16
    warmup_steps: int = 16
    max_swaps_per_window: int = 8
    ema_tau_tokens: float = 256.0
    fallback_decay: float = 0.95
    hysteresis_margin: float = 0.10
    evict_cooldown_windows: int = 2
    promote_cooldown_windows: int = 1
    cpu_miss_floor: float = 0.15
    critical_path_min_weight: float = 0.05
    critical_path_gamma: float = 0.82
    verify_active_weight: float = 0.50
    npu_base_ms: float = 0.28
    npu_per_expert_ms: float = 0.012
    cpu_base_ms: float = 0.12
    cpu_per_expert_ms: float = 0.14
    prefill_warmstart_fraction: float = 0.50
    prefill_warmstart_max_per_layer: int | None = None
    adaptive_interval: bool = True
    auto_slots: bool = False
    auto_reserve_gb: float = 14.0
    auto_scale_spare: bool = False

    def validate(self) -> None:
        if self.policy not in VALID_CACHE_POLICIES:
            raise ValueError(
                f"unsupported MOE_CACHE_POLICY={self.policy!r}; expected one of {VALID_CACHE_POLICIES}"
            )
        if self.active_slots < 0:
            raise ValueError("active_slots must be >= 0")
        if self.spare_slots < 1:
            raise ValueError("spare_slots must be >= 1")
        if self.cache_gb is not None and (not math.isfinite(self.cache_gb) or self.cache_gb <= 0):
            raise ValueError("cache_gb must be positive and finite")
        if self.update_interval < 1 or self.warmup_steps < 0:
            raise ValueError("update_interval must be >= 1 and warmup_steps >= 0")
        if self.max_swaps_per_window < 1:
            raise ValueError("max_swaps_per_window must be >= 1")
        if not math.isfinite(self.ema_tau_tokens) or self.ema_tau_tokens <= 0:
            raise ValueError("ema_tau_tokens must be positive and finite")
        if not 0.0 <= self.fallback_decay < 1.0:
            raise ValueError("fallback_decay must be in [0, 1)")
        if self.hysteresis_margin < 0.0:
            raise ValueError("hysteresis_margin must be >= 0")
        if not 0.0 <= self.cpu_miss_floor < 1.0:
            raise ValueError("cpu_miss_floor must be in [0, 1)")
        if not 0.0 < self.critical_path_min_weight <= 1.0:
            raise ValueError("critical_path_min_weight must be in (0, 1]")
        if not 0.0 <= self.verify_active_weight <= 1.0:
            raise ValueError("verify_active_weight must be in [0, 1]")
        if not math.isfinite(self.auto_reserve_gb) or self.auto_reserve_gb <= 0.0:
            raise ValueError("auto_reserve_gb must be positive and finite")

    @property
    def enabled(self) -> bool:
        return self.policy != "off" and (
            self.active_slots > 0
            or self.auto_slots
            or (self.cache_gb is not None and self.cache_gb > 0)
        )

    def resolve_spare_slots(
        self,
        hidden: int,
        intermediate: int,
        active_slots: int,
        *,
        weight_format: str = "quarot_g32",
    ) -> int:
        if not self.auto_scale_spare:
            return int(self.spare_slots)
        per_slot = expert_slot_bytes(hidden, intermediate, weight_format)
        # Keep spare HBM bounded to ~128 MiB: 8 slots for DSV4.1 (~17.9 MiB), 48 for Qwen3.8 (2.43 MiB), 64 for Qwen4-35B.
        target = int((128 * (1 << 20)) // per_slot)
        cap_by_active = max(8, int(active_slots) // 8) if active_slots > 0 else 8
        return max(8, min(64, target, cap_by_active))

    def resolve_active_slots(
        self,
        hidden: int,
        intermediate: int,
        *,
        device: str | torch.device | None = None,
        weight_format: str = "quarot_g32",
    ) -> int:
        if self.policy == "off":
            return 0
        if self.active_slots > 0:
            return int(self.active_slots)
        if self.cache_gb is not None:
            per_slot = expert_slot_bytes(hidden, intermediate, weight_format)
            total = int(self.cache_gb * (1 << 30)) // per_slot
            spare = self.resolve_spare_slots(
                hidden, intermediate, max(1, total), weight_format=weight_format
            )
            active = total - spare
            if active < 1:
                raise ValueError(
                    f"cache_gb={self.cache_gb} too small for even 1 active + {spare} spare slots "
                    f"({per_slot} B/slot)"
                )
            return active
        if self.auto_slots:
            dev = (
                torch.device("npu", torch.npu.current_device())
                if device is None
                else npu_device(device)
            )
            free_bytes, _total_bytes = torch.npu.mem_get_info(dev)
            reserve_bytes = int(self.auto_reserve_gb * (1 << 30))
            avail_bytes = max(0, int(free_bytes) - reserve_bytes)
            per_slot = expert_slot_bytes(hidden, intermediate, weight_format)
            total = avail_bytes // per_slot
            spare = self.resolve_spare_slots(
                hidden, intermediate, max(1, total), weight_format=weight_format
            )
            active = total - spare
            if active >= 64:
                active = (active // 64) * 64
            if active < 1:
                raise ValueError(
                    f"auto cache sizing found insufficient free HBM on {dev} "
                    f"(free={free_bytes / (1 << 30):.2f} GiB, reserve={self.auto_reserve_gb:.2f} GiB, "
                    f"slot={per_slot / (1 << 20):.2f} MiB)"
                )
            return active
        return 0

    @classmethod
    def from_env(
        cls,
        *,
        slots: int | str | None = None,
        cache_gb: float | None = None,
        policy: str | None = None,
        prefill_warmstart: bool | None = None,
        spare_slots: int | None = None,
        update_interval: int | None = None,
        warmup_steps: int | None = None,
        auto_reserve_gb: float | None = None,
    ) -> "UnifiedCacheConfig":
        env_slots = os.environ.get("MOE_CACHE_SLOTS")
        env_gb = os.environ.get("MOE_CACHE_GB")
        env_policy = os.environ.get("MOE_CACHE_POLICY")
        env_warmstart = os.environ.get("MOE_PREFILL_WARMSTART")
        env_spare = os.environ.get("MOE_CACHE_SPARE_SLOTS")
        env_interval = os.environ.get("MOE_CACHE_UPDATE_INTERVAL")
        env_warmup = os.environ.get("MOE_CACHE_WARMUP_STEPS")
        env_max_swaps = os.environ.get("MOE_CACHE_MAX_SWAPS")
        env_reserve = os.environ.get("MOE_CACHE_AUTO_HBM_RESERVE_GB")

        raw_slots = slots if slots is not None else env_slots
        resolved_auto = False
        if isinstance(raw_slots, str) and raw_slots.strip().lower() == "auto":
            resolved_auto = True
            resolved_slots = 0
        elif raw_slots is not None and str(raw_slots).strip() != "":
            resolved_slots = int(raw_slots)
        else:
            resolved_slots = 0

        resolved_gb = (
            cache_gb
            if cache_gb is not None
            else (float(env_gb) if env_gb else None)
        )
        if policy is not None:
            resolved_policy = policy
        elif env_policy:
            resolved_policy = env_policy.strip().lower()
        else:
            resolved_policy = (
                "cost_aware"
                if (resolved_slots > 0 or resolved_auto or resolved_gb)
                else "off"
            )

        if prefill_warmstart is not None:
            resolved_warmstart = bool(prefill_warmstart)
        elif env_warmstart is not None:
            resolved_warmstart = env_warmstart.strip().lower() not in ("0", "false", "no", "off")
        else:
            resolved_warmstart = True

        explicit_spare = (spare_slots is not None) or bool(env_spare)
        resolved_spare = (
            int(spare_slots)
            if spare_slots is not None
            else (int(env_spare) if env_spare else 8)
        )
        resolved_interval = (
            int(update_interval)
            if update_interval is not None
            else (int(env_interval) if env_interval else 8)
        )
        resolved_warmup = (
            int(warmup_steps)
            if warmup_steps is not None
            else (int(env_warmup) if env_warmup else 4)
        )
        resolved_max_swaps = int(env_max_swaps) if env_max_swaps else resolved_spare
        resolved_reserve = (
            float(auto_reserve_gb)
            if auto_reserve_gb is not None
            else (float(env_reserve) if env_reserve else 14.0)
        )
        cfg = cls(
            active_slots=resolved_slots,
            spare_slots=resolved_spare,
            cache_gb=resolved_gb,
            policy=resolved_policy,
            prefill_warmstart=resolved_warmstart,
            update_interval=resolved_interval,
            warmup_steps=resolved_warmup,
            max_swaps_per_window=max(1, min(resolved_max_swaps, resolved_spare)),
            auto_slots=resolved_auto,
            auto_reserve_gb=resolved_reserve,
            auto_scale_spare=(not explicit_spare) and (not env_max_swaps),
        )
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class CacheTelemetry:
    """Live cache telemetry exported for adaptive scheduling (Workstream 4)."""

    step: int
    window: int
    hit_rate: float
    window_hit_rate: float
    cpu_miss_ratio: float
    avg_active_experts: float
    avg_miss_experts: float
    active_slots: int
    capacity_slots: int
    replacements: int
    prefill_promotions: int
    prefill_resident_skips: int
    prefill_pcie_bytes_saved: int
    per_layer_hit_rate: tuple[float, ...] = ()


@dataclass(frozen=True)
class SwapPlan:
    """One atomic slot replacement or empty-slot insertion."""

    incoming: tuple[int, int]  # (layer_id, expert_id)
    victim: tuple[int, int] | None  # None when filling an unallocated active slot
    dst_slot: int
    old_slot: int | None
    generation: int
    score_incoming: float = 0.0
    score_victim: float = 0.0


class CostAwareEMALFUController:
    """Token-normalized EMA-LFU with heterogeneous critical-path & verify-fanout gain scoring.

    Upgrade over AKMoE EMA-LFU:
      1. Token-normalized continuous-time EMA:
            alpha_l = exp(-v_l / tau)
            p_{l,e}(t) = alpha_l * p_{l,e}(t-1) + (1 - alpha_l) * n_{l,e} / (k * v_l)
         where v_l = routes_l / top_k is the token count routed in layer l.
         This keeps heat scale invariant across decode (v=1), verify (v=gamma), and batched decode.
      2. Heterogeneous critical-path weighting W_crit(l):
         Layers with high CPU miss ratios (T_CPU >> T_NPU) receive full critical-path
         weight, whereas NPU-saturated layers (miss_ratio <= m_floor) are smoothly
         down-weighted so cache slots automatically rebalance toward CPU-bottlenecked layers.
      3. Verify-fanout sublinear weight-streaming gain:
         Under multi-token verify/batch fan-out (v_eff > 1), CPU DRAM weight bandwidth
         is paid per *distinct* active miss expert. An expert with per-token probability
         q = min(1, k * p) saves weight reads proportional to P_active = 1 - (1 - q)^v_eff.
    """

    def __init__(
        self,
        config: UnifiedCacheConfig,
        layer_ids: Sequence[int],
        num_experts: int,
        *,
        active_slots: int,
        spare_slots: int | None = None,
        topk: int = 6,
        seed_owners: Sequence[tuple[int, int]] | None = None,
    ):
        config.validate()
        self.config = config
        self.layers = sorted(int(l) for l in layer_ids)
        if not self.layers:
            raise ValueError("controller requires at least one layer")
        self.layer_to_row = {layer: idx for idx, layer in enumerate(self.layers)}
        self.num_layers = len(self.layers)
        self.num_experts = int(num_experts)
        self.topk = max(1, int(topk))
        self.active_slots = int(active_slots)
        self.spare_slots = int(config.spare_slots if spare_slots is None else spare_slots)
        self.capacity = self.active_slots + self.spare_slots
        if self.active_slots < 0 or self.spare_slots < 1:
            raise ValueError("invalid active_slots/spare_slots")
        if self.active_slots > self.num_layers * self.num_experts:
            raise ValueError("active_slots exceeds total experts across layers")

        self.owner_slot: dict[tuple[int, int], int] = {}
        self.slot_owner: list[tuple[int, int] | None] = [None] * self.capacity
        self.free_slots: deque[int] = deque()
        self._resident_mask_arr = np.zeros((self.num_layers, self.num_experts), dtype=bool)

        if seed_owners is None:
            seed_owners = []
        if len(seed_owners) > self.active_slots or len(set(seed_owners)) != len(seed_owners):
            raise ValueError("seed_owners must contain at most active_slots unique (layer, expert) pairs")
        for slot, owner in enumerate(seed_owners):
            layer, expert = int(owner[0]), int(owner[1])
            if layer not in self.layer_to_row or not 0 <= expert < self.num_experts:
                raise ValueError(f"invalid seed owner {owner}")
            self.owner_slot[(layer, expert)] = slot
            self.slot_owner[slot] = (layer, expert)
            self._resident_mask_arr[self.layer_to_row[layer], expert] = True
        for slot in range(len(seed_owners), self.capacity):
            self.free_slots.append(slot)

        # Token-normalized EMA selection probabilities p_{l,e} + bias-correction weights
        self.ema_prob = np.zeros((self.num_layers, self.num_experts), dtype=np.float64)
        self.ema_weight = np.zeros(self.num_layers, dtype=np.float64)
        # Smoothed per-layer CPU miss ratio m_l in [0, 1]
        self.layer_miss_ratio = np.ones(self.num_layers, dtype=np.float64)
        self._init_miss_ratio_from_occupancy()
        self.layer_last_hit_rate = 1.0 - self.layer_miss_ratio.copy()

        # Verify-fanout EMA: tokens processed per step (1.0 for BS=1 decode, >1 for verify/batch)
        self.ema_tokens_per_step = 1.0
        self.avg_active_experts = 0.0
        self.avg_miss_experts = 0.0

        self.generation = 0
        self.window = 0
        self.step = 0
        self.evict_cooldown: dict[tuple[int, int], int] = {}
        self.promote_cooldown: dict[tuple[int, int], int] = {}

        # Telemetry counters
        self.total_routes = 0
        self.total_hits = 0
        self.window_hit_rate = 0.0
        self.replacements = 0
        self.prefill_promotions = 0
        self.prefill_resident_skips = 0
        self.prefill_pcie_bytes_saved = 0
        self._callbacks: list[Callable[[CacheTelemetry], None]] = []

    def _init_miss_ratio_from_occupancy(self) -> None:
        counts = np.zeros(self.num_layers, dtype=np.float64)
        for layer, _ in self.owner_slot:
            counts[self.layer_to_row[layer]] += 1.0
        coverage = np.clip(counts / max(1, self.num_experts), 0.0, 1.0)
        self.layer_miss_ratio = 1.0 - coverage

    def register_telemetry_callback(self, callback: Callable[[CacheTelemetry], None]) -> None:
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def unregister_telemetry_callback(self, callback: Callable[[CacheTelemetry], None]) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def telemetry(self) -> CacheTelemetry:
        cum_hit = 0.0 if self.total_routes == 0 else self.total_hits / self.total_routes
        win_hit = self.window_hit_rate if self.window > 0 else cum_hit
        return CacheTelemetry(
            step=self.step,
            window=self.window,
            hit_rate=float(cum_hit),
            window_hit_rate=float(win_hit),
            cpu_miss_ratio=float(max(0.0, 1.0 - win_hit)),
            avg_active_experts=float(self.avg_active_experts),
            avg_miss_experts=float(self.avg_miss_experts),
            active_slots=len(self.owner_slot),
            capacity_slots=self.capacity,
            replacements=self.replacements,
            prefill_promotions=self.prefill_promotions,
            prefill_resident_skips=self.prefill_resident_skips,
            prefill_pcie_bytes_saved=self.prefill_pcie_bytes_saved,
            per_layer_hit_rate=tuple(float(v) for v in self.layer_last_hit_rate),
        )

    def _emit_telemetry(self) -> None:
        if not self._callbacks:
            return
        snap = self.telemetry()
        for cb in list(self._callbacks):
            try:
                cb(snap)
            except Exception:
                logger.exception("expert cache telemetry callback raised")

    def observe_window(
        self,
        deltas: np.ndarray | dict[int, np.ndarray],
        *,
        steps_in_window: int = 1,
        topk: int | None = None,
    ) -> tuple[int, int]:
        """Ingest histogram deltas ``[num_layers, num_experts + 2]`` (or dict by layer_id).

        Each row contains ``[expert_counts (E), total_valid_routes, total_hit_routes]``.
        """
        k = max(1, int(self.topk if topk is None else topk))
        if isinstance(deltas, dict):
            arr = np.zeros((self.num_layers, self.num_experts + 2), dtype=np.int64)
            for layer, row in deltas.items():
                if layer in self.layer_to_row:
                    arr[self.layer_to_row[layer]] = np.asarray(row, dtype=np.int64)
        else:
            arr = np.asarray(deltas, dtype=np.int64)
            if arr.shape != (self.num_layers, self.num_experts + 2):
                raise ValueError(
                    f"expected delta shape {(self.num_layers, self.num_experts + 2)}, got {arr.shape}"
                )
        if np.any(arr < 0):
            raise RuntimeError("cache route histogram delta moved backwards")

        counts = arr[:, :-2].astype(np.float64)
        count_sums = counts.sum(axis=1)
        routes_per_layer = np.where(count_sums > 0.0, count_sums, arr[:, -2].astype(np.float64))
        hits_per_layer = arr[:, -1].astype(np.float64)

        window_routes = int(routes_per_layer.sum())
        window_hits = int(hits_per_layer.sum())

        tau = self.config.ema_tau_tokens
        obs_mask = routes_per_layer > 0.0
        if np.any(obs_mask):
            r_obs = routes_per_layer[obs_mask]
            h_obs = hits_per_layer[obs_mask]
            v_tokens = r_obs / float(k)
            # Continuous-time token-normalized EMA: alpha = exp(-v / tau)
            alpha = np.exp(-v_tokens / tau)
            obs_prob = counts[obs_mask] / r_obs[:, None]
            self.ema_prob[obs_mask] = alpha[:, None] * self.ema_prob[obs_mask] + (1.0 - alpha[:, None]) * obs_prob
            self.ema_weight[obs_mask] = alpha * self.ema_weight[obs_mask] + (1.0 - alpha)

            layer_hit = np.clip(h_obs / r_obs, 0.0, 1.0)
            layer_miss = 1.0 - layer_hit
            miss_alpha = np.exp(-v_tokens / max(32.0, tau * 0.25))
            self.layer_miss_ratio[obs_mask] = (
                miss_alpha * self.layer_miss_ratio[obs_mask] + (1.0 - miss_alpha) * layer_miss
            )
            self.layer_last_hit_rate[obs_mask] = layer_hit

            nz = counts[obs_mask] > 0.0
            res_obs = self._resident_mask_arr[obs_mask]
            observed_layers = int(np.count_nonzero(obs_mask))
            self.avg_active_experts = float(np.count_nonzero(nz)) / observed_layers
            self.avg_miss_experts = float(np.count_nonzero(nz & (~res_obs))) / observed_layers
            tokens_per_step = float(np.mean(v_tokens)) / max(1, int(steps_in_window))
            self.ema_tokens_per_step = 0.7 * self.ema_tokens_per_step + 0.3 * max(1.0, tokens_per_step)

        self.total_routes += window_routes
        self.total_hits += window_hits
        self.step += max(1, int(steps_in_window))
        self.window += 1
        self.window_hit_rate = 0.0 if window_routes == 0 else window_hits / window_routes

        self.evict_cooldown = {
            owner: until for owner, until in self.evict_cooldown.items() if until > self.window
        }
        self.promote_cooldown = {
            owner: until for owner, until in self.promote_cooldown.items() if until > self.window
        }
        self._emit_telemetry()
        return window_routes, window_hits

    def unbiased_prob_matrix(self) -> np.ndarray:
        """Bias-corrected token-normalized selection probabilities (each observed row sums to 1)."""
        denom = np.where(self.ema_weight > 1e-12, self.ema_weight, 1.0)[:, None]
        return self.ema_prob / denom

    def _active_prob_matrix(self) -> np.ndarray:
        """Expected per-step distinct-expert activation probability P_active(l, e; v_eff)."""
        v_eff = max(1.0, float(self.ema_tokens_per_step))
        p_hat = self.unbiased_prob_matrix()
        q = np.clip(float(self.topk) * p_hat, 0.0, 1.0)
        if v_eff > 1.001:
            return 1.0 - np.power(1.0 - q, v_eff)
        return q

    def _resident_mask(self) -> np.ndarray:
        return self._resident_mask_arr

    def _layer_latency(self, a_miss: np.ndarray, a_hit: np.ndarray) -> np.ndarray:
        """Effective heterogeneous critical-path cost: max(T_NPU, T_CPU) + w_min * T_CPU.

        In the CPU-bound regime (T_CPU > T_NPU) the slope is (1 + w_min) * dT_CPU;
        in the NPU-saturated regime (T_CPU <= T_NPU) the slope drops to w_min * dT_CPU,
        so slots smoothly rebalance toward CPU-bottlenecked layers without stalling at
        the max() kink when A_miss is small.
        """
        cfg = self.config
        t_npu = cfg.npu_base_ms + cfg.npu_per_expert_ms * np.maximum(a_hit, 0.0)
        am = np.maximum(a_miss, 0.0)
        t_cpu = np.where(
            am > 1e-9,
            cfg.cpu_base_ms + cfg.cpu_per_expert_ms * np.power(am, cfg.critical_path_gamma),
            0.0,
        )
        return np.maximum(t_npu, t_cpu) + cfg.critical_path_min_weight * t_cpu

    def _promote_gain_and_evict_cost(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact analytical marginal latency reduction (promote) and increase (evict).

        For layer l with current expected distinct active miss experts A_miss(l) and
        hit experts A_hit(l), caching candidate (l, e) with P_active = dA saves:
            gain(l, e) = T_layer(A_miss, A_hit) - T_layer(A_miss - dA, A_hit + dA)
        while evicting resident victim (l, e) costs:
            cost(l, e) = T_layer(A_miss + dA, A_hit - dA) - T_layer(A_miss, A_hit)
        A tiny tie-breaker (1e-4 * dA) preserves strict ordering among NPU-saturated experts.
        """
        p_act = self._active_prob_matrix()
        res_mask = self._resident_mask()
        a_hit = np.where(res_mask, p_act, 0.0).sum(axis=1)
        a_miss = np.where(~res_mask, p_act, 0.0).sum(axis=1)
        t_cur = self._layer_latency(a_miss, a_hit)[:, None]
        t_after_promote = self._layer_latency(a_miss[:, None] - p_act, a_hit[:, None] + p_act)
        t_after_evict = self._layer_latency(a_miss[:, None] + p_act, a_hit[:, None] - p_act)
        eps = 1e-4
        promote_gain = np.maximum(0.0, t_cur - t_after_promote) + eps * p_act
        evict_cost = np.maximum(0.0, t_after_evict - t_cur) + eps * p_act
        return promote_gain, evict_cost, p_act, a_miss, a_hit

    def layer_critical_weights(self) -> np.ndarray:
        """Per-layer critical-path marginal sensitivity dT_layer/dA_miss (normalized to [w_min, 1])."""
        if self.config.policy != "cost_aware":
            return np.ones(self.num_layers, dtype=np.float64)
        p_act = self._active_prob_matrix()
        res_mask = self._resident_mask()
        a_hit = np.where(res_mask, p_act, 0.0).sum(axis=1)
        a_miss = np.where(~res_mask, p_act, 0.0).sum(axis=1)
        t_cur = self._layer_latency(a_miss, a_hit)
        t_next = self._layer_latency(np.maximum(0.0, a_miss - 1.0), a_hit + 1.0)
        slope = np.maximum(0.0, t_cur - t_next)
        peak = float(np.max(slope))
        if peak <= 1e-12:
            return np.full(self.num_layers, self.config.critical_path_min_weight, dtype=np.float64)
        norm = slope / peak
        w_min = self.config.critical_path_min_weight
        return w_min + (1.0 - w_min) * norm

    def score_matrix(self) -> np.ndarray:
        """Compute promotion priority matrix ``[num_layers, num_experts]``."""
        if self.config.policy != "cost_aware":
            return self.unbiased_prob_matrix()
        promote_gain, _, _, _, _ = self._promote_gain_and_evict_cost()
        return promote_gain

    def plan(self, max_swaps: int | None = None) -> list[SwapPlan]:
        """Select up to ``Q`` bounded replacements/insertions using spare/free slots."""
        if self.config.policy in ("static", "off") or self.active_slots == 0:
            return []
        budget = self.config.max_swaps_per_window if max_swaps is None else int(max_swaps)
        limit = min(budget, self.config.max_swaps_per_window, len(self.free_slots))
        if limit <= 0:
            return []

        if self.config.policy == "cost_aware":
            return self._plan_cost_aware(limit)

        scores = self.unbiased_prob_matrix()
        flat_scores = scores.reshape(-1).copy()

        flat_scores[self._resident_mask_arr.reshape(-1)] = -np.inf
        for (layer, expert), until in self.evict_cooldown.items():
            if until > self.window:
                row = self.layer_to_row[layer]
                flat_scores[row * self.num_experts + expert] = -np.inf

        k_cand = min(limit, flat_scores.size)
        if k_cand <= 0:
            return []
        if k_cand < flat_scores.size:
            top_idx = np.argpartition(-flat_scores, k_cand - 1)[:k_cand]
            top_idx = top_idx[np.argsort(-flat_scores[top_idx], kind="stable")]
        else:
            top_idx = np.argsort(-flat_scores, kind="stable")

        candidates: list[tuple[float, tuple[int, int]]] = []
        for idx in top_idx:
            val = float(flat_scores[idx])
            if not math.isfinite(val) or val <= 0.0:
                break
            row, expert = divmod(int(idx), self.num_experts)
            candidates.append((val, (self.layers[row], expert)))

        if not candidates:
            return []

        result: list[SwapPlan] = []
        empty_active = max(0, self.active_slots - len(self.owner_slot))
        cand_cursor = 0
        while cand_cursor < len(candidates) and empty_active > 0 and len(result) < limit and self.free_slots:
            cand_score, owner = candidates[cand_cursor]
            cand_cursor += 1
            empty_active -= 1
            result.append(
                SwapPlan(
                    incoming=owner,
                    victim=None,
                    dst_slot=self.free_slots.popleft(),
                    old_slot=None,
                    generation=self.generation,
                    score_incoming=cand_score,
                    score_victim=0.0,
                )
            )

        if cand_cursor >= len(candidates) or len(result) >= limit or not self.free_slots:
            return result

        eligible_victims = [
            owner
            for owner in self.owner_slot
            if self.promote_cooldown.get(owner, 0) <= self.window
        ]
        if not eligible_victims:
            return result

        victim_scores = [
            (float(scores[self.layer_to_row[o[0]], o[1]]), o) for o in eligible_victims
        ]
        victim_scores.sort(key=lambda item: (item[0], item[1]))

        margin = 1.0 + self.config.hysteresis_margin
        for (cand_score, owner), (vic_score, victim) in zip(
            candidates[cand_cursor:], victim_scores
        ):
            if len(result) >= limit or not self.free_slots:
                break
            if cand_score <= vic_score * margin:
                break
            result.append(
                SwapPlan(
                    incoming=owner,
                    victim=victim,
                    dst_slot=self.free_slots.popleft(),
                    old_slot=self.owner_slot[victim],
                    generation=self.generation,
                    score_incoming=cand_score,
                    score_victim=vic_score,
                )
            )
        return result

    def _plan_cost_aware(self, limit: int) -> list[SwapPlan]:
        """O(L*E + Q*E) greedy marginal critical-path swap planner with incremental updates.

        Only recomputes the 1-2 rows whose residency changed on each greedy step,
        keeping 40L x 384E planning overhead under ~0.5 ms while preventing
        over-eviction of NPU-saturated layers within one window of Q swaps.
        """
        p_act = self._active_prob_matrix()
        res_mask = self._resident_mask()
        a_hit = np.where(res_mask, p_act, 0.0).sum(axis=1)
        a_miss = np.where(~res_mask, p_act, 0.0).sum(axis=1)

        cand_mask = (~res_mask) & (p_act > 0.0)
        for (layer, expert), until in self.evict_cooldown.items():
            if until > self.window:
                cand_mask[self.layer_to_row[layer], expert] = False

        vic_mask = res_mask.copy()
        for (layer, expert), until in self.promote_cooldown.items():
            if until > self.window:
                vic_mask[self.layer_to_row[layer], expert] = False

        eps = 1e-4
        margin = 1.0 + self.config.hysteresis_margin
        empty_active = max(0, self.active_slots - len(self.owner_slot))
        result: list[SwapPlan] = []

        # Per-layer cached best candidate and cheapest victim
        best_c_exp = np.zeros(self.num_layers, dtype=np.int64)
        best_c_p = np.full(self.num_layers, -1.0, dtype=np.float64)
        c_gain = np.full(self.num_layers, -1.0, dtype=np.float64)
        best_v_exp = np.zeros(self.num_layers, dtype=np.int64)
        best_v_p = np.full(self.num_layers, np.inf, dtype=np.float64)
        v_cost = np.full(self.num_layers, np.inf, dtype=np.float64)

        cfg = self.config
        npu_b, npu_e = cfg.npu_base_ms, cfg.npu_per_expert_ms
        cpu_b, cpu_e, gamma, w_min = (
            cfg.cpu_base_ms,
            cfg.cpu_per_expert_ms,
            cfg.critical_path_gamma,
            cfg.critical_path_min_weight,
        )

        def _lat_scalar(am: float, ah: float) -> float:
            tn = npu_b + npu_e * (ah if ah > 0.0 else 0.0)
            tc = (cpu_b + cpu_e * (am ** gamma)) if am > 1e-9 else 0.0
            return (tn if tn >= tc else tc) + w_min * tc

        def _refresh_row(r: int) -> None:
            am = float(a_miss[r])
            ah = float(a_hit[r])
            t_cur = _lat_scalar(am, ah)
            # Best candidate in row r (cand_p updated in-place, zero np.where alloc!)
            cp = cand_p[r]
            ce = int(np.argmax(cp))
            cpa = float(cp[ce])
            if cpa > 0.0:
                best_c_exp[r] = ce
                best_c_p[r] = cpa
                t_prom = _lat_scalar(max(0.0, am - cpa), ah + cpa)
                c_gain[r] = max(0.0, t_cur - t_prom) + eps * cpa
            else:
                best_c_p[r] = -1.0
                c_gain[r] = -1.0
            # Cheapest eligible victim in row r (vic_p updated in-place!)
            vp = vic_p[r]
            ve = int(np.argmin(vp))
            vpa = float(vp[ve])
            if math.isfinite(vpa):
                best_v_exp[r] = ve
                best_v_p[r] = vpa
                t_evic = _lat_scalar(am + vpa, max(0.0, ah - vpa))
                v_cost[r] = max(0.0, t_evic - t_cur) + eps * vpa
            else:
                best_v_p[r] = np.inf
                v_cost[r] = np.inf

        # Vectorized initial pass across all layers
        t_cur_all = self._layer_latency(a_miss, a_hit)
        cand_p = np.where(cand_mask, p_act, -1.0)
        best_c_exp = np.argmax(cand_p, axis=1)
        best_c_p = cand_p[np.arange(self.num_layers), best_c_exp]
        valid_c = best_c_p > 0.0
        t_prom_all = self._layer_latency(
            np.maximum(0.0, a_miss - np.maximum(best_c_p, 0.0)),
            a_hit + np.maximum(best_c_p, 0.0),
        )
        c_gain = np.where(valid_c, np.maximum(0.0, t_cur_all - t_prom_all) + eps * best_c_p, -1.0)

        vic_p = np.where(vic_mask, p_act, np.inf)
        best_v_exp = np.argmin(vic_p, axis=1)
        best_v_p = vic_p[np.arange(self.num_layers), best_v_exp]
        valid_v = np.isfinite(best_v_p)
        t_evic_all = self._layer_latency(
            a_miss + np.where(valid_v, best_v_p, 0.0),
            np.maximum(0.0, a_hit - np.where(valid_v, best_v_p, 0.0)),
        )
        v_cost = np.where(valid_v, np.maximum(0.0, t_evic_all - t_cur_all) + eps * best_v_p, np.inf)

        for _ in range(limit):
            if not self.free_slots:
                break
            c_row = int(np.argmax(c_gain))
            cand_gain = float(c_gain[c_row])
            if cand_gain <= 0.0:
                break
            c_exp = int(best_c_exp[c_row])
            c_pa = float(best_c_p[c_row])
            incoming = (self.layers[c_row], c_exp)

            if empty_active > 0:
                empty_active -= 1
                result.append(
                    SwapPlan(
                        incoming=incoming,
                        victim=None,
                        dst_slot=self.free_slots.popleft(),
                        old_slot=None,
                        generation=self.generation,
                        score_incoming=cand_gain,
                        score_victim=0.0,
                    )
                )
                cand_p[c_row, c_exp] = -1.0
                a_miss[c_row] = max(0.0, a_miss[c_row] - c_pa)
                a_hit[c_row] += c_pa
                _refresh_row(c_row)
                continue

            v_row = int(np.argmin(v_cost))
            vic_cost = float(v_cost[v_row])
            if not math.isfinite(vic_cost):
                break
            v_exp = int(best_v_exp[v_row])
            v_pa = float(best_v_p[v_row])
            if c_row == v_row:
                if c_pa <= v_pa * margin:
                    break
            elif cand_gain <= vic_cost * margin:
                break
            victim = (self.layers[v_row], v_exp)

            result.append(
                SwapPlan(
                    incoming=incoming,
                    victim=victim,
                    dst_slot=self.free_slots.popleft(),
                    old_slot=self.owner_slot[victim],
                    generation=self.generation,
                    score_incoming=cand_gain,
                    score_victim=vic_cost,
                )
            )
            cand_p[c_row, c_exp] = -1.0
            vic_p[v_row, v_exp] = np.inf
            a_miss[c_row] = max(0.0, a_miss[c_row] - c_pa)
            a_hit[c_row] += c_pa
            a_miss[v_row] += v_pa
            a_hit[v_row] = max(0.0, a_hit[v_row] - v_pa)
            _refresh_row(c_row)
            if v_row != c_row:
                _refresh_row(v_row)

        return result

    def plan_prefill_warmstart(
        self,
        layer_id: int,
        active_counts: Sequence[tuple[int, int]],
        total_routes: int,
        *,
        protected_slots: set[int] | None = None,
        max_promotions: int | None = None,
        allow_eviction: bool = True,
    ) -> list[SwapPlan]:
        """Select non-resident prefill experts for zero-PCIe HBM->HBM warm-start promotion.

        Also updates EMA heat for ``layer_id`` from the prefill token distribution
        (bounded weight so a single prompt warms heat cleanly without wiping prior decode history).
        """
        if (
            self.config.policy == "off"
            or not self.config.prefill_warmstart
            or self.active_slots == 0
            or layer_id not in self.layer_to_row
            or total_routes <= 0
        ):
            return []

        row = self.layer_to_row[layer_id]
        # Warm EMA probability from prefill active expert distribution
        obs = np.zeros(self.num_experts, dtype=np.float64)
        for expert, count in active_counts:
            if 0 <= expert < self.num_experts and count > 0:
                obs[expert] = float(count) / float(total_routes)
        v_tokens = float(total_routes) / float(self.topk)
        # Cap prefill blend alpha so existing decode heat retains at least 25% weight when non-zero
        alpha = math.exp(-v_tokens / self.config.ema_tau_tokens)
        if np.any(self.ema_prob[row] > 0):
            alpha = max(alpha, 0.25)
        self.ema_prob[row] = alpha * self.ema_prob[row] + (1.0 - alpha) * obs
        self.ema_weight[row] = alpha * self.ema_weight[row] + (1.0 - alpha)

        if self.config.policy == "static":
            return []

        # Per-layer warm-start cap prevents early layers from monopolizing the whole pool
        per_layer_fair = max(1, (self.active_slots + self.num_layers - 1) // self.num_layers)
        if max_promotions is not None:
            cap = int(max_promotions)
        elif self.config.prefill_warmstart_max_per_layer is not None:
            cap = int(self.config.prefill_warmstart_max_per_layer)
        else:
            cap = max(
                1,
                min(
                    per_layer_fair,
                    int(math.ceil(per_layer_fair * self.config.prefill_warmstart_fraction))
                    if self.owner_slot
                    else per_layer_fair,
                ),
            )
        # Also don't exceed spare/free slots available right now
        limit = min(cap, len(self.free_slots))
        if limit <= 0:
            return []

        scores = self.score_matrix()
        # Rank non-resident active experts in this layer by (score, prefill_count)
        non_resident = [
            (float(scores[row, expert]), int(count), int(expert))
            for expert, count in active_counts
            if 0 <= expert < self.num_experts
            and count > 0
            and (layer_id, int(expert)) not in self.owner_slot
        ]
        if not non_resident:
            return []
        non_resident.sort(key=lambda item: (-item[0], -item[1], item[2]))

        # Count current resident experts in this layer
        layer_resident_count = sum(1 for (l, _) in self.owner_slot if l == layer_id)

        result: list[SwapPlan] = []
        empty_active = max(0, self.active_slots - len(self.owner_slot))
        cursor = 0
        # 1. Fill unallocated active slots up to per-layer fair quota (zero eviction!)
        while (
            cursor < len(non_resident)
            and empty_active > 0
            and len(result) < limit
            and layer_resident_count < per_layer_fair
            and self.free_slots
        ):
            cand_score, _, expert = non_resident[cursor]
            cursor += 1
            empty_active -= 1
            layer_resident_count += 1
            result.append(
                SwapPlan(
                    incoming=(layer_id, expert),
                    victim=None,
                    dst_slot=self.free_slots.popleft(),
                    old_slot=None,
                    generation=self.generation,
                    score_incoming=cand_score,
                    score_victim=0.0,
                )
            )

        if not allow_eviction or cursor >= len(non_resident) or len(result) >= limit or not self.free_slots:
            return result

        # 2. Optionally evict cold victims (never evicting active/protected slots of this layer)
        protected = set() if protected_slots is None else set(protected_slots)
        eligible_victims = [
            owner
            for owner, slot in self.owner_slot.items()
            if slot not in protected
            and self.promote_cooldown.get(owner, 0) <= self.window
        ]
        if not eligible_victims:
            return result
        victim_scores = [
            (float(scores[self.layer_to_row[o[0]], o[1]]), o) for o in eligible_victims
        ]
        victim_scores.sort(key=lambda item: (item[0], item[1]))
        margin = 1.0 + self.config.hysteresis_margin

        for (cand_score, _, expert), (vic_score, victim) in zip(
            non_resident[cursor:], victim_scores
        ):
            if len(result) >= limit or not self.free_slots:
                break
            if cand_score <= vic_score * margin:
                break
            result.append(
                SwapPlan(
                    incoming=(layer_id, expert),
                    victim=victim,
                    dst_slot=self.free_slots.popleft(),
                    old_slot=self.owner_slot[victim],
                    generation=self.generation,
                    score_incoming=cand_score,
                    score_victim=vic_score,
                )
            )
        return result

    def commit(self, plan: Sequence[SwapPlan], *, from_prefill: bool = False) -> list[int]:
        """Atomically commit a prepared plan and return retired ``old_slot`` IDs."""
        if not plan:
            return []
        for swap in plan:
            if swap.generation != self.generation:
                raise RuntimeError("stale expert cache replacement generation")
            if swap.incoming in self.owner_slot:
                raise RuntimeError(f"incoming expert {swap.incoming} is already resident")
            if swap.victim is not None:
                if self.owner_slot.get(swap.victim) != swap.old_slot:
                    raise RuntimeError(f"victim {swap.victim} no longer owns slot {swap.old_slot}")

        retired: list[int] = []
        for swap in plan:
            if swap.victim is not None:
                del self.owner_slot[swap.victim]
                self.slot_owner[swap.old_slot] = None
                self._resident_mask_arr[self.layer_to_row[swap.victim[0]], swap.victim[1]] = False
                self.evict_cooldown[swap.victim] = self.window + self.config.evict_cooldown_windows
                retired.append(int(swap.old_slot))
            self.owner_slot[swap.incoming] = swap.dst_slot
            self.slot_owner[swap.dst_slot] = swap.incoming
            self._resident_mask_arr[self.layer_to_row[swap.incoming[0]], swap.incoming[1]] = True
            self.promote_cooldown[swap.incoming] = self.window + self.config.promote_cooldown_windows

        self.generation += 1
        self.replacements += len(plan)
        if from_prefill:
            self.prefill_promotions += len(plan)
        return retired

    def abort(self, plan: Sequence[SwapPlan]) -> None:
        for swap in plan:
            if swap.dst_slot not in self.free_slots and self.slot_owner[swap.dst_slot] is None:
                self.free_slots.append(swap.dst_slot)

    def recycle(self, slots: Iterable[int]) -> None:
        live = set(self.owner_slot.values())
        queued = set(self.free_slots)
        for slot in slots:
            s = int(slot)
            if s in live or s in queued:
                raise RuntimeError(f"attempt to recycle live or already-free cache slot {s}")
            self.free_slots.append(s)
            queued.add(s)


class NumaStagingBanks:
    """Two bounded NUMA-pinned host staging banks shared by seeding and async replacement.

    Reuses ``NumaPinnedBuffer`` (same physical NUMA placement as Streaming Prefill)
    with graceful pinned-host fallback if NUMA registration is unavailable.
    """

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        slots_per_bank: int,
        *,
        device: torch.device,
        numa_node: int | None = None,
        num_banks: int = 2,
        weight_format: str = "quarot_g32",
    ):
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.weight_format = str(weight_format)
        self.layout = expert_packed_layout(self.hidden, self.intermediate, self.weight_format)
        self.slot_bytes = sum(self.layout)
        self.slots_per_bank = int(slots_per_bank)
        self.num_banks = int(num_banks)
        self.device = device
        self.owners: list[NumaPinnedBuffer | None] = []
        self.raw_banks: list[torch.Tensor] = []
        self.flat_views: list[list[torch.Tensor]] = []
        self.panel_views: list[list[tuple[torch.Tensor, ...]]] = []

        resolved_node = None
        try:
            resolved_node = prefill_numa_node(device, numa_node)
        except Exception as exc:
            logger.warning("falling back to generic pinned staging memory (NUMA lookup failed: %s)", exc)
        self.numa_node = resolved_node

        bank_bytes = self.slots_per_bank * self.slot_bytes
        try:
            for _ in range(self.num_banks):
                owner: NumaPinnedBuffer | None = None
                if resolved_node is not None:
                    try:
                        owner = NumaPinnedBuffer(bank_bytes, resolved_node, device=device)
                        raw = owner.tensor
                    except Exception as exc:
                        logger.warning("NumaPinnedBuffer failed (%s); falling back to pin_memory", exc)
                        owner = None
                        raw = torch.empty(bank_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                else:
                    raw = torch.empty(bank_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
                self.owners.append(owner)
                self.raw_banks.append(raw)
                flats: list[torch.Tensor] = []
                panels: list[tuple[torch.Tensor, ...]] = []
                for row in range(self.slots_per_bank):
                    start = row * self.slot_bytes
                    flat = raw[start : start + self.slot_bytes]
                    flats.append(flat)
                    panels.append(_split_expert_panels(flat, self.layout, self.weight_format))
                self.flat_views.append(flats)
                self.panel_views.append(panels)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        for owner in self.owners:
            if owner is not None:
                try:
                    owner.close()
                except Exception:
                    pass
        self.owners.clear()
        self.raw_banks.clear()
        self.flat_views.clear()
        self.panel_views.clear()


@dataclass
class _LayerEntry:
    layer_id: int
    row_idx: int
    handle: object
    num_experts: int


@dataclass
class _PendingBatch:
    plan: list[SwapPlan]
    bank: int
    future: object
    copy_done: torch.npu.Event | None = None
    export_ms: float = 0.0
    upload_begin: torch.npu.Event | None = None


class UnifiedG32ExpertPool:
    """Fixed-budget NPU G32 expert cache pool supporting zero-recapture NPU Graph replay
    and Streaming Prefill co-residency (resident PCIe skip + zero-PCIe HBM->HBM promotion).
    """

    _MAX_INTERVAL_MULTIPLIER = 32
    _STABLE_WINDOWS_TO_GROW = 2
    _HIT_DROP_RESET = 0.05

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        config: UnifiedCacheConfig,
        *,
        device: str | torch.device = "npu:0",
        topk: int = 6,
        numa_node: int | None = None,
        weight_format: str = "quarot_g32",
    ):
        config.validate()
        self.h = int(hidden)
        self.i = int(intermediate)
        self.weight_format = str(weight_format)
        self.is_mxfp4 = self.weight_format == "mxfp4"
        self.layout = expert_packed_layout(self.h, self.i, self.weight_format)
        self.slot_bytes = sum(self.layout)
        self.config = config
        self.device = npu_device(device)
        self.topk = max(1, int(topk))
        self.active_slots = config.resolve_active_slots(
            self.h, self.i, device=self.device, weight_format=self.weight_format
        )
        self.spare_slots = config.resolve_spare_slots(
            self.h, self.i, self.active_slots, weight_format=self.weight_format
        )
        self.capacity = self.active_slots + self.spare_slots
        eff_cfg = config
        if config.auto_scale_spare and self.spare_slots != config.spare_slots:
            eff_cfg = replace(
                eff_cfg,
                spare_slots=self.spare_slots,
                max_swaps_per_window=self.spare_slots,
            )
        # Calibrate default cost-aware latency model to actual expert slot size when auto-configured
        # (ensuring w_min * cpu_per_expert_ms > npu_per_expert_ms for strict intra-layer monotonicity).
        if (
            config.auto_scale_spare
            and eff_cfg.npu_base_ms == 0.28
            and eff_cfg.cpu_per_expert_ms == 0.14
            and self.slot_bytes < 10 * (1 << 20)
        ):
            ratio = self.slot_bytes / float(g32_slot_bytes(5120, 2304))
            cpu_per_e = round(max(0.030, 0.14 * math.sqrt(ratio)), 4)
            npu_per_e = round(min(0.002, eff_cfg.critical_path_min_weight * cpu_per_e * 0.5), 5)
            eff_cfg = replace(
                eff_cfg,
                npu_base_ms=0.11,
                npu_per_expert_ms=npu_per_e,
                cpu_base_ms=0.08,
                cpu_per_expert_ms=cpu_per_e,
            )
        self.config = eff_cfg

        if self.active_slots < 1:
            raise ValueError("UnifiedG32ExpertPool requires active_slots >= 1")

        # Allocate packed NPU cache tensors matching either 1C2V mxfp4_grouped (4 segs)
        # or 1C2V int4_g32_grouped (6 segs).
        with torch.npu.device(self.device):
            if self.is_mxfp4:
                self.w13_packed = torch.empty(
                    (self.capacity, self.layout[0] // 4), dtype=torch.int32, device=self.device
                )
                self.w13_scales = torch.empty(
                    (self.capacity, self.layout[1]), dtype=torch.uint8, device=self.device
                )
                self.w2_packed = torch.empty(
                    (self.capacity, self.layout[2] // 4), dtype=torch.int32, device=self.device
                )
                self.w2_scales = torch.empty(
                    (self.capacity, self.layout[3]), dtype=torch.uint8, device=self.device
                )
                self.weights: tuple[torch.Tensor, ...] = (
                    self.w13_packed,
                    self.w13_scales,
                    self.w2_packed,
                    self.w2_scales,
                )
            else:
                self.w13_codes = torch.empty((self.capacity, self.layout[0]), dtype=torch.uint8, device=self.device)
                self.w13_factors = torch.empty((self.capacity, self.layout[1]), dtype=torch.uint8, device=self.device)
                self.w13_units = torch.empty((self.capacity, 2 * self.i), dtype=torch.float32, device=self.device)
                self.w2_codes = torch.empty((self.capacity, self.layout[3]), dtype=torch.uint8, device=self.device)
                self.w2_factors = torch.empty((self.capacity, self.layout[4]), dtype=torch.uint8, device=self.device)
                self.w2_units = torch.empty((self.capacity, self.h), dtype=torch.float32, device=self.device)
                self.weights = (
                    self.w13_codes,
                    self.w13_factors,
                    self.w13_units,
                    self.w2_codes,
                    self.w2_factors,
                    self.w2_units,
                )
            self.copy_stream = torch.npu.Stream(device=self.device)

        # Pre-slice zero-copy (1, ...) panel views per slot for Streaming Prefill resident skip
        self._slot_panels: list[tuple[torch.Tensor, ...]] = [
            tuple(w[slot : slot + 1] for w in self.weights)
            for slot in range(self.capacity)
        ]

        self.staging = NumaStagingBanks(
            self.h,
            self.i,
            self.spare_slots,
            device=self.device,
            numa_node=numa_node,
            weight_format=self.weight_format,
        )
        self.bank_done: list[torch.npu.Event | None] = [None] * self.staging.num_banks

        # Dedicated background CPU exporter bound to NPU-local NUMA node when available
        self._cpu_affinity = (
            node_cpus(self.staging.numa_node) & os.sched_getaffinity(0)
            if self.staging.numa_node is not None
            else set()
        )
        self._exporter = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="g32-cache-export",
            initializer=self._bind_worker,
        )

        # Layer registration & fixed-address NPU tables (created once in initialize())
        self._layers: dict[int, _LayerEntry] = {}
        self._layer_ids: list[int] = []
        self.num_layers = 0
        self.num_experts = 0
        self.slot_table: torch.Tensor | None = None          # [num_layers, num_experts] int32 on NPU
        self.route_histogram: torch.Tensor | None = None     # [num_layers, num_experts + 2] int64 on NPU
        self.host_slot_table: torch.Tensor | None = None     # [num_layers, num_experts] int32 pinned CPU
        self._host_hist_bufs: list[torch.Tensor] = []        # double-buffered pinned CPU histograms
        self._prev_hist: np.ndarray | None = None

        self.controller: CostAwareEMALFUController | None = None
        self._pending: _PendingBatch | None = None
        self._retired: list[tuple[torch.npu.Event, list[int]]] = []
        self._snapshot: tuple[torch.npu.Event, int, int] | None = None  # (event, buf_idx, steps_in_window)
        self._snapshot_cursor = 0
        self._snapshot_event: torch.npu.Event | None = None
        self._publication_event: torch.npu.Event | None = None
        self._read_events: dict[int, torch.npu.Event] = {}

        self._step = 0
        self._steps_since_snapshot = 0
        self._interval = config.update_interval
        self._no_swap_windows = 0
        self._last_hit = 0.0
        self._initialized = False
        self._lock = Lock()
        self._pending_callbacks: list[Callable[[CacheTelemetry], None]] = []

        # Timing diagnostics
        self.timings: dict[str, deque[float]] = {
            "control_us": deque(maxlen=2048),
            "export_ms": deque(maxlen=1024),
            "h2d_ms": deque(maxlen=1024),
            "publish_us": deque(maxlen=1024),
        }

    def _bind_worker(self) -> None:
        if self._cpu_affinity:
            try:
                os.sched_setaffinity(0, self._cpu_affinity)
            except OSError:
                pass

    @property
    def gate_up_weights(self) -> tuple[torch.Tensor, ...]:
        if self.is_mxfp4:
            return (self.w13_packed, self.w13_scales)
        return (self.w13_codes, self.w13_factors, self.w13_units)

    @property
    def down_weights(self) -> tuple[torch.Tensor, ...]:
        if self.is_mxfp4:
            return (self.w2_packed, self.w2_scales)
        return (self.w2_codes, self.w2_factors, self.w2_units)

    def _export_expert_to_host(self, handle: object, expert_id: int, dst_flat: torch.Tensor) -> None:
        if self.is_mxfp4:
            handle.copy_expert_packed_grouped_npu(expert_id, dst_flat)
        else:
            handle.copy_expert_packed_npu(expert_id, dst_flat)

    @property
    def weight_bytes(self) -> int:
        return sum(w.nbytes for w in self.weights)

    def expert_panels(self, slot: int) -> tuple[torch.Tensor, ...]:
        """Return zero-copy 6-tensor ``(1, ...)`` views for a resident slot (used by Streaming Prefill)."""
        return self._slot_panels[slot]

    def register_layer(self, layer_id: int, handle: object, num_experts: int) -> None:
        if self._initialized:
            raise RuntimeError("cannot register new MoE layer after pool initialization")
        layer_id = int(layer_id)
        num_experts = int(num_experts)
        if layer_id in self._layers:
            raise ValueError(f"layer {layer_id} already registered in UnifiedG32ExpertPool")
        if self.num_experts and self.num_experts != num_experts:
            raise ValueError(
                f"inconsistent num_experts across layers: {num_experts} vs {self.num_experts}"
            )
        self.num_experts = num_experts
        self._layers[layer_id] = _LayerEntry(layer_id, -1, handle, num_experts)

    def register_telemetry_callback(self, callback: Callable[[CacheTelemetry], None]) -> None:
        if self.controller is not None:
            self.controller.register_telemetry_callback(callback)
        elif callback not in self._pending_callbacks:
            self._pending_callbacks.append(callback)

    def initialize(self, *, seed_uniform: bool = True, seed_owners: Sequence[tuple[int, int]] | None = None) -> None:
        """Allocate fixed-address NPU slot_table/route_histogram and seed initial active slots."""
        with self._lock:
            if self._initialized:
                return
            if not self._layers:
                raise RuntimeError("no MoE layers registered before UnifiedG32ExpertPool.initialize()")

            self._layer_ids = sorted(self._layers)
            self.num_layers = len(self._layer_ids)
            for row, lid in enumerate(self._layer_ids):
                self._layers[lid].row_idx = row

            max_possible = self.num_layers * self.num_experts
            if self.active_slots > max_possible:
                logger.info(
                    "[UnifiedG32Cache] clamping active_slots %d -> %d (total model experts)",
                    self.active_slots,
                    max_possible,
                )
                self.active_slots = max_possible

            with torch.npu.device(self.device):
                self.host_slot_table = torch.full(
                    (self.num_layers, self.num_experts), -1, dtype=torch.int32, pin_memory=True
                )
                self.slot_table = torch.full(
                    (self.num_layers, self.num_experts), -1, dtype=torch.int32, device=self.device
                )
                self.route_histogram = torch.zeros(
                    (self.num_layers, self.num_experts + 2), dtype=torch.int64, device=self.device
                )
                self._host_hist_bufs = [
                    torch.zeros((self.num_layers, self.num_experts + 2), dtype=torch.int64, pin_memory=True)
                    for _ in range(2)
                ]
                self._prev_hist = np.zeros((self.num_layers, self.num_experts + 2), dtype=np.int64)

            if seed_owners is not None:
                owners = list(seed_owners)
            elif seed_uniform:
                owners = uniform_seed_owners(self._layer_ids, self.num_experts, self.active_slots)
            else:
                owners = []

            self.controller = CostAwareEMALFUController(
                self.config,
                self._layer_ids,
                self.num_experts,
                active_slots=self.active_slots,
                spare_slots=self.capacity - self.active_slots,
                topk=self.topk,
                seed_owners=owners,
            )
            for cb in self._pending_callbacks:
                self.controller.register_telemetry_callback(cb)
            self._pending_callbacks.clear()

            # Stream initial seed experts via bounded staging banks + copy_stream
            if owners:
                self._upload_seed_owners(owners)

            self._initialized = True
            logger.info(
                "[UnifiedG32Cache] initialized layers=%d experts/layer=%d active=%d spare=%d "
                "seeded=%d policy=%s warmstart=%s weights=%.3f GiB",
                self.num_layers,
                self.num_experts,
                self.active_slots,
                self.capacity - self.active_slots,
                len(owners),
                self.config.policy,
                self.config.prefill_warmstart,
                self.weight_bytes / (1 << 30),
            )

    def _upload_seed_owners(self, owners: Sequence[tuple[int, int]]) -> None:
        stream = torch.npu.current_stream(self.device)
        for begin in range(0, len(owners), self.spare_slots):
            bank = (begin // self.spare_slots) % self.staging.num_banks
            if self.bank_done[bank] is not None:
                self.bank_done[bank].synchronize()
            chunk = owners[begin : begin + self.spare_slots]
            for row, (layer_id, expert_id) in enumerate(chunk):
                handle = self._layers[layer_id].handle
                self._export_expert_to_host(handle, expert_id, self.staging.flat_views[bank][row])
            slots = list(range(begin, begin + len(chunk)))
            event = self._submit_upload(slots, bank)
            stream.wait_event(event)
            for slot, (layer_id, expert_id) in zip(slots, chunk):
                row_idx = self._layers[layer_id].row_idx
                self.host_slot_table[row_idx, expert_id] = slot
        with torch.npu.device(self.device), torch.npu.stream(stream):
            self.slot_table.copy_(self.host_slot_table, non_blocking=True)
            pub = torch.npu.Event()
            pub.record(stream)
            self._publication_event = pub

    def _submit_upload(self, dst_slots: Sequence[int], bank: int) -> torch.npu.Event:
        with torch.npu.device(self.device), torch.npu.stream(self.copy_stream):
            begin_ev = torch.npu.Event(enable_timing=True)
            begin_ev.record(self.copy_stream)
            for row, slot in enumerate(dst_slots):
                src_panels = self.staging.panel_views[bank][row]
                for target, source in zip(self.weights, src_panels):
                    target[slot].copy_(source, non_blocking=True)
            done_ev = torch.npu.Event(enable_timing=True)
            done_ev.record(self.copy_stream)
        self.bank_done[bank] = done_ev
        self._last_upload_begin = begin_ev
        return done_ev

    def layer_row(self, layer_id: int) -> int:
        return self._layers[int(layer_id)].row_idx

    def layer_slot_table(self, layer_id: int) -> torch.Tensor:
        if not self._initialized or self.slot_table is None:
            raise RuntimeError("UnifiedG32ExpertPool has not been initialized")
        return self.slot_table[self._layers[int(layer_id)].row_idx]

    def layer_histogram(self, layer_id: int) -> torch.Tensor:
        if not self._initialized or self.route_histogram is None:
            raise RuntimeError("UnifiedG32ExpertPool has not been initialized")
        return self.route_histogram[self._layers[int(layer_id)].row_idx]

    def lookup_resident_slots(self, layer_id: int, expert_ids: Iterable[int]) -> dict[int, int]:
        """Zero-sync host lookup of already-resident experts for Streaming Prefill skip."""
        if not self._initialized or self.host_slot_table is None or layer_id not in self._layers:
            return {}
        row = self._layers[int(layer_id)].row_idx
        table_row = self.host_slot_table[row]
        result: dict[int, int] = {}
        for expert in expert_ids:
            e = int(expert)
            if 0 <= e < self.num_experts:
                slot = int(table_row[e].item())
                if slot >= 0:
                    result[e] = slot
        return result

    def copy_slot_from_device_packed(
        self,
        dst_slot: int,
        packed_device_buf: torch.Tensor,
        *,
        stream: torch.npu.Stream | None = None,
    ) -> None:
        """On-device HBM->HBM promotion from a Streaming Prefill ring slot (zero PCIe!)."""
        flat = packed_device_buf[: self.slot_bytes]
        src_panels = _split_expert_panels(flat, self.layout, self.weight_format)
        target_stream = torch.npu.current_stream(self.device) if stream is None else stream
        with torch.npu.device(self.device), torch.npu.stream(target_stream):
            for target, source in zip(self.weights, src_panels):
                target[dst_slot].copy_(source, non_blocking=True)

    def plan_prefill_coresidency(
        self,
        layer_id: int,
        active: Sequence[tuple[int, int, int]],
        total_routes: int,
        *,
        warmstart: bool = True,
    ) -> tuple[dict[int, int], list[SwapPlan]]:
        """Partition active prefill experts into already-resident skips and zero-PCIe promotions."""
        with self._lock:
            if not self._initialized or self.controller is None or layer_id not in self._layers:
                return {}, []
            # Reclaim any retired slots whose stream events already finished
            self._reclaim_retired_locked()
            # Avoid conflicting with an in-flight decode async replacement batch
            if self._pending is not None:
                self._flush_pending_locked(torch.npu.current_stream(self.device))

            resident_map = self.lookup_resident_slots(layer_id, (e for e, _, _ in active))
            if resident_map:
                self.controller.prefill_resident_skips += len(resident_map)
                self.controller.prefill_pcie_bytes_saved += len(resident_map) * self.slot_bytes

            if not warmstart or not self.config.prefill_warmstart:
                return resident_map, []

            active_counts = [(int(e), int(count)) for e, _, count in active]
            promotions = self.controller.plan_prefill_warmstart(
                int(layer_id),
                active_counts,
                int(total_routes),
                protected_slots=set(resident_map.values()),
            )
            return resident_map, promotions

    def commit_prefill_promotions(
        self,
        layer_id: int,
        promotions: Sequence[SwapPlan],
        ready_event: torch.npu.Event,
        *,
        stream: torch.npu.Stream | None = None,
    ) -> None:
        """Stream-order publish HBM->HBM promoted experts into fixed-address NPU ``slot_table``."""
        if not promotions:
            return
        with self._lock:
            if not self._initialized or self.controller is None:
                return
            target_stream = torch.npu.current_stream(self.device) if stream is None else stream
            retired_slots = self.controller.commit(promotions, from_prefill=True)
            for swap in promotions:
                if swap.victim is not None:
                    v_row = self._layers[swap.victim[0]].row_idx
                    self.host_slot_table[v_row, swap.victim[1]] = -1
                in_row = self._layers[swap.incoming[0]].row_idx
                self.host_slot_table[in_row, swap.incoming[1]] = swap.dst_slot
            with torch.npu.device(self.device), torch.npu.stream(target_stream):
                target_stream.wait_event(ready_event)
                for ev in self._read_events.values():
                    target_stream.wait_event(ev)
                self.slot_table.copy_(self.host_slot_table, non_blocking=True)
                pub = torch.npu.Event()
                pub.record(target_stream)
                self._publication_event = pub
                if retired_slots:
                    self._retired.append((pub, retired_slots))
            self.controller._emit_telemetry()

    def abort_prefill_promotions(self, promotions: Sequence[SwapPlan]) -> None:
        if not promotions:
            return
        with self._lock:
            if self.controller is not None:
                self.controller.abort(promotions)

    def _reclaim_retired_locked(self) -> None:
        if not self._retired or self.controller is None:
            return
        still_busy: list[tuple[torch.npu.Event, list[int]]] = []
        for ev, slots in self._retired:
            if ev.query():
                self.controller.recycle(slots)
            else:
                still_busy.append((ev, slots))
        self._retired = still_busy

    def _publish_pending_locked(self, pending: _PendingBatch, stream: torch.npu.Stream) -> None:
        started = time.perf_counter_ns()
        retired_slots = self.controller.commit(pending.plan, from_prefill=False)
        for swap in pending.plan:
            if swap.victim is not None:
                v_row = self._layers[swap.victim[0]].row_idx
                self.host_slot_table[v_row, swap.victim[1]] = -1
            in_row = self._layers[swap.incoming[0]].row_idx
            self.host_slot_table[in_row, swap.incoming[1]] = swap.dst_slot

        with torch.npu.device(self.device), torch.npu.stream(stream):
            if pending.copy_done is not None:
                stream.wait_event(pending.copy_done)
            for ev in self._read_events.values():
                stream.wait_event(ev)
            self.slot_table.copy_(self.host_slot_table, non_blocking=True)
            pub = torch.npu.Event()
            pub.record(stream)
            self._publication_event = pub
            if retired_slots:
                self._retired.append((pub, retired_slots))

        if pending.upload_begin is not None and pending.copy_done is not None and pending.copy_done.query():
            try:
                self.timings["h2d_ms"].append(float(pending.upload_begin.elapsed_time(pending.copy_done)))
            except Exception:
                pass
        self.timings["export_ms"].append(pending.export_ms)
        self.timings["publish_us"].append((time.perf_counter_ns() - started) / 1e3)
        self._pending = None

    def _poll_pending_locked(self, stream: torch.npu.Stream) -> bool:
        """Advance async export -> H2D -> stream-ordered publication without blocking."""
        self._reclaim_retired_locked()
        pending = self._pending
        if pending is None:
            return False

        if pending.copy_done is None:
            if not pending.future.done():
                return False
            try:
                export_ms, upload_begin, copy_done = pending.future.result()
                pending.export_ms = float(export_ms)
                pending.upload_begin = upload_begin
                pending.copy_done = copy_done
            except Exception:
                self.controller.abort(pending.plan)
                self._pending = None
                logger.exception("[UnifiedG32Cache] async export failed; keeping old slot_table")
                return False
            if not pending.copy_done.query():
                return False

        if not pending.copy_done.query():
            return False

        self._publish_pending_locked(pending, stream)
        return True

    def _flush_pending_locked(self, stream: torch.npu.Stream) -> bool:
        """Synchronously complete any in-flight replacement batch and publish it."""
        pending = self._pending
        if pending is None:
            return False
        if pending.copy_done is None:
            try:
                export_ms, upload_begin, copy_done = pending.future.result()
                pending.export_ms = float(export_ms)
                pending.upload_begin = upload_begin
                pending.copy_done = copy_done
            except Exception:
                self.controller.abort(pending.plan)
                self._pending = None
                raise
        pending.copy_done.synchronize()
        self._publish_pending_locked(pending, stream)
        return True

    def _start_async_plan_locked(self, plan: list[SwapPlan]) -> None:
        if not plan:
            return
        bank = self.controller.generation % self.staging.num_banks
        prev_done = self.bank_done[bank]
        dst_slots = [s.dst_slot for s in plan]

        def _export() -> tuple[float, torch.npu.Event, torch.npu.Event]:
            t0 = time.perf_counter_ns()
            with torch.npu.device(self.device):
                if prev_done is not None:
                    prev_done.synchronize()
                for row, swap in enumerate(plan):
                    layer_id, expert_id = swap.incoming
                    handle = self._layers[layer_id].handle
                    self._export_expert_to_host(handle, expert_id, self.staging.flat_views[bank][row])
                export_ms = (time.perf_counter_ns() - t0) / 1e6
                # Submit H2D on copy_stream from background thread to keep main decode thread stall-free!
                copy_done = self._submit_upload(dst_slots, bank)
                upload_begin = self._last_upload_begin
            return export_ms, upload_begin, copy_done

        future = self._exporter.submit(_export)
        self._pending = _PendingBatch(plan=plan, bank=bank, future=future)

    def schedule_swaps(self, plan: list[SwapPlan], *, synchronous: bool = False, stream: torch.npu.Stream | None = None) -> bool:
        """Explicitly enqueue (and optionally flush) a replacement plan (useful for tests/warmups)."""
        with self._lock:
            if not self._initialized or self.controller is None or not plan:
                return False
            target_stream = torch.npu.current_stream(self.device) if stream is None else stream
            if self._pending is not None:
                self._flush_pending_locked(target_stream)
            self._start_async_plan_locked(plan)
            if synchronous:
                return self._flush_pending_locked(target_stream)
            return True

    def flush_pending(self, *, stream: torch.npu.Stream | None = None) -> bool:
        """Wait for any in-flight async replacement batch and publish its ``slot_table`` update."""
        with self._lock:
            if not self._initialized:
                return False
            target_stream = torch.npu.current_stream(self.device) if stream is None else stream
            published = self._flush_pending_locked(target_stream)
            self._reclaim_retired_locked()
            return published

    def drain_histogram_now(self, *, steps_in_window: int = 1, stream: torch.npu.Stream | None = None) -> tuple[int, int]:
        """Synchronous histogram drain + EMA observation (convenience for eager benchmarks/tests)."""
        with self._lock:
            if not self._initialized or self.controller is None:
                return 0, 0
            target_stream = torch.npu.current_stream(self.device) if stream is None else stream
            with torch.npu.device(self.device), torch.npu.stream(target_stream):
                for ev in self._read_events.values():
                    target_stream.wait_event(ev)
                buf = self._host_hist_bufs[self._snapshot_cursor]
                self._snapshot_cursor = (self._snapshot_cursor + 1) % len(self._host_hist_bufs)
                buf.copy_(self.route_histogram, non_blocking=False)
            snap = buf.numpy()
            delta = snap - self._prev_hist
            self._prev_hist = snap.copy()
            return self.controller.observe_window(delta, steps_in_window=steps_in_window)

    def before_step(self, *, stream: torch.npu.Stream | None = None) -> None:
        """Graph-outside maintenance boundary invoked once per decode/verify step.

        Completely zero-sync on the hot path:
          - Reclaims retired slots via non-blocking ``Event.query()``
          - Advances/publishes completed async H2D batches via stream-ordered ``slot_table.copy_``
          - Consumes completed async D2H histogram snapshots and plans the next replacement batch
          - Schedules the next async D2H histogram copy at interval boundaries
        """
        with self._lock:
            if not self._initialized or self.controller is None or self.config.policy == "off":
                return
            t0 = time.perf_counter_ns()
            target_stream = torch.npu.current_stream(self.device) if stream is None else stream

            # 1. Reclaim retired slots & publish ready async replacement batch
            self._poll_pending_locked(target_stream)

            # 2. Consume finished async histogram snapshot (zero host sync!)
            if self._snapshot is not None:
                ev, buf_idx, steps_in_win = self._snapshot
                if ev.query():
                    self._snapshot = None
                    snap = self._host_hist_bufs[buf_idx].numpy()
                    delta = snap - self._prev_hist
                    self._prev_hist = snap.copy()
                    routes, hits = self.controller.observe_window(
                        delta, steps_in_window=steps_in_win
                    )
                    hit_rate = 0.0 if routes == 0 else hits / routes
                    plan: list[SwapPlan] = []
                    if self._pending is None and self.config.policy in ("cost_aware", "ema_lfu"):
                        plan = self.controller.plan()
                        if plan:
                            self._start_async_plan_locked(plan)
                    if self.config.adaptive_interval:
                        if plan or hit_rate < self._last_hit - self._HIT_DROP_RESET:
                            self._interval = self.config.update_interval
                            self._no_swap_windows = 0
                        else:
                            self._no_swap_windows += 1
                            if self._no_swap_windows >= self._STABLE_WINDOWS_TO_GROW:
                                self._interval = min(
                                    self._interval * 2,
                                    self.config.update_interval * self._MAX_INTERVAL_MULTIPLIER,
                                )
                                self._no_swap_windows = 0
                    self._last_hit = hit_rate

            # 3. Advance step counter and schedule async D2H histogram drain at interval boundary
            self._step += 1
            self._steps_since_snapshot += 1
            if (
                self._snapshot is None
                and self._step > 0
                and self._step >= self.config.warmup_steps
                and (self._step - self.config.warmup_steps) % self._interval == 0
            ):
                buf_idx = self._snapshot_cursor
                self._snapshot_cursor = (self._snapshot_cursor + 1) % len(self._host_hist_bufs)
                with torch.npu.device(self.device), torch.npu.stream(target_stream):
                    for ev in self._read_events.values():
                        target_stream.wait_event(ev)
                    self._host_hist_bufs[buf_idx].copy_(self.route_histogram, non_blocking=True)
                    ev = torch.npu.Event()
                    ev.record(target_stream)
                self._snapshot = (ev, buf_idx, self._steps_since_snapshot)
                self._snapshot_event = ev
                self._steps_since_snapshot = 0

            self.timings["control_us"].append((time.perf_counter_ns() - t0) / 1e3)

    def before_replay(self, *, stream: torch.npu.Stream | None = None) -> None:
        """Order upcoming NPU Graph replay stream after any pending publication/snapshot."""
        if not self._initialized:
            return
        target_stream = torch.npu.current_stream(self.device) if stream is None else stream
        if self._snapshot_event is not None:
            target_stream.wait_event(self._snapshot_event)
        if self._publication_event is not None:
            target_stream.wait_event(self._publication_event)

    def record_use(self, *, stream: torch.npu.Stream | None = None) -> None:
        """Record stream read-completion event after replay/eager step to guard slot recycling."""
        if not self._initialized or torch.npu.is_current_stream_capturing():
            return
        target_stream = torch.npu.current_stream(self.device) if stream is None else stream
        skey = int(target_stream.npu_stream)
        ev = self._read_events.get(skey)
        if ev is None:
            ev = torch.npu.Event()
            self._read_events[skey] = ev
        ev.record(target_stream)

    def telemetry(self) -> CacheTelemetry:
        if self.controller is None:
            return CacheTelemetry(
                step=self._step,
                window=0,
                hit_rate=0.0,
                window_hit_rate=0.0,
                cpu_miss_ratio=1.0,
                avg_active_experts=0.0,
                avg_miss_experts=0.0,
                active_slots=0,
                capacity_slots=self.capacity,
                replacements=0,
                prefill_promotions=0,
                prefill_resident_skips=0,
                prefill_pcie_bytes_saved=0,
            )
        return self.controller.telemetry()

    def metrics(self) -> dict:
        tel = self.telemetry()
        def _summary(values: deque[float]) -> dict:
            if not values:
                return {"samples": 0, "median": None, "p95": None, "max": None}
            ordered = sorted(values)
            return {
                "samples": len(ordered),
                "median": ordered[len(ordered) // 2],
                "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
                "max": ordered[-1],
            }
        return {
            "telemetry": tel.__dict__,
            "weight_bytes": self.weight_bytes,
            "slot_bytes": self.slot_bytes,
            "interval": self._interval,
            "timing": {k: _summary(v) for k, v in self.timings.items()},
        }

    def close(self) -> None:
        try:
            self._exporter.shutdown(wait=True, cancel_futures=False)
        except Exception:
            pass
        try:
            torch.npu.synchronize(self.device)
        except Exception:
            pass
        self._hybrid_workspace = None
        self.staging.close()


class UnifiedG32CacheManager:
    """Process-wide coordinator owning role-scoped ``UnifiedG32ExpertPool`` instances."""

    def __init__(self, config: UnifiedCacheConfig):
        config.validate()
        self.config = config
        self.pools: dict[str, UnifiedG32ExpertPool] = {}
        self.local = local()
        self._lock = Lock()
        self._callbacks: list[Callable[[CacheTelemetry], None]] = []

    def register_telemetry_callback(self, callback: Callable[[CacheTelemetry], None]) -> None:
        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)
            for pool in self.pools.values():
                pool.register_telemetry_callback(callback)

    def register_layer(
        self,
        *,
        role: str = "target",
        layer_id: int,
        handle: object,
        num_experts: int,
        hidden: int,
        intermediate: int,
        topk: int = 6,
        device: str | torch.device | None = None,
        weight_format: str = "quarot_g32",
    ) -> UnifiedG32ExpertPool | None:
        if not self.config.enabled:
            return None
        dev = (
            torch.device("npu", torch.npu.current_device())
            if device is None
            else npu_device(device)
        )
        with self._lock:
            pool = self.pools.get(role)
            if pool is None:
                pool = UnifiedG32ExpertPool(
                    hidden,
                    intermediate,
                    self.config,
                    device=dev,
                    topk=topk,
                    weight_format=weight_format,
                )
                for cb in self._callbacks:
                    pool.register_telemetry_callback(cb)
                self.pools[role] = pool
            elif (pool.h, pool.i, pool.device, pool.weight_format) != (
                int(hidden),
                int(intermediate),
                dev,
                str(weight_format),
            ):
                raise ValueError(
                    f"role {role!r} geometry/format mismatch: "
                    f"{(hidden, intermediate, dev, weight_format)} vs "
                    f"{(pool.h, pool.i, pool.device, pool.weight_format)}"
                )
            pool.register_layer(layer_id, handle, num_experts)
            return pool

    def initialize(self, *, seed_uniform: bool = True) -> None:
        for pool in self.pools.values():
            pool.initialize(seed_uniform=seed_uniform)

    def before_step(self) -> None:
        for pool in self.pools.values():
            if not pool._initialized:
                pool.initialize(seed_uniform=True)
            pool.before_step()

    def before_replay(self) -> None:
        for pool in self.pools.values():
            if not pool._initialized:
                pool.initialize(seed_uniform=True)
            pool.before_replay()

    def record_use(self) -> None:
        for pool in self.pools.values():
            pool.record_use()

    def telemetry(self, role: str = "target") -> CacheTelemetry | None:
        pool = self.pools.get(role)
        return None if pool is None else pool.telemetry()

    def close(self) -> None:
        for pool in self.pools.values():
            pool.close()
        self.pools.clear()


_global_manager: UnifiedG32CacheManager | None = None
_global_lock = Lock()


def get_unified_cache_manager(
    config: UnifiedCacheConfig | None = None,
) -> UnifiedG32CacheManager | None:
    global _global_manager
    with _global_lock:
        if _global_manager is None:
            if config is None:
                return None
            _global_manager = UnifiedG32CacheManager(config)
        elif config is not None and _global_manager.config != config:
            raise ValueError("inconsistent UnifiedCacheConfig in one process")
        return _global_manager


def reset_unified_cache_manager() -> None:
    global _global_manager
    with _global_lock:
        if _global_manager is not None:
            _global_manager.close()
            _global_manager = None
