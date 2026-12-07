"""Shared grouped co-residency prefill execution base for 1C2V G32 and MXFP4.

Owns all format-agnostic tiled metadata planning, pinned metadata ring upload,
AoS->SoA super-slot unpacking, and resident/streamed tile dispatch so
``G32PrefillExecution`` and ``MXFP4GroupedPrefillExecution`` only implement
their format-specific buffers and ``_run_tile``.
"""

from __future__ import annotations

import torch
import torch_npu  # noqa: F401

_META_WORDS = 4
_META_VERSION = 1
_META_ALIGN_WORDS = 8  # 32-byte alignment for device metadata slices
_META_RING_SLOTS = 4
_META_RING_INIT_WORDS = 4096


def _align_meta_words(words: int) -> int:
    return ((int(words) + _META_ALIGN_WORDS - 1) // _META_ALIGN_WORDS) * _META_ALIGN_WORDS


def build_grouped_tile_plan(
    entries: list[tuple[int, int, int]],
    tile_cap: int,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Pack contiguous ``(slot_id, packed_offset, count)`` entries into ``<= tile_cap`` tiles."""
    tiles: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    cur_entries: list[tuple[int, int, int]] = []
    cur_offset = 0
    cur_rows = 0

    for slot_id, offset, count in entries:
        rem = int(count)
        pos = int(offset)
        while rem > 0:
            if cur_rows == 0:
                cur_offset = pos
            space = tile_cap - cur_rows
            if space <= 0:
                tiles.append((cur_offset, cur_rows, cur_entries))
                cur_entries = []
                cur_rows = 0
                cur_offset = pos
                space = tile_cap
            take = rem if rem <= space else space
            cur_entries.append((int(slot_id), cur_rows, take))
            cur_rows += take
            pos += take
            rem -= take
            if cur_rows == tile_cap:
                tiles.append((cur_offset, cur_rows, cur_entries))
                cur_entries = []
                cur_rows = 0

    if cur_rows > 0:
        tiles.append((cur_offset, cur_rows, cur_entries))
    return tiles


class GroupedPrefillExecutionBase:
    """Common metadata ring, AoS->SoA super-slot unpack, and tile runner."""

    def _init_grouped_base(
        self,
        ops,
        slots,
        tile_rows: int,
        group_size: int,
        segment_sizes: tuple[int, ...],
        panel_view_fn,
    ) -> None:
        self.ops = ops
        self.tile = int(tile_rows)
        self.group_size = max(1, int(group_size))
        self.slots = len(slots)
        self._segment_sizes = tuple(int(s) for s in segment_sizes)
        self.group_meta_stride = _align_meta_words(_META_WORDS * (1 + self.group_size))

        dev = ops.device
        eb = sum(self._segment_sizes)
        seg_offsets: list[tuple[int, int]] = []
        cursor = 0
        for sz in self._segment_sizes:
            seg_offsets.append((cursor, cursor + sz))
            cursor += sz

        # Single-expert zero-copy (1, ...) panel views per ring slot
        self.panels = [
            tuple(t[None] for t in panel_view_fn(slot[:eb].split(self._segment_sizes)))
            for slot in slots
        ]

        # Multi-expert AoS->SoA unpack tables (only when group_size > 1)
        if self.group_size > 1:
            g = self.group_size
            self.slot_aos = [slot[: g * eb].view(g, eb) for slot in slots]
            self.soa_bytes = [
                torch.empty((g, sz), device=dev, dtype=torch.uint8)
                for sz in self._segment_sizes
            ]
            self.soa_panels = panel_view_fn(self.soa_bytes)
            self.soa_panel_slices = [
                None,
                *(tuple(w[:gc] for w in self.soa_panels) for gc in range(1, g + 1)),
            ]
            self.unpack_pairs = []
            for aos in self.slot_aos:
                per_g = [None]
                for gc in range(1, g + 1):
                    per_g.append(
                        tuple(
                            (dst[:gc], aos[:gc, s:e])
                            for dst, (s, e) in zip(self.soa_bytes, seg_offsets)
                        )
                    )
                self.unpack_pairs.append(per_g)
        else:
            self.slot_aos = None
            self.soa_bytes = None
            self.soa_panels = None
            self.soa_panel_slices = None
            self.unpack_pairs = None

        # Prebuilt single-expert slot-0 metadata for rows = 0..tile (zero H2D)
        meta = torch.zeros((self.tile + 1, 8), device="cpu", dtype=torch.int32)
        meta[:, 0] = 1
        meta[:, 1] = meta[:, 6] = torch.arange(self.tile + 1, device="cpu", dtype=torch.int32)
        meta[:, 3] = _META_VERSION
        self.meta = meta.to(dev)

        # Rotating pinned metadata ring for one-shot per-layer async H2D upload
        self._meta_ring_host = [
            torch.empty(_META_RING_INIT_WORDS, dtype=torch.int32, pin_memory=True)
            for _ in range(_META_RING_SLOTS)
        ]
        self._meta_ring_dev = [
            torch.empty(_META_RING_INIT_WORDS, dtype=torch.int32, device=dev)
            for _ in range(_META_RING_SLOTS)
        ]
        self._meta_ring_copied = [torch.npu.Event() for _ in range(_META_RING_SLOTS)]
        self._meta_ring_used = [False] * _META_RING_SLOTS
        self._meta_ring_cursor = 0
        init_meta_cap = max(self.group_meta_stride, _META_WORDS * 513)
        self._batch_meta_dev = torch.zeros(init_meta_cap, dtype=torch.int32, device=dev)

    def _base_workspace_bytes(self) -> int:
        tensors = [self.meta, self._batch_meta_dev, *self._meta_ring_dev]
        if self.soa_bytes is not None:
            tensors.extend(self.soa_bytes)
        return sum(t.nbytes for t in tensors)

    def _ensure_batch_meta_capacity(self, num_weight_experts: int) -> None:
        required = _META_WORDS * (1 + int(num_weight_experts))
        if required > self._batch_meta_dev.numel():
            self._batch_meta_dev = torch.zeros(
                required, dtype=torch.int32, device=self.ops.device
            )

    def _upload_flat_metadata(self, flat: list[int], stream: torch.npu.Stream) -> torch.Tensor:
        total_words = len(flat)
        mslot = self._meta_ring_cursor % _META_RING_SLOTS
        self._meta_ring_cursor += 1
        if self._meta_ring_used[mslot]:
            self._meta_ring_copied[mslot].synchronize()
        if total_words > self._meta_ring_host[mslot].numel():
            new_cap = max(total_words, self._meta_ring_host[mslot].numel() * 2)
            self._meta_ring_host[mslot] = torch.empty(new_cap, dtype=torch.int32, pin_memory=True)
            self._meta_ring_dev[mslot] = torch.empty(
                new_cap, dtype=torch.int32, device=self.ops.device
            )
        host_buf = self._meta_ring_host[mslot][:total_words]
        host_buf.copy_(torch.tensor(flat, dtype=torch.int32))
        dev_buf = self._meta_ring_dev[mslot]
        dev_buf[:total_words].copy_(host_buf, non_blocking=True)
        self._meta_ring_copied[mslot].record(stream)
        self._meta_ring_used[mslot] = True
        return dev_buf

    def prepare_layer_metadata(
        self,
        res_tile_plan: list[tuple[int, int, list[tuple[int, int, int]]]],
        group_tile_plans: list[tuple[int, list[tuple[int, int, list[tuple[int, int, int]]]]]],
        stream: torch.npu.Stream,
    ) -> tuple[torch.Tensor | None, list[tuple[int, int]], list[list[torch.Tensor | None]]]:
        """Upload all resident + streamed grouped metadata for a layer in one async H2D."""
        flat: list[int] = []
        res_slices: list[tuple[int, int]] = []
        for _offset, total_rows, tile_entries in res_tile_plan:
            start = len(flat)
            flat.extend((len(tile_entries), total_rows, 0, _META_VERSION))
            for slot_id, local_begin, row_count in tile_entries:
                flat.extend((slot_id, local_begin, row_count, 0))
            res_slices.append((start, len(flat) - start))

        if flat and (len(flat) % _META_ALIGN_WORDS):
            flat.extend([0] * (_META_ALIGN_WORDS - (len(flat) % _META_ALIGN_WORDS)))

        group_meta_spans: list[list[tuple[int, int] | None]] = []
        for g_count, tile_plan in group_tile_plans:
            spans: list[tuple[int, int] | None] = []
            if g_count == 1:
                spans.extend(None for _ in tile_plan)
            else:
                req = _align_meta_words(_META_WORDS * (1 + g_count))
                for _offset, total_rows, tile_entries in tile_plan:
                    start = len(flat)
                    flat.extend((len(tile_entries), total_rows, 0, _META_VERSION))
                    for slot_id, local_begin, row_count in tile_entries:
                        flat.extend((slot_id, local_begin, row_count, 0))
                    used = len(flat) - start
                    if used < req:
                        flat.extend([0] * (req - used))
                    spans.append((start, req))
            group_meta_spans.append(spans)

        if not flat:
            return None, res_slices, [[None for _ in spans] for spans in group_meta_spans]

        dev_buf = self._upload_flat_metadata(flat, stream)
        group_meta_views = [
            [None if span is None else dev_buf[span[0] : span[0] + span[1]] for span in spans]
            for spans in group_meta_spans
        ]
        return dev_buf, res_slices, group_meta_views

    def unpack_super_slot(self, slot: int, group_count: int) -> tuple[torch.Tensor, ...]:
        if group_count == 1:
            return self.panels[slot]
        for dst, src in self.unpack_pairs[slot][group_count]:
            dst.copy_(src)
        return self.soa_panel_slices[group_count]

    def run_resident_plan(
        self,
        panels: tuple[torch.Tensor, ...],
        tile_plan: list[tuple[int, int, list[tuple[int, int, int]]]],
        dev_meta_buf: torch.Tensor | None,
        meta_slices: list[tuple[int, int]],
        act_inputs,
        packed_order: torch.Tensor,
        packed_tokens: torch.Tensor | None,
        packed_scales: torch.Tensor | None,
        packed_weights: torch.Tensor | None,
        weights: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if not tile_plan:
            return
        self._ensure_batch_meta_capacity(int(panels[0].shape[0]))
        batch_meta = self._batch_meta_dev
        for (offset, rows, tile_entries), (meta_off, meta_len) in zip(tile_plan, meta_slices):
            batch_meta[:meta_len].copy_(dev_meta_buf[meta_off : meta_off + meta_len])
            self._run_tile(
                panels,
                batch_meta,
                offset,
                rows,
                tile_entries,
                act_inputs,
                packed_order,
                packed_tokens,
                packed_scales,
                packed_weights,
                weights,
                output,
            )

    def run_super_slot_plan(
        self,
        slot: int,
        group_count: int,
        tile_plan: list[tuple[int, int, list[tuple[int, int, int]]]],
        meta_views: list[torch.Tensor | None],
        act_inputs,
        packed_order: torch.Tensor,
        packed_tokens: torch.Tensor | None,
        packed_scales: torch.Tensor | None,
        packed_weights: torch.Tensor | None,
        weights: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if not tile_plan:
            return
        panels = self.unpack_super_slot(slot, group_count)
        for (offset, rows, tile_entries), meta_view in zip(tile_plan, meta_views):
            plan = self.meta[rows] if meta_view is None else meta_view
            self._run_tile(
                panels,
                plan,
                offset,
                rows,
                tile_entries,
                act_inputs,
                packed_order,
                packed_tokens,
                packed_scales,
                packed_weights,
                weights,
                output,
            )
