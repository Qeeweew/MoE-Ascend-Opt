#pragma once
#include <cstdint>
#include <common/arch2201.h>
#include <w8a8/arena.h>
#if defined(__NPU_ARCH__)
#define W8A8_HOST_DEVICE __aicore__
#else
#define W8A8_HOST_DEVICE
#endif
namespace w8a8 {
// Host-only planning descriptor. Device launch carries addresses and runtime row extent.
struct Arguments {
    uintptr_t x, weight, as, ws, out, workspace;
    int64_t m;
    uint32_t k, n, batches, cores, group_size, bm, bn, pack;
    bool nz, macro;
};
struct Sources {
    uintptr_t x, weight, as, ws, out, workspace;
    int64_t rows;
};
inline constexpr uint32_t kPanelSlots = 2;
inline constexpr uint32_t kOperandSlots = 2;
// The split-group stage has a two-group panel capacity. Actual packed/tail
// group counts remain runtime; larger custom panels use ordinary blocked.
inline constexpr uint32_t kSplitGroupCapacity = 2;
static_assert(kSplitGroupCapacity == SplitVectorStorage::kGroups);
W8A8_HOST_DEVICE constexpr bool uses_split_group(const Arguments &args) {
    return args.group_size == 256 && args.bm == SplitVectorStorage::kRows &&
           args.bn == 2 * SplitVectorStorage::kColumns && args.batches > 1 &&
           args.pack <= kSplitGroupCapacity;
}
// Expand at most one four-group arithmetic stage, with runtime guards and
// another stage for larger custom packs. This bounds code size, not K/pack.
inline constexpr uint32_t kGroupStageCapacity = 4;
inline constexpr uint32_t kMacroBridgeSlots = 4;
// Macro reuse schedules a 2x2 block of these Cube products. Host legality
// checks and the device pipeline share the actual extents, not capacities.
inline constexpr uint32_t kMacroTileRows = 128;
inline constexpr uint32_t kMacroTileColumns = 128;
inline constexpr uint32_t kMaxTileRows = 128;
inline constexpr uint32_t kMaxTileColumns = 256;
inline constexpr uint32_t kMaxGroupElements = 256;
// Prefer two A panels. When a full packed panel would exhaust L1,
// retain two B panels and retire/reload one A panel after the previous compute.
W8A8_HOST_DEVICE constexpr uint32_t activation_panel_slots(const Arguments &args) {
    return uint64_t(2) * (args.bm + args.bn) * args.pack * args.group_size <= kDirectArenaL1Bytes
               ? 2
               : 1;
}
// A single-output worker can retain the complete short-row activation while
// its two B panels rotate. Return zero when the physical arena cannot hold it.
W8A8_HOST_DEVICE constexpr uint32_t resident_activation_bytes(const Arguments &args) {
    const uint64_t activation = uint64_t(args.bm) * args.k;
    const uint64_t weight = uint64_t(kPanelSlots) * args.bn * args.pack * args.group_size;
    return uses_split_group(args) && activation + weight <= kDirectArenaL1Bytes
               ? uint32_t(activation)
               : 0;
}
W8A8_HOST_DEVICE constexpr uint64_t l1_bytes(const Arguments &args) {
    const uint64_t panel_bytes =
        uint64_t(activation_panel_slots(args) * args.bm + kPanelSlots * args.bn) * args.pack *
        args.group_size;
    const uint32_t resident = resident_activation_bytes(args);
    const uint64_t resident_bytes =
        resident ? resident + uint64_t(kPanelSlots) * args.bn * args.pack * args.group_size : 0;
    return panel_bytes > resident_bytes ? panel_bytes : resident_bytes;
}
// A partial final worker wave may divide its full row tiles into equal
// runtime subtiles. Storage strides do not change. Each AIV keeps at least
// 16 rows so its scale imports and vector repeats stay naturally aligned.
struct TailWaveSchedule {
    int64_t original_tasks, full_wave_tasks, tasks;
    uint32_t pieces = 1, shift = 0;
    W8A8_HOST_DEVICE constexpr explicit TailWaveSchedule(const Arguments &args)
        : TailWaveSchedule(args.m, args.bm, args.n / args.bn, args.batches, args.cores,
                           activation_panel_slots(args)) {}
    W8A8_HOST_DEVICE constexpr TailWaveSchedule(int64_t rows, uint32_t tile_rows,
        uint32_t column_tiles, uint32_t batches, uint32_t workers, uint32_t activation_slots)
        : original_tasks(((rows + tile_rows - 1) / tile_rows) * column_tiles * batches),
          full_wave_tasks(original_tasks / workers * workers), tasks(original_tasks) {
        const uint32_t remainder = original_tasks % workers;
        if (tile_rows == 128 && rows % tile_rows == 0 && remainder && original_tasks >= workers &&
            activation_slots == kPanelSlots) {
            while (pieces * 2 <= tile_rows / 32 && remainder * pieces * 2 <= workers) {
                pieces *= 2;
                ++shift;
            }
            tasks = full_wave_tasks + int64_t(remainder) * pieces;
        }
    }
};
// Row splitting is the 128-row, two-L0C-slot dataflow. The C0 budget
// bounds its column extent to128, and each paired AIV owns64 complete rows.
inline constexpr uint32_t kRowSplitTileRows = kMaxTileRows;
inline constexpr uint32_t kRowSplitTileColumns =
    arch2201::kL0CBytes / (kOperandSlots * kRowSplitTileRows * sizeof(int32_t));
static_assert(kRowSplitTileColumns == 128);
struct BlockedVectorLayout {
    uint32_t rows = 0, columns = 0, part_bytes = 0, activation_bytes = 0, weight_bytes = 0;
    uint32_t activation_offset = 0, weight_offset = 0, coefficient_offset = 0,
             coefficient_bytes = 0;
    uint32_t accumulator_offset = 0, output_offset = 0, broadcast_offset = 0, total_bytes = 0;
    bool split_rows = false;
    W8A8_HOST_DEVICE constexpr BlockedVectorLayout(const Arguments &args)
        : BlockedVectorLayout(args, args.bm == kRowSplitTileRows) {}
    W8A8_HOST_DEVICE constexpr BlockedVectorLayout(const Arguments &args, bool row_split)
        : BlockedVectorLayout(args, row_split, uses_split_group(args)) {}
    W8A8_HOST_DEVICE constexpr BlockedVectorLayout(const Arguments &args, bool row_split,
                                                   bool split_storage) {
        split_rows = row_split;
        const uint32_t storage_groups = split_storage ? SplitVectorStorage::kGroups : args.pack;
        rows = split_storage ? SplitVectorStorage::kRows
               : split_rows  ? kRowSplitTileRows / 2
                             : args.bm;
        columns = split_storage ? SplitVectorStorage::kColumns
                  : split_rows  ? kRowSplitTileColumns
                                : args.bn / 2;
        part_bytes = storage_groups * rows * columns * sizeof(uint16_t);
        activation_offset = kPanelSlots * part_bytes;
        activation_bytes = storage_groups * rows * sizeof(uint16_t);
        weight_offset = activation_offset + kPanelSlots * activation_bytes;
        weight_bytes = storage_groups * columns * sizeof(uint16_t);
        // A 512-byte bank phase separates FP16 sources from the FP32
        // accumulator. Keep that phase when runtime pack is odd.
        constexpr uint32_t kCoefficientBankPhaseBytes = 512;
        const uint32_t coefficient_end = weight_offset + kPanelSlots * weight_bytes;
        const uint32_t coefficient_base =
            split_rows ? (coefficient_end + kCoefficientBankPhaseBytes - 1) /
                             kCoefficientBankPhaseBytes * kCoefficientBankPhaseBytes
                       : coefficient_end;
        coefficient_offset = coefficient_base + (split_rows ? 2 * columns * sizeof(uint16_t) : 0);
        coefficient_bytes = (rows + (split_rows ? 3 : 1)) * columns * sizeof(uint16_t);
        accumulator_offset = coefficient_base + coefficient_bytes + (split_rows ? rows * 32 : 0);
        output_offset = accumulator_offset + rows * columns * sizeof(float);
        broadcast_offset = split_rows ? coefficient_base + coefficient_bytes
                                      : output_offset + rows * columns * sizeof(uint16_t);
        total_bytes = split_rows ? output_offset + rows * (columns / 2) * sizeof(uint16_t)
                                 : broadcast_offset + rows * 16 * sizeof(uint16_t);
    }
};
static_assert(BlockedVectorLayout(Arguments{}, false, true).total_bytes <= arch2201::kUbBytes);
static_assert(kMaxTileRows * kMaxGroupElements <= OperandStorage::kActivationSlotBytes);
static_assert(kRowSplitTileRows * kRowSplitTileColumns * sizeof(int32_t) <=
              OperandStorage::kAccumulatorSlotBytes);

struct MacroVectorLayout {
    uint32_t activation = 0, weight = 0, coefficient = 0, broadcast = 0, total = 0, output = 0,
             bytes = 0;
    W8A8_HOST_DEVICE constexpr MacroVectorLayout(uint32_t rows, uint32_t columns) {
        const uint32_t vector_rows = rows / 2;
        activation = 2 * vector_rows * columns * sizeof(uint16_t);
        weight = activation + 2 * 2 * rows * sizeof(uint16_t);
        const uint32_t coefficient_base = weight + 2 * 2 * columns * sizeof(uint16_t);
        coefficient = coefficient_base + 2 * columns * sizeof(uint16_t);
        broadcast = coefficient_base + (vector_rows + 3) * columns * sizeof(uint16_t);
        // BRCB writes one 32-byte block (16 half values) per row.
        total = broadcast + vector_rows * 16 * sizeof(uint16_t);
        output = total + 4 * vector_rows * columns * sizeof(float);
        bytes = output + vector_rows * (columns / 2) * sizeof(uint16_t);
    }
};

W8A8_HOST_DEVICE constexpr uint64_t bridge_elements(const Arguments &args) {
    return args.macro ? uint64_t(kMacroBridgeSlots) * 4 * args.bm * args.bn
                      : uint64_t(kPanelSlots) * args.pack * args.bm * args.bn;
}
} // namespace w8a8
extern "C" void dsv41_w8a8_quantize_launch(void *stream, const w8a8::Arguments &);
extern "C" void dsv41_w8a8_launch(void *stream, const w8a8::Arguments &);

#undef W8A8_HOST_DEVICE
