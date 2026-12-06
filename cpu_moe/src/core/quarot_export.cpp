#include "quarot_export.h"

#include <arm_neon.h>
#include <algorithm>
#include <cstring>

namespace quarot_g32 {
namespace {
// Addresses for one output channel in the resident eight-channel SDOT panel.
struct ExportRow {
    const uint8_t* codes;
    const uint8_t* factors;
};

// A vector holds four CPU channels x four packed K bytes. Pair the
// nibbles across channels, then transpose the four-by-four byte square.
// Interleaved=false: CPU channels are in natural order (down, or natural gate/up).
// Interleaved=true: CPU channels were un-interleaved from 256-channel checkpoint order.
template<bool Interleaved>
inline void pack_cube_step(const ExportRow* rows, int src, uint8_t* dst) {
    const uint8x16_t transpose = {0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15};
    const auto low = vdupq_n_u8(15);
    uint8x16x4_t lo, hi;
    for (int pair = 0; pair < 4; ++pair) {
        uint8x16_t a, b;
        if constexpr (!Interleaved) {
            const auto first = vreinterpretq_u32_u8(vld1q_u8(rows[pair * 8].codes + src));
            const auto next = vreinterpretq_u32_u8(vld1q_u8(rows[pair * 8 + 4].codes + src));
            a = vreinterpretq_u8_u32(vuzp1q_u32(first, next));
            b = vreinterpretq_u8_u32(vuzp2q_u32(first, next));
        } else {
            // Consecutive CPU channels map to Cube rows c,c+8,c+16,c+24.
            a = vld1q_u8(rows[pair * 2].codes + src);
            b = vld1q_u8(rows[pair * 2 + 1].codes + src);
        }
        lo.val[pair] = vqtbl1q_u8(vorrq_u8(vandq_u8(a, low), vshlq_n_u8(b, 4)), transpose);
        hi.val[pair] = vqtbl1q_u8(vorrq_u8(vshrq_n_u8(a, 4), vbicq_u8(b, low)), transpose);
    }
    if constexpr (!Interleaved) {
        uint32x4x4_t l, h;
        for (int j = 0; j < 4; ++j) {
            l.val[j] = vreinterpretq_u32_u8(lo.val[j]);
            h.val[j] = vreinterpretq_u32_u8(hi.val[j]);
        }
        vst4q_u32(reinterpret_cast<uint32_t*>(dst), l);
        vst4q_u32(reinterpret_cast<uint32_t*>(dst + 256), h);
    } else {
        vst4q_u8(dst, lo);
        vst4q_u8(dst + 256, hi);
    }
}

// Four adjacent K64 pairs stay in a worker L1. Reuse each NR8 source
// panel across the pairs, then publish one consecutive compressed payload.
constexpr int export_pairs = 4;

template<bool Interleaved>
void pack_cube_pairs(const ExportRow* rows, int stripe, int first, int count,
                     uint8_t* codes, uint8_t* factors) {
    for (int c = 0; c < stripe; c += 32) {
        for (int j = 0; j < count; ++j) {
            const int pair = first + j;
            auto* scale = factors + j * stripe;
            for (int col = c; col < c + 32; col += 2) {
                const auto a = rows[col].factors[pair * 8] ^ 0x88;
                const auto b = rows[col + 1].factors[pair * 8] ^ 0x88;
                scale[col / 2] = (a & 15) | (b << 4);
                scale[(stripe + col) / 2] = (a >> 4) | (b & 0xf0);
            }
            for (int half = 0; half < 2; ++half) {
                auto* dst = codes + ((j * 2 + half) * stripe + c) * 16;
                for (int step = 0; step < 4; ++step)
                    pack_cube_step<Interleaved>(rows + c, (pair * 2 + half) * 128 + step * 32,
                                                dst + step * 64);
            }
        }
    }
}
}  // namespace

CubeExport::Projection::Projection(int n, int k, uint8_t* destination)
    : rows(n), depth(k), stripe(packed_columns(k, n)), codes(destination),
      factors(codes + size_t(n) * (k / 2)), units(factors + size_t(n) * (k / 64)),
      source(n / 32) {}

void CubeExport::Projection::put(const Matrix& matrix, int& cursor) {
    for (int r = 0; r < matrix.rows; r += 32) {
        source[cursor++] = {matrix.codes.data() + size_t(r) * (depth / 2),
                            matrix.factors.data() + size_t(r) * (depth / 64),
                            matrix.units.data() + r};
    }
}

CubeExport::CubeExport(int h, int i, uint8_t* destination, bool gate_up_interleaved)
    : projections_{Projection(2 * i, h, destination),
                   Projection(h, i, destination + size_t(i) * h +
                                        size_t(i) * h / 32 + size_t(2 * i) * sizeof(float))},
      gate_cursor_(0), up_cursor_(i / 32), down_cursor_(0),
      gate_up_interleaved_(gate_up_interleaved) {}

void CubeExport::add_shard(const Matrix& gate, const Matrix& up, const Matrix& down) {
    projections_[0].put(gate, gate_cursor_);
    projections_[0].put(up, up_cursor_);
    projections_[1].put(down, down_cursor_);
}

template<bool Interleaved>
void CubeExport::Projection::write(int node, int nodes, int worker, int workers) const {
    alignas(64) uint8_t packed_codes[export_pairs * 256 * 32], packed_factors[export_pairs * 256];
    alignas(64) float packed_units[256];
    ExportRow addresses[256];
    const int pairs = depth / 64, jobs = (rows / stripe) * pairs;
    const int begin = jobs * node / nodes, end = jobs * (node + 1) / nodes;
    int cached_row = -1;
    const int last = begin + (end - begin) * (worker + 1) / workers;
    for (int job = begin + (end - begin) * worker / workers; job < last;) {
        const int row = job / pairs * stripe, pair = job % pairs;
        if (row != cached_row) {
            for (int c = 0; c < stripe; ++c) {
                const int cube = row + c;
                const int natural = Interleaved
                    ? cube / 256 * 256 + cube % 8 * 32 + cube % 256 / 8
                    : cube;
                const auto& src = source[natural / 32];
                const int lane = natural % 32;
                addresses[c] = {src.codes + lane / 8 * (4 * depth) + lane % 8 * 4,
                                src.factors + lane / 8 * (8 * pairs) + lane % 8};
                if (!pair) packed_units[c] = src.units[lane];
            }
            if (!pair)
                std::memcpy(units + size_t(row) * sizeof(float), packed_units, stripe * sizeof(float));
            cached_row = row;
        }
        size_t block = size_t(row) * pairs + size_t(pair) * stripe;
        const int count = std::min({export_pairs, pairs - pair, last - job});
        pack_cube_pairs<Interleaved>(addresses, stripe, pair, count, packed_codes, packed_factors);
        std::memcpy(codes + block * 32, packed_codes, size_t(count) * stripe * 32);
        std::memcpy(factors + block, packed_factors, size_t(count) * stripe);
        job += count;
    }
}

void CubeExport::write(int node, int nodes, int worker, int workers) const {
    if (gate_up_interleaved_)
        projections_[0].write<true>(node, nodes, worker, workers);
    else
        projections_[0].write<false>(node, nodes, worker, workers);
    projections_[1].write<false>(node, nodes, worker, workers);
}
} // namespace quarot_g32
