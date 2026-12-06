#pragma once

#include "quarot_g32.h"
#include <array>

namespace quarot_g32 {
// Matches SGLang quant_gemm/int4_g32_grouped/plan.h packed_columns(depth, width).
constexpr int packed_columns(int depth, int width) {
    for (int size = depth < width ? 128 : 256; size > 64; size -= 64)
        if (width % size == 0)
            return size;
    return 64;
}

// A transient view of one CPU expert and its caller-owned compressed DMA slot.
class CubeExport {
public:
    CubeExport(int hidden, int intermediate, uint8_t* destination,
               bool gate_up_interleaved = true);
    void add_shard(const Matrix& gate, const Matrix& up, const Matrix& down);
    void write(int node, int nodes, int worker, int workers) const;

private:
    struct SourceTile {
        const uint8_t* codes;
        const uint8_t* factors;
        const float* units;
    };
    struct Projection {
        int rows, depth, stripe;
        uint8_t* codes;
        uint8_t* factors;
        uint8_t* units;
        std::vector<SourceTile> source;

        Projection(int rows, int depth, uint8_t* destination);
        void put(const Matrix& matrix, int& cursor);
        template<bool Interleaved>
        void write(int node, int nodes, int worker, int workers) const;
    };
    std::array<Projection, 2> projections_;
    int gate_cursor_, up_cursor_, down_cursor_;
    bool gate_up_interleaved_;
};
} // namespace quarot_g32
