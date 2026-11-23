#pragma once

#include "quarot_g32.h"
#include <array>

namespace quarot_g32 {
// A transient view of one CPU expert and its caller-owned compressed DMA slot.
class CubeExport {
public:
    CubeExport(int hidden, int intermediate, uint8_t* destination);
    void add_shard(const Matrix& gate, const Matrix& up, const Matrix& down);
    void write(int node, int nodes, int worker, int workers) const;

private:
    struct SourceTile {
        const uint8_t* codes;
        const uint8_t* factors;
        const float* units;
    };
    struct Projection {
        int rows, depth, stripe, first;
        uint8_t* codes;
        uint8_t* factors;
        uint8_t* units;
        std::vector<SourceTile> source;

        Projection(int rows, int depth, int width, int first, uint8_t* destination);
        void add(const Matrix& matrix);
        template<bool Down>
        void write(int node, int nodes, int worker, int workers) const;
    };
    std::array<Projection, 3> projections_;
};
} // namespace quarot_g32
