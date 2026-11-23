#pragma once

#include "packed_storage.h"

namespace quarot_g32 {

// Eight output channels per panel. Each K32 stores four K4 steps, each
// containing eight rows of four bytes. Nibbles pair inputs k and k+16.
// Eight bytes per pair of groups hold the two t-1 nibbles for each row.
struct Matrix {
    int rows, depth;
    cpu_moe::PackedWeightVector<uint8_t> codes, factors;
    cpu_moe::PackedWeightVector<float> units;
    Matrix(int rows, int depth);
    size_t bytes() const { return codes.size() + factors.size() + units.size() * sizeof(float); }
};

// Source is one complete checkpoint projection. For gate/up, source_row
// refers to the natural intermediate channel before the exporter's permutation.
void pack_panel(Matrix& dest, int panel, int source_row, bool interleaved,
                const uint8_t* weights, const uint8_t* metadata);

// Row-major contiguous INT8 rows, or gathered row pointers, codes in [-127,127]. Writes eight
// outputs per panel for each actual row in [1,4].
void project(const Matrix& weights, int column, int columns, int rows,
             const int8_t* const* codes, const float* scales, float* out, int stride);

// Dense expert batches pack eight or sixteen activation rows in K4 words. The same
// packed inputs feed both gate and up, with weights expanded only in registers.
void pack_rows(int depth, int count, const int8_t* const* rows, int8_t* packed);
void project_packed(const Matrix& weights, int column, int columns, int rows, const int8_t* packed,
                   const float* scales, float* out, int stride);

// Unnormalized H32 in natural K order, input and output may alias.
void hadamard32(const float* input, float* output);
float quantize_row(const float* rotated, int width, int8_t* codes);

}  // namespace quarot_g32
