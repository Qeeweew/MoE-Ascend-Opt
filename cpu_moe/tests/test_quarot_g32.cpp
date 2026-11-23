// Independent checkpoint-order dot and Sylvester matrix oracles.
#include "quarot_g32.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

int main() {
    constexpr int n = 24, k = 5120, stride = 19;
    constexpr int meta_cols = k / 64 + 4;
    std::vector<uint8_t> w(n * k / 2), s(n * meta_cols);
    std::array<float, n> units;
    auto weight = [](int c, int j) { return c == 8 ? -8 : (j * 7 + c * 5) % 16 - 8; };
    auto factor = [](int c, int g) { return c == 8 ? 16 : (c * 5 + g * 3) % 16 + 1; };
    for (int col = 0; col < n; ++col) {
        for (int j = 0; j < k; j += 2)
            w[(col * k + j) / 2] = (weight(col, j) & 15) | ((weight(col, j + 1) & 15) << 4);
        auto* meta = s.data() + col * meta_cols;
        for (int g = 0; g < k / 32; g += 2)
            meta[g / 2] = ((factor(col, g) - 9) & 15) | (((factor(col, g + 1) - 9) & 15) << 4);
        units[col] = .00123f * (col + 1);
        std::memcpy(meta + k / 64, &units[col], 4);
    }

    quarot_g32::Matrix matrix(n, k);
    for (int p = 0; p < n / 8; ++p)
        quarot_g32::pack_panel(matrix, p, p * 8, false, w.data(), s.data());
    assert(matrix.bytes() == w.size() + s.size());

    int8_t rows[16][k];
    const int8_t* input[16];
    float scales[16];
    for (int r = 0; r < 16; ++r) {
        scales[r] = .031f * (r + 1);
        input[r] = rows[r];
        for (int j = 0; j < k; ++j)
            rows[r][j] = r == 0 ? -127 : r == 1 ? 127 : (j * 13 + r * 7) % 255 - 127;
    }
    alignas(64) int8_t packed[16 * k];
    for (const int m : {1, 2, 3, 4, 8, 16}) {
        float output[16 * stride];
        std::fill_n(output, 16 * stride, -1.f);
        if (m >= 8) {
            quarot_g32::pack_rows(k, m, input, packed);
            quarot_g32::project_packed(matrix, 8, 16, m, packed, scales, output, stride);
        } else {
            quarot_g32::project(matrix, 8, 16, m, input, scales, output, stride);
        }
        for (int r = 0; r < m; ++r) {
            for (int c = 8; c < 24; ++c) {
                int64_t dot = 0;
                for (int j = 0; j < k; ++j)
                    dot += rows[r][j] * weight(c, j) * factor(c, j / 32);
                // Keep the two reference roundings explicit also in fast-math builds.
                volatile float channel = float(dot) * units[c];
                float expected = channel * scales[r];
                assert(output[r * stride + c - 8] == expected);
            }
            assert(output[r * stride + 16] == -1.f);
        }
    }

    std::array<float, 64> x{}, rotated{};
    std::array<int8_t, 64> codes;
    assert(quarot_g32::quantize_row(x.data(), 64, codes.data()) == 1.f);
    assert(std::all_of(codes.begin(), codes.end(), [](int8_t q) { return q == 0; }));
    for (int j = 0; j < 64; ++j) x[j] = (j - 30) * .5f;
    x[63] = 127.f;
    assert(quarot_g32::quantize_row(x.data(), 64, codes.data()) == 1.f);
    for (int j = 0; j < 64; ++j) assert(codes[j] == std::nearbyint(x[j]));
    for (int base : {0, 32}) {
        quarot_g32::hadamard32(x.data() + base, rotated.data() + base);
        for (int j = 0; j < 32; ++j) {
            float sum = 0;
            for (int a = 0; a < 32; ++a)
                sum += __builtin_parity(a & j) ? -x[base + a] : x[base + a];
            assert(rotated[base + j] == sum);
        }
    }
    std::puts("PASS H32, nearest-even A8 and exact signed G32 GEMM including extrema");
}
