// Independent checkpoint-order dot and Sylvester matrix oracles (Option A + H128).
#include "quarot_g32.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

int main() {
    constexpr int n = 24, k = 5120, stride = 19;
    constexpr int groups = k / 32;
    constexpr int meta_cols = groups + 4;
    std::vector<uint8_t> w(n * k / 2), s(n * meta_cols);
    std::array<float, n> units;
    auto weight = [](int c, int j) {
        if (c == 8 || c == 9) return -8;
        if (c == 10 || c == 11) return 7;
        return (j * 7 + c * 5) % 16 - 8;
    };
    auto factor = [](int c, int g) {
        if (c == 8) return 16;          // corner: q=-8, t=+16 -> -128
        if (c == 9) return -15;         // corner: q=-8, t=-15 -> +120
        if (c == 10) return -15;        // corner: q=+7, t=-15 -> -105
        if (c == 11) return 16;         // corner: q=+7, t=+16 -> +112
        const int idx = (c * 5 + g * 3) % 31;
        return idx < 15 ? idx - 15 : idx - 14; // covers all [-15..-1, +1..+16]
    };
    for (int col = 0; col < n; ++col) {
        for (int j = 0; j < k; j += 2)
            w[(col * k + j) / 2] = (weight(col, j) & 15) | ((weight(col, j + 1) & 15) << 4);
        auto* meta = s.data() + col * meta_cols;
        for (int g = 0; g < groups; ++g)
            meta[g] = static_cast<uint8_t>(static_cast<int8_t>(factor(col, g)));
        // Mix positive and negative signed row units (including corner cols 9..11).
        const float sign = (col == 9 || col == 10 || col == 11 || (col % 3 == 1)) ? -1.f : 1.f;
        units[col] = sign * .00123f * (col + 1);
        std::memcpy(meta + groups, &units[col], 4);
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

    // Validation checks: reject +/-0, +/-inf, NaN row units and out-of-range factors (-16, +17).
    auto expect_throw = [&](const std::vector<uint8_t>& bad_s) {
        quarot_g32::Matrix tmp(8, k);
        bool threw = false;
        try {
            quarot_g32::pack_panel(tmp, 0, 0, false, w.data(), bad_s.data());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    };
    for (uint32_t bad_unit : {0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u}) {
        auto bad_s = s;
        std::memcpy(bad_s.data() + groups, &bad_unit, 4);
        expect_throw(bad_s);
    }
    for (int8_t bad_factor : {int8_t(-16), int8_t(17), int8_t(-128), int8_t(127)}) {
        auto bad_s = s;
        bad_s[0] = static_cast<uint8_t>(bad_factor);
        expect_throw(bad_s);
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

    // Exact H128 = H4 (x) H32 verification on 256 elements (2 independent chunks of 128).
    std::array<float, 256> x128{}, rot128{};
    for (int j = 0; j < 256; ++j) x128[j] = ((j * 7) % 19 - 9) * .25f;
    for (int base = 0; base < 256; base += 32)
        quarot_g32::hadamard32(x128.data() + base, rot128.data() + base);
    quarot_g32::hadamard128_outer(rot128.data(), 256);
    for (int base : {0, 128}) {
        for (int j = 0; j < 128; ++j) {
            float sum = 0;
            for (int a = 0; a < 128; ++a)
                sum += __builtin_parity(a & j) ? -x128[base + a] : x128[base + a];
            assert(rot128[base + j] == sum);
        }
    }
    std::puts("PASS H32, H128, nearest-even A8 and exact Option A signed G32 GEMM including extrema");
}
