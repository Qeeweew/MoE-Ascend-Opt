#include "mxfp4_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

// Independent row-major scalar quantizer and FP64 dequantized reference. Do not
// read the packed buffers: packing/order bugs must not be shared by the oracle.
void check(int m, int n, int k, const std::vector<uint8_t>& w,
           const std::vector<uint8_t>& exponents, std::mt19937& rng, bool extreme = false) {
    const int groups = k / 32, lda = k + 5, ldc = n + 7;
    std::vector<float> a(size_t(m) * lda, 999), out(size_t(m) * ldc + 16, 1234567);
    std::vector<int8_t> qa(size_t(m) * k);
    std::vector<double> scales(size_t(m) * groups), ref(size_t(m) * n), magnitude(ref.size());
    for (int r = 0; r < m; ++r)
        for (int g = 0; g < groups; ++g) {
            float maximum = 0;
            for (int j = 0; j < 32; ++j) {
                float value = float(int(rng() % 2001) - 1000) / 997;
                if (g % 11 == 0) value = 0;
                if (extreme) value = std::ldexp(float((j % 9) - 4), -4);
                a[size_t(r) * lda + g * 32 + j] = value;
                maximum = std::max(maximum, std::abs(value));
            }
            float d = maximum / 127.f;
            const float inv = d == 0 ? 0 : 1.f / d;
            scales[size_t(r) * groups + g] = d;
            for (int j = 0; j < 32; ++j)
                qa[size_t(r) * k + g * 32 + j] = int8_t(std::nearbyint(a[size_t(r) * lda + g * 32 + j] * inv));
        }
    for (int r = 0; r < m; ++r)
        for (int col = 0; col < n; ++col)
            for (int g = 0; g < groups; ++g) {
                int dot = 0;
                for (int j = 0; j < 32; ++j) {
                    const int kk = g * 32 + j;
                    const uint8_t packed = w[size_t(col) * (k / 2) + kk / 2];
                    dot += int(qa[size_t(r) * k + kk]) * lut[(packed >> (4 * (kk % 2))) & 15];
                }
                const double term = dot * scales[size_t(r) * groups + g] *
                    std::ldexp(1., int(exponents[size_t(col) * groups + g]) - 128);
                ref[size_t(r) * n + col] += term;
                magnitude[size_t(r) * n + col] += std::abs(term);
            }
    const auto b = mxfp4::pack_weights(n, k, w.data(), exponents.data());
    const auto pa = mxfp4::quantize_activations(m, k, a.data(), lda);
    // Check the quantizer itself, not just an approximately equivalent GEMM.
    for (int r = 0; r < m; ++r) {
        const int tile = r / 4 * 4, rows = std::min(4, m - tile), s = rows == 3 ? 4 : rows;
        for (int g = 0; g < groups; ++g) {
            require(pa.scales[size_t(tile) * groups + g * s + r % 4] == float(scales[size_t(r) * groups + g]), "activation scale mismatch");
            for (int j = 0; j < 32; ++j)
                require(pa.values[size_t(tile) * k + g * s * 32 + j / 4 * s * 4 + r % 4 * 4 + j % 4] == qa[size_t(r) * k + g * 32 + j], "activation INT8 mismatch");
        }
    }
    for (auto kernel : {mxfp4::Kernel::Baseline, mxfp4::Kernel::Optimized}) {
        std::fill(out.begin(), out.end(), 1234567);
        mxfp4::gemm(pa, b, out.data(), ldc, kernel);
        for (int r = 0; r < m; ++r) {
            for (int col = 0; col < n; ++col) {
                const size_t pos = size_t(r) * n + col;
                const double actual = out[size_t(r) * ldc + col];
                // Error bound scales with sum of absolute block terms, including
                // cancellation; tiny E8M0 values get only a subnormal allowance.
                const double tolerance = 2e-6 * magnitude[pos] + 4 * std::numeric_limits<float>::denorm_min();
                if (!(std::isfinite(actual) && std::abs(actual - ref[pos]) <= tolerance)) {
                    std::cerr << "M,N,K=" << m << ',' << n << ',' << k << " row,col=" << r << ',' << col
                              << " actual=" << actual << " reference=" << ref[pos] << " tolerance=" << tolerance << '\n';
                    throw std::runtime_error("MXFP4 GEMM differs from independent FP64 reference");
                }
            }
            for (int col = n; col < ldc; ++col)
                require(out[size_t(r) * ldc + col] == 1234567, "output stride overrun");
        }
        for (size_t i = size_t(m) * ldc; i < out.size(); ++i)
            require(out[i] == 1234567, "output buffer overrun");
    }
}

template<class T> std::vector<T> read(const char* path, size_t size) {
    std::ifstream file(path, std::ios::binary);
    std::vector<T> data(size);
    require(bool(file.read(reinterpret_cast<char*>(data.data()), size * sizeof(T))), "cannot read checkpoint data");
    require(file.peek() == std::char_traits<char>::eof(), "checkpoint data size mismatch");
    return data;
}

template<class F> void invalid(F fn) {
    bool caught = false;
    try { fn(); } catch (const std::invalid_argument&) { caught = true; }
    require(caught, "invalid input was accepted");
}
}  // namespace

int main(int argc, char** argv) try {
    std::mt19937 rng(20261026);
    if (argc == 5) {
        const int n = std::stoi(argv[1]), k = std::stoi(argv[2]);
        const auto w = read<uint8_t>(argv[3], size_t(n) * k / 2);
        const auto s = read<uint8_t>(argv[4], size_t(n) * k / 32);
        for (int m = 1; m <= 17; ++m) check(m, n, k, w, s, rng);
        std::cout << "PASS real checkpoint weights N=" << n << " K=" << k << " M=1..17\n";
        return 0;
    }
    require(argc == 1, "usage: test_mxfp4_gemm [N K weights.bin e8m0.bin]");
    int cases = 0;
    for (int k : {32, 64, 96, 2304, 5120})
        for (int n : {0, 1, 7, 8, 9, 16, 23, 64}) {
            std::vector<uint8_t> w(size_t(n) * k / 2), s(size_t(n) * k / 32);
            for (auto& x : w) x = uint8_t(rng());
            for (auto& x : s) x = uint8_t(113 + rng() % 20);
            for (int m : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 65}) {
                check(m, n, k, w, s, rng);
                ++cases;
            }
        }
    // Every E2M1 code and finite E8M0 exponent, including exact FP32
    // subnormals, both signs of zero and the biased-kernel dispatch boundary.
    for (int e = 0; e < 255; ++e) {
        std::vector<uint8_t> w(16 * 32 / 2), s(16, e);
        for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t((i % 16) * 17);
        for (int m = 1; m <= 16; ++m) {
            check(m, 16, 32, w, s, rng, true);
            ++cases;
        }
    }
    // Normal and subnormal scales in the same vector must select independently.
    {
        std::vector<uint8_t> w(32 * 32 / 2), s(32);
        constexpr uint8_t exponents[] = {0, 1, 2, 111, 127, 232, 233, 254};
        for (size_t j = 0; j < s.size(); ++j) s[j] = exponents[j % 8];
        for (size_t j = 0; j < w.size(); ++j) w[j] = uint8_t((j % 16) * 17);
        for (int m = 1; m <= 16; ++m) {
            check(m, 32, 32, w, s, rng, true);
            ++cases;
        }
    }
    uint8_t w[16]{}, s[1]{255};
    invalid([&] { mxfp4::pack_weights(1, 32, w, s); });
    invalid([&] { mxfp4::pack_weights(1, 33, w, s); });
    invalid([&] { mxfp4::quantize_activations(-1, 32, nullptr, 32); });
    invalid([&] { mxfp4::quantize_activations(1, 32, nullptr, 32); });
    auto a = mxfp4::quantize_activations(0, 32, nullptr, 32);
    auto b = mxfp4::pack_weights(0, 32, nullptr, nullptr);
    invalid([&] { a.m = 1; mxfp4::gemm(a, b, nullptr, 0); });
    std::cout << "PASS " << cases << " MXFP4 GEMM cases, both kernels, independent quantized FP64 oracle\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
