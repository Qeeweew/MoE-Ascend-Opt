#include "mxfp4_gemm.h"

#include <sched.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
volatile double sink = 0;
template<class F> double timed(F fn, int repeats) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) { fn(i); asm volatile("" ::: "memory"); }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / repeats;
}

template<class F> double median(F fn) {
    const double pilot = timed(fn, 3);
    const int repeats = std::clamp(int(.025 / std::max(pilot, 1e-9)), 3, 100000);
    std::array<double, 5> samples;
    for (auto& t : samples) t = timed(fn, repeats);
    std::sort(samples.begin(), samples.end());
    return samples[2];
}

struct Samples {
    double median, minimum, maximum;
    int repeats;
};

template<class F> std::array<Samples, 2> paired(F fn) {
    std::array<std::array<double, 5>, 2> samples;
    std::array<int, 2> repeats;
    for (int kernel = 0; kernel < 2; ++kernel) {
        const double pilot = timed([&](int i) { fn(kernel, i); }, 3);
        repeats[kernel] = std::clamp(int(.025 / std::max(pilot, 1e-9)), 3, 100000);
    }
    // Alternate A/B order across rounds to reduce cache/thermal/order bias.
    for (int round = 0; round < 5; ++round)
        for (int position = 0; position < 2; ++position) {
            const int kernel = (position + round) % 2;
            samples[kernel][round] = timed([&](int i) { fn(kernel, i); }, repeats[kernel]);
        }
    std::array<Samples, 2> result;
    for (int kernel = 0; kernel < 2; ++kernel) {
        std::sort(samples[kernel].begin(), samples[kernel].end());
        result[kernel] = {samples[kernel][2], samples[kernel][0], samples[kernel][4], repeats[kernel]};
    }
    return result;
}

// 16 independent SDOT chains, 16 MAC/instruction. No load, LUT, conversion,
// scaling, output or quantization in the measured loop. Assembly prevents the
// compiler from deleting/reassociating the arithmetic (INT32 wraps harmlessly).
__attribute__((noinline)) void raw_sdot(int iterations) {
    asm volatile(
        "movi v16.16b, #1\n"
        "movi v17.16b, #1\n"
        "movi v0.4s, #0\n" "movi v1.4s, #0\n" "movi v2.4s, #0\n" "movi v3.4s, #0\n"
        "movi v4.4s, #0\n" "movi v5.4s, #0\n" "movi v6.4s, #0\n" "movi v7.4s, #0\n"
        "movi v8.4s, #0\n" "movi v9.4s, #0\n" "movi v10.4s, #0\n" "movi v11.4s, #0\n"
        "movi v12.4s, #0\n" "movi v13.4s, #0\n" "movi v14.4s, #0\n" "movi v15.4s, #0\n"
        "1:\n"
        "sdot v0.4s, v16.16b, v17.16b\n" "sdot v1.4s, v16.16b, v17.16b\n"
        "sdot v2.4s, v16.16b, v17.16b\n" "sdot v3.4s, v16.16b, v17.16b\n"
        "sdot v4.4s, v16.16b, v17.16b\n" "sdot v5.4s, v16.16b, v17.16b\n"
        "sdot v6.4s, v16.16b, v17.16b\n" "sdot v7.4s, v16.16b, v17.16b\n"
        "sdot v8.4s, v16.16b, v17.16b\n" "sdot v9.4s, v16.16b, v17.16b\n"
        "sdot v10.4s, v16.16b, v17.16b\n" "sdot v11.4s, v16.16b, v17.16b\n"
        "sdot v12.4s, v16.16b, v17.16b\n" "sdot v13.4s, v16.16b, v17.16b\n"
        "sdot v14.4s, v16.16b, v17.16b\n" "sdot v15.4s, v16.16b, v17.16b\n"
        "subs %w[count], %w[count], #1\n" "b.ne 1b\n"
        : [count] "+r"(iterations) : : "cc", "v0", "v1", "v2", "v3", "v4", "v5",
        "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17");
}

void bench(int n, int k, int sets, std::mt19937& rng) {
    std::vector<uint8_t> w(size_t(n) * k / 2), s(size_t(n) * k / 32);
    std::vector<mxfp4::PackedWeights> weights;
    double pack_seconds = 0;
    for (int i = 0; i < sets; ++i) {
        for (auto& v : w) v = uint8_t(rng());
        for (auto& v : s) v = uint8_t(116 + rng() % 8);
        const auto begin = std::chrono::steady_clock::now();
        weights.push_back(mxfp4::pack_weights(n, k, w.data(), s.data()));
        pack_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }
    std::cout << "{\"kind\":\"weight_pack\",\"N\":" << n << ",\"K\":" << k
              << ",\"mean_ms\":" << pack_seconds / sets * 1e3
              << ",\"packed_bytes\":" << weights[0].values.size() + weights[0].scales.size() * 2 << "}\n";
    for (int m : {1, 2, 4, 8, 16, 32}) {
        std::vector<float> input(size_t(m) * k), output(size_t(m) * n);
        for (auto& v : input) v = float(int(rng() % 2001) - 1000) / 997;
        auto a = mxfp4::quantize_activations(m, k, input.data(), k);
        const double quant = median([&](int) {
            auto qa = mxfp4::quantize_activations(m, k, input.data(), k);
            sink += qa.scales[0];
        });
        for (int i = 0; i < sets; ++i) mxfp4::gemm(a, weights[i], output.data(), n);
        const auto times = paired([&](int kernel, int i) {
            mxfp4::gemm(a, weights[i % sets], output.data(), n,
                        kernel == 0 ? mxfp4::Kernel::Baseline : mxfp4::Kernel::Optimized);
        });
        for (int kernel = 0; kernel < 2; ++kernel) {
            const double seconds = times[kernel].median;
            sink += output[0];
            const double macs = double(m) * n * k;
            std::cout << "{\"kind\":\"gemm\",\"kernel\":\""
                      << (kernel == 0 ? "baseline" : "optimized")
                      << "\",\"M\":" << m << ",\"N\":" << n << ",\"K\":" << k << ",\"weight_sets\":" << sets
                      << ",\"repeats\":" << times[kernel].repeats << ",\"median_us\":" << seconds * 1e6
                      << ",\"min_us\":" << times[kernel].minimum * 1e6 << ",\"max_us\":" << times[kernel].maximum * 1e6
                      << ",\"GMACps\":" << macs / seconds / 1e9
                      << ",\"GOPS\":" << 2 * macs / seconds / 1e9 << ",\"quant_pack_us\":" << quant * 1e6 << "}" << std::endl;
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    const int cpu = argc > 1 ? std::stoi(argv[1]) : 0;
    if (cpu < 0 || cpu >= CPU_SETSIZE) throw std::invalid_argument("invalid CPU id");
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(cpu, &affinity);
    if (sched_setaffinity(0, sizeof(affinity), &affinity)) throw std::runtime_error("cannot pin CPU");
    const double peak = median([](int) { raw_sdot(1000000); });
    std::cout << "{\"kind\":\"raw_sdot\",\"cpu\":" << cpu
              << ",\"GMACps\":" << 16. * 16 * 1000000 / peak / 1e9
              << ",\"GOPS\":" << 2 * 16. * 16 * 1000000 / peak / 1e9 << "}" << std::endl;
    std::mt19937 rng(20261026);
    bench(8, 5120, 1, rng);
    bench(4608, 5120, 8, rng);
    bench(5120, 2304, 8, rng);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
