#include "mxfp4_gemm.h"
#include "mxfp4_moe.h"
#include "numa_threadpool.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

// Independent checkpoint nibble/scale reference, including padding rows.
static mxfp4::PackedWeights reference(int n, int k, const uint8_t* w,
                                     const uint8_t* s, int ws, int ss) {
    auto out = mxfp4::allocate_packed_weights(n, k);
    std::fill(out.values.begin(), out.values.end(), 0);
    std::fill(out.scales.begin(), out.scales.end(), 202);  // ROR8(127+22, 1).
    for (int row = 0; row < n; ++row)
        for (int g = 0; g < k / 32; ++g) {
            const uint8_t e = s[size_t(row) * ss + g];
            out.biased_dot_safe &= e >= 2 && e <= 232;
            const size_t group = size_t(row / 8) * (k / 32) + g;
            const uint8_t exponent = uint8_t(e + 22);
            out.scales[group * 8 + row % 8] = uint8_t((exponent >> 1) | (exponent << 7));
            for (int kk = 0; kk < 32; ++kk) {
                const uint8_t code = (w[size_t(row) * ws + g * 16 + kk / 2] >> (kk % 2 * 4)) & 15;
                const size_t offset = group * 128 + (kk / 8) * 32 + (row % 8) * 4 + kk % 4;
                out.values[offset] |= uint8_t(code << ((kk % 8) / 4 * 4));
            }
        }
    return out;
}

static void byte_tests() {
    // Allocation may reuse dirty input storage, but its page-exclusive payload
    // must be nonresident until the repack workers actually write it.
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    for (int attempt = 0; attempt < 8; ++attempt) {
        mxfp4::detail::PackedWeightVector<uint8_t> recycled(3 * 1024 * 1024);
        assert(uintptr_t(recycled.data()) % page == 0);
        std::vector<unsigned char> resident((recycled.size() + page - 1) / page);
        assert(mincore(recycled.data(), recycled.size(), resident.data()) == 0);
        for (auto state : resident) assert((state & 1) == 0);
        std::fill(recycled.begin(), recycled.end(), 0xa5);
    }
    std::cout << "PASS recycled packed allocations discard residency before worker first-touch\n";
    for (int node = 0; node < std::min(4, numa_max_node() + 1); ++node) {
        mxfp4::detail::PackedWeightVector<uint8_t> output(3 * 1024 * 1024);
        const size_t pages = (output.size() + page - 1) / page;
        nanovllm::NumaThreadPool writers(node, 4);
        writers.execute_per_thread(4, [&](int tid) {
            for (size_t p = tid; p < pages; p += 4) output[p * page] = 1;
        });
        std::vector<void*> addresses(pages);
        std::vector<int> placement(pages);
        for (size_t p = 0; p < pages; ++p) addresses[p] = output.data() + p * page;
        if (numa_move_pages(0, pages, addresses.data(), nullptr, placement.data(), 0) != 0)
            throw std::runtime_error("cannot query first-touch page placement");
        for (int actual : placement) assert(actual == node);
        std::cout << "PASS packed first-touch: NUMA " << node << ", " << pages << " pages local\n";
    }
    nanovllm::NumaThreadPool pool(0, 4);
    std::mt19937 rng(20261026);
    int cases = 0;
    for (int n : {0, 1, 7, 8, 9, 17, 63, 576})
        for (int k : {32, 64, 576, 5120})
            for (int extra : {0, 32}) {
                const int ws = k / 2 + extra, ss = k / 32 + extra;
                std::vector<uint8_t> w(size_t(n) * ws), s(size_t(n) * ss);
                for (auto& value : w) value = uint8_t(rng());
                constexpr uint8_t scales[] = {0, 1, 2, 118, 127, 232, 233, 254};
                for (size_t j = 0; j < s.size(); ++j) s[j] = scales[j % 8];
                const auto expected = reference(n, k, w.data(), s.data(), ws, ss);
                const auto serial = mxfp4::pack_weights_strided(n, k, w.data(), s.data(), ws, ss);
                auto parallel = mxfp4::allocate_packed_weights(n, k);
                // The production allocator leaves buffers uninitialized. Poison
                // explicitly so missing stores (especially tails) are visible.
                std::fill(parallel.values.begin(), parallel.values.end(), 0xa5);
                std::fill(parallel.scales.begin(), parallel.scales.end(), 0x5a);
                uint8_t safe[4] = {};
                pool.execute_per_thread(4, [&](int tid) {
                    const size_t panels = (size_t(n) + 7) / 8;
                    safe[tid] = mxfp4::pack_weight_panels(parallel, w.data(), s.data(), ws, ss,
                                                        panels * tid / 4, panels * (tid + 1) / 4);
                });
                parallel.biased_dot_safe = std::all_of(safe, safe + 4, [](uint8_t x) { return x; });
                const mxfp4::PackedWeights* outputs[] = {&serial, &parallel};
                for (const auto* actual : outputs) {
                    assert(actual->values == expected.values);
                    assert(actual->scales == expected.scales);
                    assert(actual->biased_dot_safe == expected.biased_dot_safe);
                }
                std::vector<uint8_t> nv(serial.values.size(), 0xa5), ns(serial.scales.size(), 0xa5);
                pool.execute_per_thread(4, [&](int tid) {
                    const size_t panels = (size_t(n) + 7) / 8;
                    mxfp4::repack_npu_panels(serial, nv.data(), ns.data(), panels*tid/4, panels*(tid+1)/4);
                });
                for (size_t row = 0; row < (size_t(n)+7)/8*8; ++row) {
                    for (int j = 0; j < k/2; ++j) {
                        const int g=j/16, first=g/32*32, width=std::min(32,k/32-first);
                        const size_t at=(row/8*(k/32)+first)*128+(row%8*width+g-first)*16+j%16;
                        const auto rank = [](uint8_t code) {
                            const int magnitude = code & 7;
                            return code == 8 ? 8 : code < 8 ? magnitude : (-magnitude) & 15;
                        };
                        const uint8_t raw = row < size_t(n) ? w[row*ws+j] : 0;
                        assert(nv[at] == uint8_t(rank(raw & 15) | (rank(raw >> 4) << 4)));
                    }
                    for (int j = 0; j < k/32; ++j) {
                        const int first=j/32*32, width=std::min(32,k/32-first);
                        const size_t at=(row/8*(k/32)+first)*8+row%8*width+j-first;
                        assert(ns[at] == (row < size_t(n) ? uint8_t(s[row*ss+j]-1) : 126));
                    }
                }
                ++cases;
            }
    std::cout << "PASS " << cases << " CPU/NPU byte-exact parallel repack cases (tails, strides, extreme scales)\n";
}

static void checkpoint_tests(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    uint32_t h, inter;
    stream.read(reinterpret_cast<char*>(&h), 4);
    stream.read(reinterpret_cast<char*>(&inter), 4);
    if (!stream || !h || !inter || h % 32 || inter % 128) throw std::invalid_argument("invalid input dimensions");
    const size_t count = size_t(h) * inter;
    std::vector<uint8_t> w1(count / 2), s1(count / 32), w3(count / 2), s3(count / 32), w2(count / 2), s2(count / 32);
    for (auto* buffer : {&w1, &s1, &w3, &s3, &w2, &s2})
        stream.read(reinterpret_cast<char*>(buffer->data()), buffer->size());
    if (!stream) throw std::invalid_argument("truncated checkpoint input");
    nanovllm::NumaThreadPool pool(0, 4);
    auto verify = [&](int n, int k, const uint8_t* w, const uint8_t* s, int ws, int ss) {
        const auto expected = reference(n, k, w, s, ws, ss);
        auto actual = mxfp4::allocate_packed_weights(n, k);
        std::fill(actual.values.begin(), actual.values.end(), 0xa5);
        std::fill(actual.scales.begin(), actual.scales.end(), 0x5a);
        uint8_t safe[4];
        pool.execute_per_thread(4, [&](int tid) {
            const size_t panels = (size_t(n) + 7) / 8;
            safe[tid] = mxfp4::pack_weight_panels(actual, w, s, ws, ss, panels * tid / 4, panels * (tid + 1) / 4);
        });
        actual.biased_dot_safe = std::all_of(safe, safe + 4, [](uint8_t x) { return x; });
        assert(actual.values == expected.values && actual.scales == expected.scales);
        assert(actual.biased_dot_safe == expected.biased_dot_safe);
    };
    for (int node = 0; node < 4; ++node) {
        const int offset = node * (inter / 4);
        verify(inter / 4, h, w1.data() + size_t(offset) * h / 2, s1.data() + size_t(offset) * h / 32, h / 2, h / 32);
        verify(inter / 4, h, w3.data() + size_t(offset) * h / 2, s3.data() + size_t(offset) * h / 32, h / 2, h / 32);
        verify(h, inter / 4, w2.data() + offset / 2, s2.data() + offset / 32, inter / 2, inter / 32);
    }
    std::cout << "PASS real checkpoint expert, all 12 NUMA projection shards byte-identical to independent scalar reference\n";
}

static void exception_tests() {
    constexpr int h = 64, inter = 256;
    mxfp4::MoeConfig config{1, h, inter, 4, {}, 2};
    config.threads_per_node = 2;
    mxfp4::MoE op(config);
    std::vector<uint8_t> w(size_t(h) * inter / 2, 0x21), s(size_t(h) * inter / 32, 120);
    op.load_expert(0, w.data(), s.data(), w.data(), s.data(), w.data(), s.data());
    std::vector<float> x(h, 0.125f), before(h), after(h);
    int32_t id = 0;
    float route = 1;
    op.forward(1, 1, x.data(), &id, &route, before.data());
    auto changed = w;
    std::fill(changed.begin(), changed.end(), 0x77);
    auto invalid = s;
    // Only the final NUMA gate shard rejects the replacement. Earlier shards
    // must not be published, and no exception may terminate a pool worker.
    invalid.back() = 255;
    bool threw = false;
    try { op.load_expert(0, changed.data(), invalid.data(), w.data(), s.data(), w.data(), s.data()); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    op.forward(1, 1, x.data(), &id, &route, after.data());
    assert(before == after);
    // The same persistent pool remains usable after a failed parallel load.
    op.load_expert(0, changed.data(), s.data(), w.data(), s.data(), w.data(), s.data());
    op.forward(1, 1, x.data(), &id, &route, after.data());
    assert(before != after);
    std::cout << "PASS parallel NaN exception propagation, transactional NUMA publication and pool recovery\n";
}

int main(int argc, char** argv) {
    byte_tests();
    exception_tests();
    if (argc > 1) checkpoint_tests(argv[1]);
}
