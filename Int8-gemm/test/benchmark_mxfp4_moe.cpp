#include "mxfp4_moe.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

std::vector<int> list(const std::string& text) {
    std::vector<int> out;
    std::stringstream input(text);
    for (std::string item; std::getline(input, item, ',');) out.push_back(std::stoi(item));
    return out;
}

int main(int argc, char** argv) try {
    int experts = 24, h = 5120, inter = 2304, threads = 0, tp = 1, rank = 0;
    std::vector<int> nodes, batches{1, 4, 32, 128, 512};
    for (int j = 1; j + 1 < argc; j += 2) {
        const std::string arg = argv[j];
        if (arg == "--experts") experts = std::stoi(argv[j + 1]);
        else if (arg == "--hidden") h = std::stoi(argv[j + 1]);
        else if (arg == "--intermediate") inter = std::stoi(argv[j + 1]);
        else if (arg == "--threads") threads = std::stoi(argv[j + 1]);
        else if (arg == "--tp") tp = std::stoi(argv[j + 1]);
        else if (arg == "--rank") rank = std::stoi(argv[j + 1]);
        else if (arg == "--nodes") nodes = list(argv[j + 1]);
        else if (arg == "--batches") batches = list(argv[j + 1]);
        else throw std::invalid_argument("unknown benchmark argument");
    }
    mxfp4::MoeConfig config{experts, h, inter};
    config.nodes = nodes; config.threads_per_node = threads; config.tp_size = tp; config.tp_rank = rank;
    mxfp4::MoE moe(config);
    const int local = inter / tp, topk = std::min(6, experts);
    std::vector<uint8_t> w1(size_t(local) * h / 2), w3(w1.size()), w2(size_t(h) * local / 2);
    std::vector<uint8_t> s1(size_t(local) * h / 32, 120), s3(s1.size(), 121), s2(size_t(h) * local / 32, 119);
    uint64_t state = 12345;
    auto fill = [&](std::vector<uint8_t>& data) {
        for (size_t j = 0; j < data.size(); j += 8) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            std::memcpy(data.data() + j, &state, std::min<size_t>(8, data.size() - j));
        }
    };
    for (int e = 0; e < experts; ++e) { fill(w1); fill(w3); fill(w2); moe.load_expert(e, w1.data(), s1.data(), w3.data(), s3.data(), w2.data(), s2.data()); }
    std::cout << "{\"kind\":\"setup\",\"experts\":" << experts << ",\"H\":" << h << ",\"I\":" << inter
              << ",\"TP\":" << tp << ",\"rank\":" << rank << ",\"threads_per_node\":" << threads
              << ",\"packed_bytes\":" << moe.packed_bytes() << "}" << std::endl;
    for (int m : batches) {
        if (m <= 0) throw std::invalid_argument("benchmark batches must be positive");
        std::vector<float> x(size_t(m) * h), out(x.size()), weights(size_t(m) * topk, 1.f / topk);
        std::vector<int32_t> ids(size_t(m) * topk);
        for (size_t j = 0; j < x.size(); ++j) x[j] = float(int(j % 127) - 63) / 64;
        auto run = [&](int iteration) {
            for (int r = 0; r < m; ++r) for (int k = 0; k < topk; ++k)
                ids[size_t(r) * topk + k] = (r * topk + k + iteration * topk) % experts;
            return moe.forward(m, topk, x.data(), ids.data(), weights.data(), out.data());
        };
        for (int j = 0; j < 4; ++j) run(j);
        auto pilot = run(0);
        const int repeats = std::clamp(int(80 / std::max(.001, pilot.elapsed_ms)), 3, 100);
        std::array<double, 7> times;
        for (int j = 0; j < 7; ++j) {
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < repeats; ++r) run(j * repeats + r);
            times[j] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / repeats;
        }
        std::sort(times.begin(), times.end());
        const double ops = 6. * m * topk * h * local;
        std::cout << "{\"kind\":\"moe\",\"M\":" << m << ",\"topk\":" << topk
                  << ",\"active_experts\":" << pilot.active_experts << ",\"nodes\":" << pilot.nodes
                  << ",\"active_threads\":" << pilot.active_threads
                  << ",\"median_ms\":" << times[3] << ",\"min_ms\":" << times[0] << ",\"max_ms\":" << times[6]
                  << ",\"GOPS\":" << ops / times[3] / 1e6
                  << ",\"unique_active_weight_GBps\":" << pilot.streamed_weight_bytes / times[3] / 1e6 << "}" << std::endl;
    }
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
