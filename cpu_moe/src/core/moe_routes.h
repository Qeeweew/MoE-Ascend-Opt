#pragma once
#include "moe_types.h"
#include <sstream>
#include <stdexcept>

namespace cpu_moe {
// Stable expert-major grouping shared by both kernels. Duplicate slots remain
// distinct. tokens is also the gather index for MXFP4 activation packing.
struct ExpertRoutes {
    int expert;
    size_t first, count;
};
struct RoutePlan {
    std::vector<int> tokens, slots;
    std::vector<ExpertRoutes> active;
    std::vector<size_t> cursor;

    template<class Loaded>
    void build(int m, int topk, int experts, const int32_t* ids, const float* weights, Loaded loaded) {
        cursor.assign(experts, 0);
        for (size_t j = 0; j < size_t(m) * topk; ++j) {
            const int e = ids[j];
            if (e == -1) continue;
            if (e < 0 || e >= experts || !finite_float(weights[j])) {
                std::ostringstream error;
                error << "invalid route/weight coefficient: row=" << j / topk << " slot=" << j % topk
                      << " expert=" << e << " weight=" << weights[j];
                throw std::invalid_argument(error.str());
            }
            ++cursor[e];
        }
        active.clear();
        size_t total = 0;
        for (int e = 0; e < experts; ++e) {
            size_t count = cursor[e];
            if (!count) continue;
            if (!loaded(e)) throw std::invalid_argument("routed expert is not loaded");
            active.push_back({e, total, count});
            cursor[e] = total;
            total += count;
        }
        tokens.resize(total);
        slots.resize(total);
        for (int r = 0; r < m; ++r)
            for (int s = 0; s < topk; ++s) {
                const int e = ids[size_t(r) * topk + s];
                if (e != -1) {
                    size_t pos = cursor[e]++;
                    tokens[pos] = r;
                    slots[pos] = s;
                }
            }
    }
};
}  // namespace cpu_moe
