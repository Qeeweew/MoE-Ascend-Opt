// Baseline CPU gather + software E4M3FN/E8M0 decode. Not a full-table expansion.
#include <cstdint>
#include <cstring>
#include <cmath>

extern "C" void dsv41_engram_cpu(const uint8_t* codes, const uint8_t* scales,
    const int64_t* ids, uint16_t* out, int64_t rows, int64_t vocab) {
    float lut[256];
    for (int c = 0; c < 256; ++c) {
        int e = (c >> 3) & 15, m = c & 7;
        float value = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.f + m / 8.f, e - 7);
        if ((c & 127) == 127) value = NAN;
        lut[c] = (c & 128) ? -value : value;
    }
    for (int64_t r = 0; r < rows; ++r) {
        int64_t id = ids[r];
        if (id < 0 || id >= vocab) {
            std::memset(out + r * 256, 0, 512);
            continue;
        }
        for (int group = 0; group < 8; ++group) {
            const int e = scales[id * 8 + group];
            const float scale = e == 255 ? NAN : std::ldexp(1.f, e - 127);
            for (int j = 0; j < 32; ++j) {
                float value = lut[codes[id * 256 + group * 32 + j]] * scale;
                uint32_t bits;
                std::memcpy(&bits, &value, 4);
                if ((bits & 0x7fffffff) > 0x7f800000) bits = 0x7fc00000;
                else bits += 0x7fff + ((bits >> 16) & 1);
                out[r * 256 + group * 32 + j] = bits >> 16;
            }
        }
    }
}
