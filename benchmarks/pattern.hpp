#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace benchmark {
// Set up once per allocation. Fold high address bits into each byte so that
// segments at offsets such as 256 and 65536 don't repeat the same pattern.
// Reserve zero for blank memory and 0xff for intentionally poisoned memory.
inline void fill_pattern(std::span<std::byte> data, unsigned block = 0) {
    for (std::size_t i = 0; i < data.size(); ++i) {
        const std::uint32_t x = static_cast<std::uint32_t>(i) * 0x9e3779b9u;
        data[i] = std::byte(1 + ((x ^ (x >> 16)) + block) % 254u);
    }
}

// Stamp each region with both its offset and pass number. Three base-254
// digits cover 1,048,576 regions (256 MiB) plus 176,000 passes at CLI limits.
inline void stamp_pattern(std::span<std::byte> data, unsigned pass) {
    unsigned tag = pass;
    for (std::size_t i = 0; i < data.size(); i += 256, ++tag) {
        data[i] = std::byte(1 + tag % 254);
        if (i + 1 < data.size()) data[i + 1] = std::byte(1 + tag / 254 % 254);
        if (i + 2 < data.size()) data[i + 2] = std::byte(1 + tag / (254 * 254));
    }
}
} // namespace benchmark
