#include "../benchmarks/pattern.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void misplaced_region() {
    for (unsigned block = 0; block < 4; ++block) {
        std::vector<std::byte> expected(1 << 18);
        benchmark::fill_pattern(expected, block);
        benchmark::stamp_pattern(expected, block);
        // The old transfer and block patterns had the same 256 bytes at
        // both offsets, so a misplaced region passed a full byte comparison.
        auto actual = expected;
        std::copy_n(actual.begin() + 256, 256, actual.begin() + 65536);
        check(actual != expected, "misplaced region escaped verification");
        check(std::none_of(expected.begin(), expected.end(), [](std::byte b) {
            return b == std::byte{0} || b == std::byte{0xff};
        }), "valid payload contains an uninitialized or poison byte");
    }
}

void stale_pass() {
    for (unsigned size : {1, 2, 3, 255, 256, 257, 258, 259, 65537}) {
        std::vector<std::byte> expected(size);
        benchmark::fill_pattern(expected);
        benchmark::stamp_pattern(expected, 253);
        auto stale = expected;
        benchmark::stamp_pattern(expected, 254);
        for (unsigned offset = 0; offset < size; offset += 256)
            check(stale[offset] != expected[offset], "stale pass escaped verification");
    }
    std::array<std::byte, 3> first{}, later{};
    benchmark::stamp_pattern(first, 0);
    for (unsigned index : {254u, 255u, 254u * 254u, 175999u}) {
        benchmark::stamp_pattern(later, index);
        check(first != later, "pass identifier wrapped");
    }
}
} // namespace

int main() {
    try {
        misplaced_region();
        stale_pass();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
