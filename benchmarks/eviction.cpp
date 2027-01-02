// CPU metadata only. Compile block_table.cpp separately without link-time
// optimization so even a repeated lookup must call the public API each time.
#include "vramflow/block_table.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace vramflow;
using Clock = std::chrono::steady_clock;
constexpr std::array<std::size_t, 5> sizes{2, 128, 930, 4096, 16384};

struct Options {
    int trials = 7;
    int warmup = 1;
    int iterations = 16384;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view flag = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing option value");
        const std::string_view arg = argv[i + 1];
        auto number = [&](int low, int high) {
            int value = 0;
            const auto end = arg.data() + arg.size();
            const auto [ptr, ec] = std::from_chars(arg.data(), end, value);
            if (ec != std::errc{} || ptr != end || value < low || value > high)
                throw std::invalid_argument("invalid " + std::string(flag) + " (see --help)");
            return value;
        };
        if (flag == "--trials") options.trials = number(1, 100);
        else if (flag == "--warmup") options.warmup = number(0, 10);
        else if (flag == "--iterations") options.iterations = number(1, 1000000);
        else throw std::invalid_argument("unknown option " + std::string(flag));
    }
    return options;
}

template<bool rotate>
void measure(BlockTable& table, const std::vector<BlockId>& order,
             int trial, std::size_t iterations) {
    // Start both modes with exactly the same recency order. Moving the oldest
    // entry to the back makes the next element in the cycle the new victim.
    for (auto id : order) table.touch(id);
    std::vector<BlockId> cycle(iterations + 1);
    for (std::size_t i = 0; i < cycle.size(); ++i) cycle[i] = order[i % order.size()];
    std::vector<BlockId> observed(iterations);

    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        if constexpr (rotate) table.touch(cycle[i]);
        observed[i] = table.lru_device().value();
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);

    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto expected = rotate ? cycle[i + 1] : order.front();
        if (observed[i] != expected)
            throw std::runtime_error("wrong victim at operation " + std::to_string(i));
        // Compare complete handles above. Only indices are stable across processes.
        checksum += (std::uint64_t{i} + 1) * (observed[i].index + 1);
    }
    if (trial <= 0) return;
    if (ns.count() <= 0) throw std::runtime_error("timer resolution exceeded, increase iterations");
    std::cout << order.size() << ',' << (rotate ? "touch_lookup" : "lookup_only") << ','
              << trial << ',' << iterations << ',' << ns.count() << ','
              << static_cast<double>(ns.count()) / iterations << ',' << checksum << '\n';
}

void run(Options options) {
    std::cout << "slots_per_tier,mode,trial,iterations,elapsed_ns,ns_per_operation,checksum\n"
              << std::fixed << std::setprecision(6);
    for (int round = 0; round < options.warmup + options.trials; ++round) {
        const int trial = round - options.warmup + 1;
        for (std::size_t index = 0; index < sizes.size(); ++index) {
            const auto size = sizes[(index + round) % sizes.size()];
            BlockTable table(size, size);
            std::vector<BlockId> order(size);
            for (auto& id : order) {
                (void)table.allocate(Tier::host);
                id = table.allocate(Tier::device);
            }
            // Use a specified shuffle so both binaries see identical access patterns.
            std::mt19937 random(0x51a7u + trial);
            for (auto n = size; n > 1; --n) std::swap(order[n - 1], order[random() % n]);
            if (round % 2 == 0) measure<false>(table, order, trial, options.iterations);
            measure<true>(table, order, trial, options.iterations);
            if (round % 2 != 0) measure<false>(table, order, trial, options.iterations);
        }
    }
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("could not write benchmark CSV");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "vramflow-eviction [--trials 1..100] [--warmup 0..10] [--iterations 1..1000000]\n"
                     "Defaults: 7 trials, 1 warm-up, 16384 operations per trial and mode.\n"
                     "touch_lookup rotates the oldest block, lookup_only repeats a fixed lookup.\n"
                     "Both record each victim in the timed loop. No transfers or model calls.\n";
        return 0;
    }
    try {
        run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "eviction: " << e.what() << '\n';
        return 1;
    }
}
