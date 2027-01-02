// Replay the same logical requests with resident data and with two LRU slots.
#include "vramflow/block_store.hpp"
#include "device_info.hpp"
#include "pattern.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace vramflow;
using Clock = std::chrono::steady_clock;
using Micros = std::chrono::duration<double, std::micro>;
using Payloads = std::array<std::vector<std::byte>, 4>;
constexpr std::array requests{0, 2, 2, 3, 1, 1, 0, 2};
// Independent oracle. A negative victim denotes a hit.
constexpr std::array victims{-1, 1, -1, 0, 2, -1, 3, 1};
enum class Mode { gpu_only, sync_lru, async_lru };
constexpr std::array modes{Mode::gpu_only, Mode::sync_lru, Mode::async_lru};
constexpr std::array names{"gpu_only", "sync_lru", "async_lru"};

struct Options {
    int bytes = 1048576;
    int trials = 8;
    int warmup = 2;
};

Options options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view text = argv[i + 1];
        auto parse = [&](int low, int high) {
            int value = 0;
            const auto end = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, value);
            if (ec != std::errc{} || ptr != end || value < low || value > high)
                throw std::invalid_argument("invalid " + std::string(key) + " (see --help)");
            return value;
        };
        if (key == "--bytes") opt.bytes = parse(1, 16 << 20);
        else if (key == "--trials") opt.trials = parse(1, 1000);
        else if (key == "--warmup") opt.warmup = parse(0, 100);
        else throw std::invalid_argument("unknown option " + std::string(key));
    }
    return opt;
}

struct Sample {
    std::optional<double> submit_us;
    double complete_us;
    int victim;
};

void replay(Mode mode, int trial, const Payloads& data, bool check_steps) {
    const bool resident = mode == Mode::gpu_only;
    const auto bytes = data.front().size();
    // Both LRU modes get one spare slot per tier for incoming copies.
    BlockStore store(bytes, resident ? 0 : 3, resident ? 4 : 3);
    std::array<BlockId, 4> ids{};
    for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = store.put(resident || i < 2 ? Tier::device : Tier::host, data[i]);

    std::array<Sample, requests.size()> samples{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto id = ids[requests[i]];
        const auto expected = resident ? -1 : victims[i];
        std::optional<BlockId> victim;
        auto& sample = samples[i];
        const auto begin = Clock::now();
        if (store.info(id).location.tier == Tier::device) {
            store.touch(id);
        } else {
            victim = store.lru_device();
            if (!victim) throw std::runtime_error("no eviction candidate");
            if (mode == Mode::async_lru) {
                const auto out = store.submit(*victim);
                const auto in = store.submit(id);
                sample.submit_us = Micros(Clock::now() - begin).count();
                store.wait(out);
                store.wait(in);
            } else {
                store.move_sync(*victim);
                store.move_sync(id);
            }
        }
        sample.complete_us = Micros(Clock::now() - begin).count();

        sample.victim = victim ? static_cast<int>(std::find(ids.begin(), ids.end(), *victim) - ids.begin()) : -1;
        if (sample.victim != expected)
            throw std::runtime_error("unexpected hit or LRU victim at step " + std::to_string(i + 1));
        if (store.info(id).location.tier != Tier::device ||
            (victim && store.info(*victim).location.tier != Tier::host) ||
            store.free_slots(Tier::host) != (resident ? 0u : 1u) ||
            store.free_slots(Tier::device) != (resident ? 0u : 1u))
            throw std::runtime_error("incorrect residency or slot count");

        // Only the separate verification replay reads between requests.
        // Reading the newest GPU block and the outgoing host block preserves
        // the ordering of the two device residents.
        if (check_steps && (store.read(id) != data[requests[i]] ||
                            (victim && store.read(*victim) != data[sample.victim])))
            throw std::runtime_error("wrong bytes at step " + std::to_string(i + 1));
    }

    // All runs check the final placement and contents of every block.
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto expected = resident || i == 0 || i == 2 ? Tier::device : Tier::host;
        if (store.info(ids[i]).location.tier != expected || store.read(ids[i]) != data[i])
            throw std::runtime_error("wrong tier or bytes for block " + std::to_string(i));
    }
    store.close();
    if (trial <= 0) return;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& row = samples[i];
        const bool hit = row.victim < 0;
        std::cout << names[static_cast<std::size_t>(mode)] << ',' << trial << ',' << i + 1
                  << ',' << requests[i] << ',' << hit << ',';
        if (!hit) std::cout << row.victim;
        std::cout << ',';
        if (row.submit_us) std::cout << *row.submit_us;
        std::cout << ',' << row.complete_us << ',' << (hit ? 0 : 2 * bytes) << '\n';
    }
}

void run(Options opt) {
    benchmark::describe_device();
    std::cout << "mode,trial,step,block,hit,victim,submit_us,complete_us,bytes_moved\n"
              << std::fixed << std::setprecision(3);
    Payloads data;
    for (std::size_t block = 0; block < data.size(); ++block) {
        data[block].resize(opt.bytes);
        benchmark::fill_pattern(data[block], block);
    }
    unsigned pass = 0;
    const auto run_one = [&](Mode mode, int trial, bool check_steps) {
        for (auto& block : data) benchmark::stamp_pattern(block, pass++);
        replay(mode, trial, data, check_steps);
    };
    for (const auto mode : modes) run_one(mode, -opt.warmup, true);
    for (int round = 0; round < opt.warmup + opt.trials; ++round) {
        for (std::size_t i = 0; i < modes.size(); ++i)
            run_one(modes[(round + i) % modes.size()], round - opt.warmup + 1, false);
    }
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("could not write trace CSV");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "vramflow-block-trace [--bytes 1..16777216] [--trials 1..1000] [--warmup 0..100]\n"
                     "Defaults: 1048576 bytes per block, 8 trials, 2 warm-ups per mode.\n"
                     "complete_us measures lookup through touch or completed replacement.\n"
                     "submit_us ends after both submissions on asynchronous misses only.\n";
        return 0;
    }
    try {
        run(options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "vramflow-block-trace: " << error.what() << '\n';
        return 1;
    }
}
