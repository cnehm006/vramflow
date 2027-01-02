#include "vramflow/block_table.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace vramflow;
using enum Tier;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok)
        throw std::runtime_error(std::string(where.function_name()) + " failed at line " +
                                 std::to_string(where.line()));
}

template<class Error, class F>
void rejects(F action, std::source_location where = std::source_location::current()) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    check(false, where);
}

void slot_reuse() {
    rejects<std::invalid_argument>([] { BlockTable empty(0, 0); });
    rejects<std::length_error>([] { BlockTable huge(std::numeric_limits<std::size_t>::max(), 1); });
    BlockTable table(0, 1), other(0, 1);
    const auto invalid = static_cast<Tier>(2);
    rejects<std::invalid_argument>([&] { (void)table.allocate(invalid); });
    rejects<std::invalid_argument>([&] { (void)table.free_slots(invalid); });
    check(table.free_slots(device) == 1);
    const auto original = table.allocate(device);
    const auto foreign = other.allocate(device);
    rejects<std::invalid_argument>([&] { table.release(foreign); });
    rejects<std::length_error>([&] { (void)table.allocate(device); });
    rejects<std::length_error>([&] { (void)table.begin_move(original); });
    check(table.lru_device() == original);
    table.release(original);
    rejects<std::invalid_argument>([&] { table.release(original); });

    const auto next = table.allocate(device);
    check(original != next);
    rejects<std::invalid_argument>([&] { table.touch(original); });
    rejects<std::invalid_argument>([&] { table.release(original); });
    check(table.free_slots(device) == 0 && table.lru_device() == next);
}

void eviction_order() {
    BlockTable table(1, 2);
    auto a = table.allocate(device);
    auto b = table.allocate(device);
    check(table.lru_device() == a);
    table.touch(a);
    check(table.lru_device() == b);

    table.pin(b);
    table.pin(b);
    table.unpin(b);
    check(table.info(b).pins == 1 && table.lru_device() == a);
    rejects<std::logic_error>([&] { table.release(b); });
    rejects<std::logic_error>([&] { (void)table.begin_move(b); });
    auto download = table.begin_move(a);
    check(!table.lru_device());
    table.unpin(b);
    rejects<std::logic_error>([&] { table.unpin(b); });
    check(table.info(b).pins == 0 && table.lru_device() == b);
    table.finish(download, true);
    table.finish(table.begin_move(a), true);
    check(table.lru_device() == b);
}

void reservation_and_retry() {
    BlockTable table(2, 1);
    auto a = table.allocate(host);
    auto b = table.allocate(host);
    auto source = table.info(a).location;
    auto first = table.begin_move(a);
    check(table.free_slots(host) == 0 && table.free_slots(device) == 0);
    check(table.info(a).location.tier == host && table.info(a).pending.has_value());
    check(table.info(a).pending->tier == device && !table.lru_device());
    rejects<std::logic_error>([&] { table.release(a); });
    rejects<std::logic_error>([&] { table.pin(a); });
    rejects<std::logic_error>([&] { table.touch(a); });
    rejects<std::logic_error>([&] { (void)table.begin_move(a); });
    rejects<std::length_error>([&] { (void)table.begin_move(b); });
    check(!table.info(b).pending);

    table.finish(first, false);
    check(table.info(a).location.tier == host && table.info(a).location.index == source.index);
    check(!table.info(a).pending && table.free_slots(device) == 1);
    auto retry = table.begin_move(a);
    // A delayed completion must not finish a new copy between the very same slots.
    rejects<std::logic_error>([&] { table.finish(first, true); });
    check(table.info(a).pending.has_value() && table.free_slots(device) == 0);
    table.finish(retry, true);
    rejects<std::logic_error>([&] { table.finish(retry, false); });
    check(table.free_slots(host) == 1 && table.lru_device() == a);
    table.release(a);
    table.finish(table.begin_move(b), true);
    check(table.free_slots(host) == 2 && table.lru_device() == b);
}

// Two uploads and two downloads, across every completion order and cancellation mask.
void interleaved_copies() {
    std::array<unsigned, 4> order{0, 1, 2, 3};
    do {
        for (unsigned mask = 0; mask < 16; ++mask) {
            BlockTable table(4, 4);
            std::array ids{table.allocate(host), table.allocate(host),
                           table.allocate(device), table.allocate(device)};
            std::array moves{table.begin_move(ids[0]), table.begin_move(ids[1]),
                             table.begin_move(ids[2]), table.begin_move(ids[3])};
            auto verify = [&] {
                std::set<std::pair<Tier, std::size_t>> used;
                for (auto id : ids) {
                    const auto info = table.info(id);
                    check(used.emplace(info.location.tier, info.location.index).second);
                    if (info.pending)
                        check(used.emplace(info.pending->tier, info.pending->index).second);
                }
                for (auto tier : {host, device}) {
                    const auto occupied = std::count_if(used.begin(), used.end(),
                        [tier](const auto& slot) { return slot.first == tier; });
                    check(occupied + table.free_slots(tier) == 4);
                }
            };
            verify();
            for (auto i : order) {
                const auto before = table.info(ids[i]);
                const bool commit = mask & (1u << i);
                check(before.pending.has_value());
                const auto expected = commit ? *before.pending : before.location;
                table.finish(moves[i], commit);
                const auto after = table.info(ids[i]);
                check(!after.pending && after.location.tier == expected.tier &&
                      after.location.index == expected.index);
                verify();
            }
            for (auto id : ids) table.release(id);
            check(table.free_slots(host) == 4 && table.free_slots(device) == 4);
        }
    } while (std::next_permutation(order.begin(), order.end()));
}
} // namespace

int main() {
    try {
        slot_reuse();
        eviction_order();
        reservation_and_retry();
        interleaved_copies();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
