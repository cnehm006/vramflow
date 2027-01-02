#include "vramflow/block_table.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <iterator>
#include <limits>
#include <list>
#include <random>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {
using namespace vramflow;
using enum Tier;

static_assert(!std::is_copy_constructible_v<BlockTable> && !std::is_move_constructible_v<BlockTable>);
static_assert(!std::is_copy_assignable_v<BlockTable> && !std::is_move_assignable_v<BlockTable>);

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

void restored_eviction_age() {
    // The oldest eligible block can be on either side of an uneven tree.
    BlockTable table(4, 5);
    auto a = table.allocate(device);
    auto upload = table.allocate(host);
    auto b = table.allocate(device);
    auto c = table.allocate(device);
    auto d = table.allocate(device);
    auto e = table.allocate(device);
    table.pin(c);
    table.pin(d);
    table.pin(e);
    // A still wins its subtree after a touch, but B is now older overall.
    table.touch(a);
    check(table.lru_device() == b);
    const auto age = table.info(b).last_use;
    const auto down = table.begin_move(b);
    check(table.lru_device() == a);
    table.unpin(e);
    check(table.lru_device() == e);
    table.finish(down, false);
    check(table.info(b).last_use == age && table.lru_device() == b);

    table.pin(b);
    table.pin(b);
    table.unpin(b);
    check(table.lru_device() == e);
    table.unpin(b);
    check(table.info(b).last_use == age && table.lru_device() == b);
    table.touch(c);  // A pinned block may acquire a new age before unpin.
    table.unpin(c);
    table.finish(table.begin_move(b), true);
    const auto up = table.begin_move(upload);
    check(table.lru_device() == e);
    table.finish(up, true);
    check(table.info(upload).location.tier == device);
    table.release(e);
    check(table.lru_device() == a);
    table.release(a);
    check(table.lru_device() == c);
    table.release(c);
    check(table.lru_device() == upload);
    table.unpin(d);
    check(table.lru_device() == d);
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

void expired_tickets() {
    BlockTable table(1, 1);
    constexpr BlockId empty_id;
    constexpr Transfer empty_ticket;
    static_assert(empty_id.generation == 0 && empty_ticket.id.generation == 0 &&
                  empty_ticket.attempt == 0);
    auto first = table.allocate(host);
    auto previous = table.begin_move(first);
    table.finish(previous, false);
    table.release(first);

    // Same logical index and attempt number, but a different allocation.
    auto next = table.allocate(host);
    auto current = table.begin_move(next);
    check(first.index == next.index && first != next && previous.attempt == current.attempt);
    rejects<std::invalid_argument>([&] { table.release(empty_id); });
    rejects<std::invalid_argument>([&] { table.finish(empty_ticket, true); });
    rejects<std::invalid_argument>([&] { table.finish(previous, false); });
    rejects<std::invalid_argument>([&] { table.finish(previous, true); });
    check(table.free_slots(host) == 0 && table.free_slots(device) == 0);
    table.finish(current, true);
    check(table.free_slots(host) == 1 && table.lru_device() == next);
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

// The model stores live blocks in order of use. It has no timestamps, free
// lists or generation counters. The table chooses physical slot numbers.
void mixed_operations(std::size_t hosts, std::size_t devices) {
    struct Live {
        BlockId id;
        Slot source;
        unsigned pins = 0;
        std::optional<Slot> destination;
        Transfer ticket;
    };
    BlockTable table(hosts, devices);
    std::list<Live> lru;
    std::mt19937 rng(0x5a17);
    auto space = [&](Tier tier) {
        std::size_t remaining = tier == host ? hosts : devices;
        for (const auto& block : lru) {
            if (block.source.tier == tier) --remaining;
            if (block.destination && block.destination->tier == tier) --remaining;
        }
        return remaining;
    };

    for (unsigned step = 0; step < 5000; ++step) {
        if (lru.empty() || rng() % 5 == 0) {
            const auto tier = rng() % 2 ? host : device;
            if (space(tier)) {
                const auto id = table.allocate(tier);
                const auto slot = table.info(id).location;
                check(slot.tier == tier);
                lru.push_back({id, slot, 0, {}, {}});
            } else {
                rejects<std::length_error>([&] { (void)table.allocate(tier); });
            }
        } else {
            auto it = std::next(lru.begin(), static_cast<std::ptrdiff_t>(rng() % lru.size()));
            const auto id = it->id;
            if (it->destination) {
                const bool commit = rng() % 2;
                table.finish(it->ticket, commit);
                if (commit) {
                    it->source = *it->destination;
                    lru.splice(lru.end(), lru, it);
                }
                it->destination.reset();
            } else if (it->pins && rng() % 2) {
                table.unpin(id);
                --it->pins;
            } else if (rng() % 4 == 0) {
                table.pin(id);
                ++it->pins;
            } else if (it->pins || rng() % 3 == 0) {
                table.touch(id);
                lru.splice(lru.end(), lru, it);
            } else if (rng() % 2) {
                table.release(id);
                lru.erase(it);
                rejects<std::invalid_argument>([&] { (void)table.info(id); });
            } else {
                const auto tier = it->source.tier == host ? device : host;
                if (space(tier)) {
                    it->ticket = table.begin_move(id);
                    it->destination = table.moving(it->ticket).pending;
                    check(it->destination && it->destination->tier == tier);
                } else {
                    rejects<std::length_error>([&] { (void)table.begin_move(id); });
                }
            }
        }

        std::set<std::pair<Tier, std::size_t>> used;
        auto claim = [&](Slot slot) {
            check(slot.index < (slot.tier == host ? hosts : devices));
            check(used.emplace(slot.tier, slot.index).second);
        };
        std::optional<BlockId> victim;
        for (const auto& block : lru) {
            auto info = table.info(block.id);
            check(info.location == block.source && info.pending == block.destination);
            check(info.pins == block.pins);
            claim(block.source);
            if (block.destination) claim(*block.destination);
            if (!victim && !block.destination && !block.pins && block.source.tier == device)
                victim = block.id;
        }
        check(table.lru_device() == victim);
        for (auto tier : {host, device}) check(table.free_slots(tier) == space(tier));
    }
}
} // namespace

int main() {
    try {
        slot_reuse();
        eviction_order();
        restored_eviction_age();
        reservation_and_retry();
        expired_tickets();
        interleaved_copies();
        mixed_operations(0, 2);
        mixed_operations(2, 0);
        mixed_operations(1, 1);
        mixed_operations(2, 5);
        mixed_operations(5, 2);
        mixed_operations(17, 33);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
