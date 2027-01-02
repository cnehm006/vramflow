#include "vramflow/block_store.hpp"

#include <barrier>
#include <cstddef>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace vramflow;
constexpr std::size_t bytes = 65537;  // Include an unaligned last byte.

std::vector<std::byte> pattern(unsigned seed) {
    std::vector<std::byte> data(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
        data[i] = std::byte((seed + i * 73 + (i >> 8) + (i >> 16)) & 255);
    return data;
}

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Error, class F>
void rejects(F action, const char* message) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

void full_pools_and_reuse() {
    rejects<std::invalid_argument>([] { BlockStore bad(0, 1, 1); }, "zero-size block accepted");
    rejects<std::length_error>([] {
        BlockStore bad(std::numeric_limits<std::size_t>::max(), 1, 2);
    }, "device byte count overflow");
    BlockStore store(bytes, 1, 1);
    const auto original = pattern(1);
    auto input = original;
    input.pop_back();
    rejects<std::invalid_argument>([&] { store.put(Tier::host, input); }, "short block accepted");
    input = original;
    rejects<std::invalid_argument>([&] { store.put(static_cast<Tier>(2), input); }, "invalid tier");
    const auto id = store.put(Tier::host, input);
    input = pattern(2);
    const auto occupied = store.put(Tier::device, input);
    rejects<std::length_error>([&] { store.submit(id); }, "moved into a full device pool");
    rejects<std::length_error>([&] { store.put(Tier::host, input); }, "host budget exceeded");
    check(!store.info(id).pending && store.read(id) == original, "failed move changed the source");
    check(store.read(occupied) == input, "failed move overwrote the device slot");

    store.release(occupied);
    store.move_sync(id);
    check(store.info(id).location.tier == Tier::device && store.read(id) == original,
          "sync upload failed after making space");
    rejects<std::invalid_argument>([&] { store.release(occupied); }, "stale handle released a slot");
    store.pin(id);
    check(!store.lru_device(), "pinned block eligible for eviction");
    rejects<std::logic_error>([&] { store.move_sync(id); }, "moved a pinned block");
    rejects<std::logic_error>([&] { store.release(id); }, "freed a pinned block");
    store.unpin(id);
    check(store.lru_device() == id, "unpinned block unavailable for eviction");
    store.move_sync(id);
    check(store.read(id) == original, "sync round trip changed data");
    store.release(id);
    rejects<std::invalid_argument>([&] { store.read(id); }, "read after release");
}

void opposite_transfers() {
    BlockStore store(bytes, 2, 2);
    const auto a = pattern(3), b = pattern(4);
    const auto host = store.put(Tier::host, a);
    const auto device = store.put(Tier::device, b);
    const auto upload = store.submit(host);
    const auto download = store.submit(device);
    check(store.free_slots(Tier::host) == 0 && store.free_slots(Tier::device) == 0,
          "pending copies must retain both endpoints");
    check(!store.lru_device(), "moving block eligible for eviction");
    rejects<std::logic_error>([&] { store.read(host); }, "read a moving block");
    rejects<std::logic_error>([&] { store.release(device); }, "released a moving block");
    rejects<std::logic_error>([&] { store.submit(device); }, "submitted the same move twice");
    rejects<std::logic_error>([&] { store.pin(host); }, "pinned a moving block");

    // Retire in reverse order. Hardware may already have finished both copies.
    store.wait(download);
    check(store.info(host).pending.has_value(), "wait retired the wrong ticket");
    if (!store.poll(upload)) store.wait(upload);
    check(store.info(host).location.tier == Tier::device && store.read(host) == a, "bad upload");
    check(store.info(device).location.tier == Tier::host && store.read(device) == b, "bad download");
    check(store.free_slots(Tier::host) == 1 && store.free_slots(Tier::device) == 1,
          "completion leaked a slot");
}

void cancel_and_reuse(Tier source, Tier target) {
    BlockStore store(bytes, 1, 1);
    const auto a = pattern(5), b = pattern(6);
    const auto id = store.put(source, a);
    const auto old = store.submit(id);
    store.cancel(old);
    const auto replacement = store.put(target, b);
    check(store.info(id).location.tier == source && store.read(id) == a, "cancel lost the source");
    check(store.read(replacement) == b, "cancelled transfer corrupted a reused slot");
    store.release(replacement);
    const auto retry = store.submit(id);
    rejects<std::logic_error>([&] { store.wait(old); }, "old ticket completed a newer transfer");
    store.wait(retry);
    check(store.info(id).location.tier == target && store.read(id) == a, "retry after cancel failed");
}

void unequal_pools(Tier small) {
    // Only two events exist. Force the large tier's slot indices above
    // both event indices, with one transfer active in each direction.
    const auto large = small == Tier::host ? Tier::device : Tier::host;
    BlockStore store(bytes, small == Tier::host ? 2 : 5, small == Tier::host ? 5 : 2);
    for (unsigned i = 0; i < 3; ++i) store.put(large, pattern(i));
    const auto a = store.put(small, pattern(10));
    const auto b = store.put(large, pattern(11));
    const auto first = store.submit(a);
    const auto second = store.submit(b);
    const auto dest = store.info(a).pending;
    check(dest && dest->index >= 2 && store.info(b).location.index >= 2,
          "test did not reach high slot indices");
    check(!store.free_slots(small) && !store.free_slots(large), "wrong reservation count");
    store.cancel(second);
    const auto retry = store.submit(b);
    rejects<std::logic_error>([&] { (void)store.poll(second); }, "old poll consumed the retry");
    store.wait(retry);
    store.wait(first);
    check(store.info(a).location.tier == large && store.read(a) == pattern(10), "bad large slot");
    check(store.info(b).location.tier == small && store.read(b) == pattern(11), "bad small slot");
    check(store.free_slots(small) == 1 && store.free_slots(large) == 1, "lost a staging slot");
}

void competing_completions() {
    BlockStore store(bytes, 1, 1);
    const auto data = pattern(12);
    const auto id = store.put(Tier::host, data);
    for (int i = 0; i < 16; ++i) {
        const auto from = store.info(id).location.tier;
        const auto ticket = store.submit(id);
        std::barrier ready(2);
        auto retire = [&](bool commit) {
            ready.arrive_and_wait();
            try {
                if (commit) store.wait(ticket);
                else store.cancel(ticket);
                return true;
            } catch (const std::logic_error&) {
                return false;
            }
        };
        auto other = std::async(std::launch::async, retire, false);
        const bool committed = retire(true);
        check(committed != other.get(), "a ticket must be consumed exactly once");
        const auto after = store.info(id);
        check(!after.pending && (after.location.tier != from) == committed,
              "the losing caller changed ownership");
        check(store.read(id) == data, "competing completions changed bytes");
        check(store.free_slots(Tier::host) + store.free_slots(Tier::device) == 1,
              "competing completions changed capacity");
    }
}

void concurrent_reuse() {
    constexpr unsigned workers = 4;
    BlockStore store(bytes, workers, workers);
    std::vector<std::future<void>> tasks;
    for (unsigned i = 0; i < workers; ++i) {
        tasks.push_back(std::async(std::launch::async, [&, i] {
            for (unsigned round = 0; round < 12; ++round) {
                const auto data = pattern(i + workers * round);
                const auto id = store.put(i % 2 ? Tier::host : Tier::device, data);
                const auto op = store.submit(id);
                store.wait(op);
                check(store.read(id) == data, "concurrent copy mixed blocks");
                store.move_sync(id);
                check(store.read(id) == data, "concurrent round trip changed data");
                store.release(id);
            }
        }));
    }
    for (auto& task : tasks) task.get();
    check(store.free_slots(Tier::host) == workers && store.free_slots(Tier::device) == workers,
          "concurrent reuse leaked slots");
}

void close_with_pending_work() {
    BlockStore store(bytes, 1, 1);
    const auto id = store.put(Tier::host, pattern(7));
    const auto op = store.submit(id);
    store.close();
    store.close();
    rejects<std::logic_error>([&] { store.wait(op); }, "closed store accepted a transfer");
    rejects<std::logic_error>([&] { store.put(Tier::device, pattern(8)); }, "closed store accepted data");
}
}  // namespace

int main() {
    try {
        full_pools_and_reuse();
        opposite_transfers();
        cancel_and_reuse(Tier::host, Tier::device);
        cancel_and_reuse(Tier::device, Tier::host);
        unequal_pools(Tier::host);
        unequal_pools(Tier::device);
        competing_completions();
        concurrent_reuse();
        close_with_pending_work();
    } catch (const std::exception& e) {
        std::cerr << "block store test failed: " << e.what() << '\n';
        return 1;
    }
}
