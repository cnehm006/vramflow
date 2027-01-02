#include "vramflow/block_table.hpp"

#include <atomic>
#include <limits>
#include <stdexcept>

namespace vramflow {
namespace {
void validate_tier(Tier tier) {
    if (tier != Tier::host && tier != Tier::device)
        throw std::invalid_argument("unknown memory tier");
}

void fill_indices(std::vector<std::size_t>& slots, std::size_t n) {
    slots.reserve(n);
    while (n) slots.push_back(--n);
}

// A process-wide generation also distinguishes handles from independent tables.
std::uint64_t next_generation() {
    static std::atomic<std::uint64_t> next{1};
    auto value = next.load(std::memory_order_relaxed);
    do {
        if (!value) throw std::overflow_error("block generations exhausted");
    } while (!next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed));
    return value;
}
} // namespace

BlockTable::BlockTable(std::size_t host_slots, std::size_t device_slots) {
    if (!host_slots && !device_slots)
        throw std::invalid_argument("at least one block slot is required");
    if (host_slots > std::numeric_limits<std::size_t>::max() - device_slots)
        throw std::length_error("slot count overflow");
    entries_.resize(host_slots + device_slots);
    fill_indices(vacant_, entries_.size());
    fill_indices(host_, host_slots);
    fill_indices(device_, device_slots);
}

std::size_t BlockTable::free_slots(Tier tier) const {
    validate_tier(tier);
    return (tier == Tier::host ? host_ : device_).size();
}

Slot BlockTable::take(Tier tier) {
    validate_tier(tier);
    auto& slots = tier == Tier::host ? host_ : device_;
    if (slots.empty())
        throw std::length_error(tier == Tier::host ? "host pool full" : "device pool full");
    const auto index = slots.back();
    slots.pop_back();
    return {tier, index};
}

void BlockTable::give_back(Slot slot) {
    (slot.tier == Tier::host ? host_ : device_).push_back(slot.index);
}

BlockId BlockTable::allocate(Tier tier) {
    const auto generation = next_generation();
    const auto slot = take(tier);
    // A free physical slot guarantees at least one unused logical entry.
    const auto index = vacant_.back();
    vacant_.pop_back();
    entries_[index] = {{slot, std::nullopt, 0, ++clock_}, generation, 0};
    return {index, generation};
}

const BlockTable::Entry& BlockTable::lookup(BlockId id) const {
    if (!id.generation || id.index >= entries_.size() ||
        entries_[id.index].generation != id.generation)
        throw std::invalid_argument("invalid or released block");
    return entries_[id.index];
}

BlockTable::Entry& BlockTable::resident(BlockId id) {
    if (lookup(id).info.pending) throw std::logic_error("copy still pending");
    return entries_[id.index];
}

BlockInfo BlockTable::info(BlockId id) const {
    return lookup(id).info;
}

void BlockTable::release(BlockId id) {
    auto& entry = resident(id);
    if (entry.info.pins) throw std::logic_error("cannot release a pinned block");
    give_back(entry.info.location);
    entry.generation = 0;
    vacant_.push_back(id.index);
}

void BlockTable::pin(BlockId id) {
    auto& pins = resident(id).info.pins;
    if (pins == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("pin count overflow");
    ++pins;
}

void BlockTable::unpin(BlockId id) {
    auto& pins = resident(id).info.pins;
    if (!pins) throw std::logic_error("block has no pins");
    --pins;
}

void BlockTable::touch(BlockId id) {
    auto& info = resident(id).info;
    info.last_use = ++clock_;
}

std::optional<BlockId> BlockTable::lru_device() const {
    std::optional<BlockId> oldest;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const auto& entry = entries_[i];
        const auto& info = entry.info;
        if (!entry.generation || info.location.tier != Tier::device || info.pins || info.pending)
            continue;
        if (!oldest || info.last_use < entries_[oldest->index].info.last_use)
            oldest = BlockId{i, entry.generation};
    }
    return oldest;
}

Transfer BlockTable::begin_move(BlockId id) {
    auto& entry = resident(id);
    if (entry.info.pins) throw std::logic_error("cannot move a pinned block");
    if (entry.attempt == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("transfer sequence exhausted");
    const auto source = entry.info.location.tier;
    entry.info.pending = take(source == Tier::host ? Tier::device : Tier::host);
    return {id, ++entry.attempt};
}

BlockInfo BlockTable::moving(Transfer op) const {
    const auto& entry = lookup(op.id);
    if (!entry.info.pending || entry.attempt != op.attempt)
        throw std::logic_error("expired transfer");
    return entry.info;
}

void BlockTable::finish(Transfer op, bool commit) {
    const auto before = moving(op);
    auto& info = entries_[op.id.index].info;
    if (commit) {
        give_back(before.location);
        info.location = *before.pending;
        info.last_use = ++clock_;
    } else {
        give_back(*before.pending);
    }
    info.pending.reset();
}
} // namespace vramflow
