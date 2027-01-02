#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace vramflow {

enum class Tier { host, device };

struct Slot {
    Tier tier;
    std::size_t index;
    bool operator==(const Slot&) const = default;
};

// Slot numbers can change on every copy. The logical ID survives those moves.
// Generation zero is reserved so even a default-constructed handle is invalid.
struct BlockId {
    std::size_t index = 0;
    std::uint64_t generation = 0;
    bool operator==(const BlockId&) const = default;
};

struct Transfer {
    BlockId id;
    std::uint64_t attempt = 0;
};

struct BlockInfo {
    Slot location;
    std::optional<Slot> pending;
    std::size_t pins = 0;
    std::uint64_t last_use = 0;
};

// One owner serializes calls. No CUDA dependency or allocation in the move path.
class BlockTable {
public:
    BlockTable(std::size_t host_slots, std::size_t device_slots);
    BlockTable(const BlockTable&) = delete;
    BlockTable& operator=(const BlockTable&) = delete;

    [[nodiscard]] BlockId allocate(Tier tier);
    void release(BlockId id);
    void pin(BlockId id);
    void unpin(BlockId id);
    void touch(BlockId id);
    [[nodiscard]] std::optional<BlockId> lru_device() const;
    [[nodiscard]] std::size_t free_slots(Tier tier) const;
    [[nodiscard]] BlockInfo info(BlockId id) const;

    [[nodiscard]] Transfer begin_move(BlockId id);
    [[nodiscard]] BlockInfo moving(Transfer op) const;
    // The caller must first establish that the copy has stopped accessing both slots.
    void finish(Transfer op, bool commit);

private:
    struct Entry {
        BlockInfo info{};
        std::uint64_t generation = 0;
        std::uint64_t attempt = 0;
    };
    std::vector<Entry> entries_;
    std::vector<std::size_t> vacant_, host_, device_;
    // A tournament tree over physical device slots. Each internal node
    // holds the oldest eligible entry in its subtree, with the winner at 1.
    std::vector<std::size_t> lru_;
    std::uint64_t clock_ = 0;

    void update_lru(std::size_t index) noexcept;
    const Entry& lookup(BlockId id) const;
    Entry& resident(BlockId id);
    Slot take(Tier tier);
    void give_back(Slot slot);
};

} // namespace vramflow
