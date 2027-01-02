#pragma once

#include "vramflow/block_table.hpp"

#include <cuda_runtime_api.h>

#include <memory>
#include <mutex>
#include <span>

namespace vramflow {

// A bounded pair of pools on the CUDA device current at construction.
// Calls are serialized. Different submitted copies may run concurrently.
class BlockStore {
public:
    BlockStore(std::size_t block_bytes, std::size_t host_slots, std::size_t device_slots);
    ~BlockStore();
    BlockStore(const BlockStore&) = delete;
    BlockStore& operator=(const BlockStore&) = delete;

    // The store owns its copy. No caller buffer remains in use after put or read.
    BlockId put(Tier tier, std::span<const std::byte> data);
    std::vector<std::byte> read(BlockId id);

    // The caller owns the CUDA buffer and stream on the store's device.
    // Both copies finish on that stream before the caller can reuse either slot.
    BlockId put_from_device(std::span<const std::byte> src, cudaStream_t stream);
    void load_to_device(BlockId id, std::span<std::byte> dst, cudaStream_t stream);

    void release(BlockId id);
    void pin(BlockId id);
    void unpin(BlockId id);
    void touch(BlockId id);
    [[nodiscard]] BlockInfo info(BlockId id) const;
    [[nodiscard]] std::size_t free_slots(Tier tier) const;
    [[nodiscard]] std::optional<BlockId> lru_device() const;

    // Move to the opposite tier. A successful poll or wait consumes the ticket.
    void move_sync(BlockId id);
    Transfer submit(BlockId id);
    [[nodiscard]] bool poll(Transfer op);
    void wait(Transfer op);
    void cancel(Transfer op);  // Wait for the copy, then discard the destination.
    // Device selection failure leaves only close() available for retry. Once
    // draining starts, release everything and report the first cleanup error.
    void close();

private:
    struct State;
    mutable std::mutex mutex_;
    std::unique_ptr<State> state_;
    State& state() const;
    bool retire(Transfer op, bool blocking, bool commit);
};

} // namespace vramflow
