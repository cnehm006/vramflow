#include "vramflow/block_store.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace vramflow {
namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct Cleanup {
    cudaError_t status = cudaSuccess;
    const char* operation = nullptr;

    void record(cudaError_t result, const char* step) noexcept {
        if (status == cudaSuccess && result != cudaSuccess) {
            status = result;
            operation = step;
        }
    }
};

template<class T, auto destroy>
struct Resource {
    T value{};
    Resource() = default;
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    cudaError_t reset() noexcept {
        return value ? destroy(std::exchange(value, T{})) : cudaSuccess;
    }
    ~Resource() { reset(); }
};

using Stream = Resource<cudaStream_t, cudaStreamDestroy>;
using Event = Resource<cudaEvent_t, cudaEventDestroy>;

std::size_t checked_size(std::size_t bytes, std::size_t host, std::size_t device) {
    if (!bytes) throw std::invalid_argument("block size must be positive");
    if (std::max(host, device) > std::numeric_limits<std::size_t>::max() / bytes)
        throw std::length_error("pool size overflow");
    return bytes;
}

cudaMemcpyKind direction(const BlockInfo& block) {
    return block.location.tier == Tier::host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
}
} // namespace

struct BlockStore::State {
    const std::size_t bytes;
    BlockTable table;
    int gpu{};
    bool faulted = false;
    Resource<void*, cudaFreeHost> host;
    Resource<void*, cudaFree> device;
    Stream uploads, downloads;
    const Tier event_tier;
    std::vector<Event> events;

    State(std::size_t size, std::size_t hosts, std::size_t devices)
        : bytes(checked_size(size, hosts, devices)), table(hosts, devices),
          event_tier(hosts < devices ? Tier::host : Tier::device),
          events(std::min(hosts, devices)) {
        check(cudaGetDevice(&gpu), "get CUDA device");
        if (hosts) check(cudaMallocHost(&host.value, hosts * bytes), "allocate pinned host pool");
        if (devices) check(cudaMalloc(&device.value, devices * bytes), "allocate device pool");
        check(cudaStreamCreateWithFlags(&uploads.value, cudaStreamNonBlocking), "create upload stream");
        check(cudaStreamCreateWithFlags(&downloads.value, cudaStreamNonBlocking), "create download stream");
        for (auto& event : events)
            check(cudaEventCreateWithFlags(&event.value, cudaEventDisableTiming), "create completion event");
    }

    std::byte* address(Slot slot) const {
        void* base = slot.tier == Tier::host ? host.value : device.value;
        return static_cast<std::byte*>(base) + slot.index * bytes;
    }

    cudaEvent_t event(const BlockInfo& block) const {
        // Every transfer holds one unique slot on each tier. Use the smaller pool.
        const Slot slot = block.location.tier == event_tier ? block.location : *block.pending;
        return events[slot.index].value;
    }

    void checked(cudaError_t status, const char* operation) {
        // A CUDA error may describe older work. Freeze both pools until teardown
        // instead of returning memory that the driver may still be using.
        if (status != cudaSuccess) faulted = true;
        check(status, operation);
    }

    // Selection is per thread. Even a device query can report a prior async error.
    struct UseDevice {
        State& state;
        int previous;
        bool changed;
        explicit UseDevice(State& s) : state(s) {
            s.checked(cudaGetDevice(&previous), "get current device");
            changed = previous != s.gpu;
            if (changed) s.checked(cudaSetDevice(s.gpu), "select pool device");
        }
        cudaError_t restore() noexcept {
            if (!std::exchange(changed, false)) return cudaSuccess;
            const auto status = cudaSetDevice(previous);
            if (status != cudaSuccess) state.faulted = true;
            return status;
        }
        void finish() { check(restore(), "restore caller device"); }
        ~UseDevice() { restore(); }
    };

    Cleanup shutdown() noexcept {
        Cleanup result;
        result.record(cudaStreamSynchronize(uploads.value), "drain upload stream");
        result.record(cudaStreamSynchronize(downloads.value), "drain download stream");
        for (auto& event : events)
            result.record(event.reset(), "destroy completion event");
        result.record(uploads.reset(), "destroy upload stream");
        result.record(downloads.reset(), "destroy download stream");
        result.record(device.reset(), "free device pool");
        result.record(host.reset(), "free pinned host pool");
        return result;
    }

    void copy(void* dst, const void* src, cudaMemcpyKind kind) {
        checked(cudaMemcpy(dst, src, bytes, kind), "blocking copy");
        checked(cudaStreamSynchronize(nullptr), "wait for blocking copy");
    }

    void validate_buffer(std::span<const std::byte> buffer, cudaStream_t stream) {
        if (buffer.size() != bytes)
            throw std::invalid_argument("CUDA buffer must be exactly one block");
        cudaPointerAttributes attrs{};
        checked(cudaPointerGetAttributes(&attrs, buffer.data()), "identify CUDA buffer");
        if (attrs.type != cudaMemoryTypeDevice || attrs.device != gpu)
            throw std::invalid_argument("buffer must be on the pool's CUDA device");
        // A captured copy could outlive the pinned block and its owner.
        cudaStreamCaptureStatus capture;
        checked(cudaStreamIsCapturing(stream, &capture), "check stream capture");
        if (capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("cannot copy host blocks during CUDA graph capture");
    }

    void copy_on_stream(void* dst, const void* src, cudaMemcpyKind kind, cudaStream_t stream) {
        checked(cudaMemcpyAsync(dst, src, bytes, kind, stream), "copy on caller stream");
        checked(cudaStreamSynchronize(stream), "wait for caller stream");
    }
};

BlockStore::BlockStore(std::size_t bytes, std::size_t hosts, std::size_t devices)
    : state_(std::make_unique<State>(bytes, hosts, devices)) {}

BlockStore::~BlockStore() {
    try {
        close();
    } catch (...) {
        // Device selection failed. Still attempt both drains before freeing memory.
        if (state_) state_->shutdown();
    }
}

BlockStore::State& BlockStore::state() const {
    if (!state_) throw std::logic_error("store closed");
    if (state_->faulted) throw std::runtime_error("CUDA failure, close this store");
    return *state_;
}

void BlockStore::close() {
    std::scoped_lock lock(mutex_);
    if (!state_) return;
    Cleanup result;
    {
        State::UseDevice guard(*state_);
        result = state_->shutdown();
        result.record(guard.restore(), "restore caller device");
    }
    state_.reset();
    check(result.status, result.operation);
}

BlockId BlockStore::put(Tier tier, std::span<const std::byte> data) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    if (data.size() != s.bytes) throw std::invalid_argument("input must be exactly one block");
    State::UseDevice guard(s);
    const auto id = s.table.allocate(tier);
    auto* dst = s.address(s.table.info(id).location);
    if (tier == Tier::host) std::memcpy(dst, data.data(), s.bytes);
    else s.copy(dst, data.data(), cudaMemcpyHostToDevice);
    guard.finish();
    return id;
}

std::vector<std::byte> BlockStore::read(BlockId id) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    const auto block = s.table.info(id);
    if (block.pending) throw std::logic_error("cannot read during a copy");
    std::vector<std::byte> result(s.bytes);
    const auto* src = s.address(block.location);
    if (block.location.tier == Tier::host) {
        std::memcpy(result.data(), src, s.bytes);
    } else {
        State::UseDevice guard(s);
        s.copy(result.data(), src, cudaMemcpyDeviceToHost);
        guard.finish();
    }
    s.table.touch(id);
    return result;
}

BlockId BlockStore::put_from_device(std::span<const std::byte> src, cudaStream_t stream) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    State::UseDevice guard(s);
    s.validate_buffer(src, stream);
    const auto id = s.table.allocate(Tier::host);
    auto* dst = s.address(s.table.info(id).location);
    s.copy_on_stream(dst, src.data(), cudaMemcpyDeviceToHost, stream);
    guard.finish();
    return id;
}

void BlockStore::load_to_device(BlockId id, std::span<std::byte> dst, cudaStream_t stream) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    const auto block = s.table.info(id);
    if (block.pending || block.location.tier != Tier::host)
        throw std::logic_error("load requires an idle host block");
    State::UseDevice guard(s);
    s.validate_buffer(dst, stream);
    s.copy_on_stream(dst.data(), s.address(block.location), cudaMemcpyHostToDevice, stream);
    guard.finish();
    s.table.touch(id);
}

void BlockStore::move_sync(BlockId id) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    State::UseDevice guard(s);
    const auto op = s.table.begin_move(id);
    const auto block = s.table.moving(op);
    s.copy(s.address(*block.pending), s.address(block.location), direction(block));
    guard.finish();
    s.table.finish(op, true);
}

Transfer BlockStore::submit(BlockId id) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    State::UseDevice guard(s);
    const auto op = s.table.begin_move(id);
    const auto block = s.table.moving(op);
    const auto stream = block.location.tier == Tier::host ? s.uploads.value : s.downloads.value;
    s.checked(cudaMemcpyAsync(s.address(*block.pending), s.address(block.location),
                              s.bytes, direction(block), stream), "submit copy");
    s.checked(cudaEventRecord(s.event(block), stream), "record copy completion");
    guard.finish();
    return op;
}

bool BlockStore::retire(Transfer op, bool blocking, bool commit) {
    std::scoped_lock lock(mutex_);
    auto& s = state();
    const auto event = s.event(s.table.moving(op));
    State::UseDevice guard(s);
    const auto status = blocking ? cudaEventSynchronize(event) : cudaEventQuery(event);
    const bool pending = !blocking && status == cudaErrorNotReady;
    if (!pending) s.checked(status, "check copy completion");
    guard.finish();
    if (pending) return false;
    s.table.finish(op, commit);
    return true;
}

bool BlockStore::poll(Transfer op) { return retire(op, false, true); }
void BlockStore::wait(Transfer op) { retire(op, true, true); }
void BlockStore::cancel(Transfer op) { retire(op, true, false); }

void BlockStore::release(BlockId id) {
    std::scoped_lock lock(mutex_);
    state().table.release(id);
}

void BlockStore::pin(BlockId id) {
    std::scoped_lock lock(mutex_);
    state().table.pin(id);
}

void BlockStore::unpin(BlockId id) {
    std::scoped_lock lock(mutex_);
    state().table.unpin(id);
}

void BlockStore::touch(BlockId id) {
    std::scoped_lock lock(mutex_);
    state().table.touch(id);
}

BlockInfo BlockStore::info(BlockId id) const {
    std::scoped_lock lock(mutex_);
    return state().table.info(id);
}

std::size_t BlockStore::free_slots(Tier tier) const {
    std::scoped_lock lock(mutex_);
    return state().table.free_slots(tier);
}

std::optional<BlockId> BlockStore::lru_device() const {
    std::scoped_lock lock(mutex_);
    return state().table.lru_device();
}
} // namespace vramflow
