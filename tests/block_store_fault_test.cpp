// Link the real store against these CUDA entry points without a driver or GPU.
#include "vramflow/block_store.hpp"

#include <array>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

struct CUstream_st { int drains = 0; };
struct CUevent_st {};

namespace {
struct Runtime {
    int device = 0, fail_set_to = -1;
    bool fail_get = false, fail_record = false;
    bool fail_drain = false, fail_free = false;
    std::byte host{}, gpu{};
    CUstream_st streams[2];
    CUevent_st event;
    int created = 0, enqueued = 0, destroyed = 0, events_destroyed = 0;
    int host_frees = 0, device_frees = 0;
    bool early_free = false;

    bool drained() const { return streams[0].drains && streams[1].drains; }
    void check_cleanup() const {
        if (early_free || !drained() || destroyed != 2 || events_destroyed != 1 ||
            host_frees != 1 || device_frees != 1)
            throw std::runtime_error("expected both drains before releasing each resource once");
    }
} runtime;
} // namespace

// Each test owns one store with one byte per tier and one completion event.
extern "C" {
const char* cudaGetErrorString(cudaError_t status) {
    return status == cudaErrorInvalidValue ? "injected free error" : "injected execution error";
}
cudaError_t cudaGetDevice(int* device) {
    if (runtime.fail_get) return cudaErrorLaunchFailure;
    *device = runtime.device;
    return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) {
    if (device == runtime.fail_set_to) return cudaErrorLaunchFailure;
    runtime.device = device;
    return cudaSuccess;
}
cudaError_t cudaMallocHost(void** p, size_t) { *p = &runtime.host; return cudaSuccess; }
cudaError_t cudaMalloc(void** p, size_t) { *p = &runtime.gpu; return cudaSuccess; }
cudaError_t cudaFreeHost(void*) {
    runtime.early_free |= !runtime.drained();
    ++runtime.host_frees;
    return runtime.fail_free ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t cudaFree(void*) {
    runtime.early_free |= !runtime.drained();
    ++runtime.device_frees;
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned) {
    if (runtime.created == 2) return cudaErrorMemoryAllocation;
    *stream = &runtime.streams[runtime.created++];
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    ++stream->drains;
    return runtime.fail_drain ? cudaErrorLaunchFailure : cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t) { ++runtime.destroyed; return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned) {
    *event = &runtime.event;
    return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) {
    return runtime.fail_record ? cudaErrorLaunchFailure : cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t) { ++runtime.events_destroyed; return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) {
    ++runtime.enqueued;
    return cudaSuccess;
}
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaErrorNotSupported; }
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes*, const void*) { return cudaErrorNotSupported; }
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*) { return cudaErrorNotSupported; }
}

namespace {
using namespace vramflow;
constexpr std::array payload{std::byte{42}};

template<class F>
void fails(F action, std::string_view expected,
           std::source_location where = std::source_location::current()) {
    try {
        action();
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected an error at line " + std::to_string(where.line()));
}

void selection_failure(bool closing) {
    runtime = {};
    BlockStore store(1, 1, 1);
    const auto ticket = store.submit(store.put(Tier::host, payload));
    if (closing) {
        runtime.device = 1;
        runtime.fail_set_to = 0;
        fails([&] { store.close(); }, "injected execution error");
        runtime.fail_set_to = -1;
    } else {
        runtime.fail_get = true;
        fails([&] { store.wait(ticket); }, "injected execution error");
        runtime.fail_get = false;
    }
    fails([&] { (void)store.info(ticket.id); }, "close");
    store.close();
    store.close();
    if (closing && runtime.device != 1) throw std::runtime_error("caller device changed");
    runtime.check_cleanup();
}

void restore_failure(bool closing) {
    runtime = {};
    BlockStore store(1, 1, 1);
    const auto ticket = store.submit(store.put(Tier::host, payload));
    // Selecting the pool's device succeeds. Only the switch back fails.
    runtime.device = runtime.fail_set_to = 1;
    if (closing) {
        fails([&] { store.close(); }, "injected execution error");
    } else {
        fails([&] { store.wait(ticket); }, "injected execution error");
        fails([&] { (void)store.info(ticket.id); }, "close");
    }
    store.close();
    runtime.check_cleanup();
}

void record_failure() {
    runtime = {};
    BlockStore store(1, 1, 1);
    const auto id = store.put(Tier::host, payload);
    runtime.fail_record = true;
    fails([&] { store.submit(id); }, "injected execution error");
    if (runtime.enqueued != 1) throw std::runtime_error("missing pending copy");
    fails([&] { (void)store.info(id); }, "close");
    store.close();
    runtime.check_cleanup();
}

void cleanup_failure(bool fail_drain) {
    runtime = {};
    BlockStore store(1, 1, 1);
    store.submit(store.put(Tier::host, payload));
    runtime.fail_drain = fail_drain;
    runtime.fail_free = true;
    fails([&] { store.close(); }, fail_drain ? "injected execution error" : "injected free error");
    store.close();
    runtime.check_cleanup();
}

void destructor_failure() {
    runtime = {};
    {
        BlockStore store(1, 1, 1);
        store.submit(store.put(Tier::host, payload));
        runtime.fail_get = runtime.fail_free = true;
    }
    runtime.check_cleanup();
}
} // namespace

int main() {
    try {
        selection_failure(false);
        selection_failure(true);
        restore_failure(false);
        restore_failure(true);
        record_failure();
        cleanup_failure(false);
        cleanup_failure(true);
        destructor_failure();
    } catch (const std::exception& e) {
        std::cerr << "block store fault test failed: " << e.what() << '\n';
        return 1;
    }
}
