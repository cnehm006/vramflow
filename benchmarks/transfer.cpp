// Measure one completed copy at a time. Every sample gets an independent byte check.
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;
using Micros = std::chrono::duration<double, std::micro>;

void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
#define CUDA(call) check((call), #call)

struct Options {
    int bytes = 1048576;
    int trials = 20;
    int warmup = 4;
};

int parse(std::string_view text, int minimum, int maximum) {
    int n = 0;
    const auto end = text.data() + text.size();
    auto [pos, ec] = std::from_chars(text.data(), end, n);
    if (ec != std::errc{} || pos != end || n < minimum || n > maximum)
        throw std::invalid_argument("expected an integer in [" + std::to_string(minimum)
                                    + ", " + std::to_string(maximum) + "]");
    return n;
}

Options options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view arg = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(arg));
        if (arg == "--bytes") opt.bytes = parse(argv[i+1], 1, 256 << 20);
        else if (arg == "--trials") opt.trials = parse(argv[i+1], 1, 10000);
        else if (arg == "--warmup") opt.warmup = parse(argv[i+1], 0, 1000);
        else throw std::invalid_argument("unknown option " + std::string(arg));
    }
    return opt;
}

void describe_device() {
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    int driver = 0, runtime = 0;
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    std::size_t available = 0, total = 0;
    CUDA(cudaMemGetInfo(&available, &total));
    std::cerr << "{\"gpu\":" << std::quoted(prop.name) << ",\"device\":0"
              << ",\"device_bytes\":" << total << ",\"free_bytes\":" << available
              << ",\"driver_api\":" << driver << ",\"runtime\":" << runtime
              << ",\"compute_capability\":\"" << prop.major << '.' << prop.minor << '"'
              << ",\"async_engines\":" << prop.asyncEngineCount
              << ",\"compiler\":" << std::quoted(__VERSION__) << "}\n";
}

// Each handle has a single owner, including when a subsequent allocation fails.
template <typename T, auto destroy>
struct Handle {
    T value{};
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { if (value) destroy(value); }
};

struct Route { bool pinned, async, h2d; };
constexpr std::array<Route, 8> routes{{
    {false, false, true}, {true, true, false}, {false, true, true}, {true, false, false},
    {true, false, true}, {false, true, false}, {true, true, true}, {false, false, false}
}};

struct Timings { double call, completed, event; };

class Experiment {
    const std::size_t bytes;
    std::vector<Byte> expected, pageable;
    Handle<void*, cudaFreeHost> pinned;
    Handle<void*, cudaFree> device;
    Handle<cudaStream_t, cudaStreamDestroy> stream;
    Handle<cudaEvent_t, cudaEventDestroy> start, stop;

    Timings measure(Route route, Byte* host, bool event_pass) {
        auto* dst = route.h2d ? device.value : host;
        const auto* src = route.h2d ? host : device.value;
        const auto kind = route.h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        // cudaMemcpy uses the default stream. Time async on its own stream.
        const auto queue = route.async ? stream.value : nullptr;
        const auto copy = [&] {
            if (route.async) {
                CUDA(cudaMemcpyAsync(dst, src, bytes, kind, queue));
            } else {
                CUDA(cudaMemcpy(dst, src, bytes, kind));
            }
        };
        if (event_pass) {
            CUDA(cudaEventRecord(start.value, queue));
            copy();
            CUDA(cudaEventRecord(stop.value, queue));
            CUDA(cudaEventSynchronize(stop.value));
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, start.value, stop.value));
            return {0, 0, ms * 1000.0};
        }
        // Keep event submission and event-wait overhead out of the host timings.
        const auto begin = Clock::now();
        copy();
        const auto returned = Clock::now();
        CUDA(cudaStreamSynchronize(queue));
        const auto completed = Clock::now();
        return {Micros(returned - begin).count(), Micros(completed - begin).count(), 0};
    }

public:
    explicit Experiment(std::size_t size) : bytes(size), expected(size), pageable(size) {
        CUDA(cudaMallocHost(&pinned.value, bytes));
        CUDA(cudaMalloc(&device.value, bytes));
        CUDA(cudaStreamCreateWithFlags(&stream.value, cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&start.value));
        CUDA(cudaEventCreate(&stop.value));
        // Reserve 0xff for poisoning. No valid byte can match an untouched destination.
        for (std::size_t i = 0; i < bytes; ++i)
            expected[i] = static_cast<Byte>((i * 131u + (i >> 8) + (i >> 17) + (i >> 24)) % 255);
    }

    Timings sample(Route route, int index, bool event_pass) {
        auto* host = route.pinned ? static_cast<Byte*>(pinned.value) : pageable.data();
        expected.front() = static_cast<Byte>((index * 19 + 1) % 255);
        expected[bytes / 2] = static_cast<Byte>((index * 31 + 2) % 255);
        expected.back() = static_cast<Byte>((index * 47 + 3) % 255);
        std::memcpy(host, expected.data(), bytes);
        // Poison destinations so a skipped copy cannot pass on stale contents.
        constexpr int poison = 0xff;
        CUDA(cudaMemset(device.value, poison, bytes));
        if (!route.h2d) {
            CUDA(cudaMemcpy(device.value, host, bytes, cudaMemcpyHostToDevice));
        }
        CUDA(cudaDeviceSynchronize());
        if (!route.h2d) std::memset(host, poison, bytes);

        const auto timing = measure(route, host, event_pass);
        if (route.h2d) {
            std::memset(host, poison, bytes);
            CUDA(cudaMemcpy(host, device.value, bytes, cudaMemcpyDeviceToHost));
        }
        if (std::memcmp(host, expected.data(), bytes) != 0) {
            const auto mismatch = std::mismatch(expected.begin(), expected.end(), host);
            throw std::runtime_error("round trip failed at byte " +
                                     std::to_string(mismatch.first - expected.begin()));
        }
        return timing;
    }
};

void run(Options opt) {
    describe_device();
    Experiment experiment(opt.bytes);
    std::cout << "bytes,host_memory,api,direction,trial,call_us,completion_us,event_us,verified\n"
              << std::fixed << std::setprecision(6);
    int index = 0;
    for (int round = 0; round < opt.warmup + opt.trials; ++round) {
        // Rotate which route starts each round to spread out slow clock drift.
        for (std::size_t i = 0; i < routes.size(); ++i) {
            const auto route = routes[(round + i) % routes.size()];
            // Alternate pass order. Both passes must independently round-trip.
            const bool event_first = round % 2 != 0;
            const auto first = experiment.sample(route, index++, event_first);
            const auto second = experiment.sample(route, index++, !event_first);
            const auto& timing = event_first ? second : first;
            const auto& stream = event_first ? first : second;
            if (round < opt.warmup) continue;
            std::cout << opt.bytes << ',' << (route.pinned ? "pinned" : "pageable") << ','
                      << (route.async ? "async" : "sync") << ',' << (route.h2d ? "h2d" : "d2h")
                      << ',' << round - opt.warmup + 1 << ',' << timing.call << ','
                      << timing.completed << ',' << stream.event << ",1\n";
        }
    }
    CUDA(cudaDeviceSynchronize());
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("could not write benchmark CSV");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "vramflow-transfer [--bytes 1..268435456] [--warmup 0..1000] [--trials 1..10000]\n"
                     "Defaults: 1048576 bytes, 4 warmups, 20 measured trials per route on device 0.\n";
        return 0;
    }
    try {
        run(options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "vramflow-transfer: " << error.what() << '\n';
        return 1;
    }
}
