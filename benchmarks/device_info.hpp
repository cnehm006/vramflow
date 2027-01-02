#pragma once

#include <cuda_runtime_api.h>

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace benchmark {
inline void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}

// Keep stdout machine-readable. Both benchmark drivers parse this line from stderr.
inline void describe_device() {
    check(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    int driver = 0, runtime = 0;
    check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    std::size_t available = 0, total = 0;
    check(cudaMemGetInfo(&available, &total), "cudaMemGetInfo");
    std::cerr << "{\"gpu\":" << std::quoted(prop.name) << ",\"device\":0"
              << ",\"device_bytes\":" << total << ",\"free_bytes\":" << available
              << ",\"driver_api\":" << driver << ",\"runtime\":" << runtime
              << ",\"compute_capability\":\"" << prop.major << '.' << prop.minor << '"'
              << ",\"async_engines\":" << prop.asyncEngineCount
              << ",\"compiler\":" << std::quoted(__VERSION__) << "}\n";
}

} // namespace benchmark
