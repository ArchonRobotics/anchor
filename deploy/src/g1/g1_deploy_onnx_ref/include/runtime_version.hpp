// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
#include <NvInferRuntime.h>
#include <stdexcept>
#include <string>

// Validate the loaded library, not only the headers selected by CMake.
inline int ValidateTensorRTRuntime() {
#if defined(__aarch64__)
    constexpr bool minor_supported = NV_TENSORRT_MINOR == 3 || NV_TENSORRT_MINOR == 7;
    constexpr const char* required_version = "10.3 or 10.7";
#else
    constexpr bool minor_supported = NV_TENSORRT_MINOR == 3 || NV_TENSORRT_MINOR == 13;
    constexpr const char* required_version = "10.3 or 10.13";
#endif
    const int runtime = getInferLibVersion();
    if (NV_TENSORRT_MAJOR != 10 || !minor_supported || runtime != NV_TENSORRT_VERSION) {
        throw std::runtime_error("TensorRT header/runtime mismatch: compiled=" +
            std::to_string(NV_TENSORRT_VERSION) + " loaded=" + std::to_string(runtime) +
            "; this platform requires TensorRT " + required_version);
    }
    return runtime;
}
