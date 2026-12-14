// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// Target-specific dependency contract for the new feedback encoder only.
// This header has no CUDA/TensorRT dependency: legacy runtime-only builds remain supported.
#include <array>
#include <cstdint>
#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace anchor::trt {
inline constexpr char kCanonicalEncoderPolicy[] = "full_mlp_cublaslt_fp32_v1";
inline constexpr char kCanonicalEncoderCachePrefix[] = "feedback_canonical_mlp_fp32_opt0_v1_";
inline constexpr char kTensorRTEncoderPolicy[] = "onnx_tensorrt_fp32_tf32off_default_opt_v1";
inline constexpr char kTensorRTEncoderCachePrefix[] = "feedback_tensorrt_fp32_tf32off_defaultopt_v1_";
enum class FeedbackEncoderBackend { kTensorRT, kCanonical };
inline FeedbackEncoderBackend ParseFeedbackEncoderBackend(const std::string& value) {
  if (value == "tensorrt") return FeedbackEncoderBackend::kTensorRT;
  if (value == "canonical") return FeedbackEncoderBackend::kCanonical;
  throw std::invalid_argument("feedback_encoder_backend must be tensorrt or canonical, got '" + value + "'");
}
inline const char* FeedbackEncoderBackendName(FeedbackEncoderBackend backend) {
  return backend == FeedbackEncoderBackend::kCanonical ? "canonical" : "tensorrt";
}
struct CanonicalEncoderRuntime {
  std::string library_path;
  std::string library_sha256;
  std::string library_version;
};
inline void ValidateCanonicalEncoderRuntime(const CanonicalEncoderRuntime& runtime) {
  if (runtime.library_path.empty() || !std::filesystem::path(runtime.library_path).is_absolute())
    throw std::invalid_argument("Feedback canonical encoder requires an absolute CuBLASLt library path");
  if (runtime.library_sha256.size() != 64 || !std::all_of(runtime.library_sha256.begin(), runtime.library_sha256.end(),
      [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }))
    throw std::invalid_argument("Feedback canonical encoder requires a lowercase SHA256 fingerprint");
  if (runtime.library_version != "12.8.3")
    throw std::invalid_argument("Feedback canonical encoder requires CuBLASLt version12.8.3");
}
inline CanonicalEncoderRuntime ResolveCanonicalEncoderRuntime(std::string path, std::string sha,
    std::string version, const std::string& config_path) {
  (void)config_path;  // Target helper resolves the library before writing YAML; no loader-path guessing.
  CanonicalEncoderRuntime runtime{std::move(path), std::move(sha), std::move(version)};
  ValidateCanonicalEncoderRuntime(runtime);
  return runtime;
}
inline std::string CanonicalDependencyKey(const CanonicalEncoderRuntime& runtime) {
  ValidateCanonicalEncoderRuntime(runtime);
  // Separate keys must never reuse a previously loaded dependency with different bytes.
  return runtime.library_path + "\n" + runtime.library_sha256;
}
inline void ValidateCanonicalLearnedShapes(const std::vector<std::vector<int64_t>>& shapes) {
  const std::vector<std::vector<int64_t>> expected={{2048,324},{2048},{1024,2048},{1024},
      {512,1024},{512},{512,512},{512},{64,512},{64}};
  if (shapes != expected) throw std::invalid_argument("Feedback canonical encoder learned tensor shapes differ");
}
bool CanonicalEncoderSupported() noexcept;
const char* CanonicalEncoderBuildIdentity() noexcept;
// Pure CPU dependency validation (SHA, dladdr, runtime properties). No CUDA handle is created.
// Keep this token alive until runtime contexts are destroyed to avoid repeated cold hashing.
std::shared_ptr<void> HoldCanonicalEncoderDependency(const CanonicalEncoderRuntime& runtime);
void RegisterCanonicalEncoderPlugin();
int CanonicalEncoderCPUUnitTests(const CanonicalEncoderRuntime& runtime);
}  // namespace anchor::trt
