// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include "CanonicalEncoderPolicy.h"
#ifndef ANCHOR_HAS_CANONICAL_ENCODER
#define ANCHOR_HAS_CANONICAL_ENCODER 0
#endif
#ifndef ANCHOR_CANONICAL_BUILD_ID
#define ANCHOR_CANONICAL_BUILD_ID "unsupported_no_cuda_or_trt_v3"
#endif
#if ANCHOR_HAS_CANONICAL_ENCODER
namespace anchor::trt {
std::shared_ptr<void> LoadCanonicalEncoderDependency(const CanonicalEncoderRuntime&);
void RegisterCanonicalEncoderPluginImpl();
int CanonicalEncoderCPUUnitTestsImpl(const CanonicalEncoderRuntime&);
}
#endif
namespace anchor::trt {
bool CanonicalEncoderSupported() noexcept { return ANCHOR_HAS_CANONICAL_ENCODER != 0; }
const char* CanonicalEncoderBuildIdentity() noexcept { return ANCHOR_CANONICAL_BUILD_ID; }
std::shared_ptr<void> HoldCanonicalEncoderDependency(const CanonicalEncoderRuntime& runtime) {
  ValidateCanonicalEncoderRuntime(runtime);
#if ANCHOR_HAS_CANONICAL_ENCODER
  return LoadCanonicalEncoderDependency(runtime);
#else
  throw std::runtime_error("Feedback canonical encoder requires TensorRT10+, CUDA compiler and CuBLASLt headers; legacy models remain supported");
#endif
}
void RegisterCanonicalEncoderPlugin() {
#if ANCHOR_HAS_CANONICAL_ENCODER
  RegisterCanonicalEncoderPluginImpl();
#else
  throw std::runtime_error("Feedback canonical encoder plugin is unavailable in this build");
#endif
}
int CanonicalEncoderCPUUnitTests(const CanonicalEncoderRuntime& runtime) {
#if ANCHOR_HAS_CANONICAL_ENCODER
  return CanonicalEncoderCPUUnitTestsImpl(runtime);
#else
  (void)runtime; return -1;
#endif
}
}
