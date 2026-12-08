// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#ifndef ANCHOR_FEEDBACK_DEPLOYMENT_HPP
#define ANCHOR_FEEDBACK_DEPLOYMENT_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <utility>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <TRTInference/CanonicalEncoderPolicy.h>

// The feedback switch belongs to inference, not the checkpoint's training
// curriculum. Legacy configs have no deployment_contract and take their old
// observation path without a new default or tensor appended.
namespace anchor::feedback {
inline constexpr const char* kContract = "anchor_feedback_v1";
inline constexpr const char* kSparseObservation = "anchor_feedback_sparse_v1";
inline constexpr const char* kSourceObservation = "anchor_feedback_error_source";
inline constexpr std::size_t kSparseDimension = 324;
inline constexpr std::size_t kDecoderDimension = 1319;
// Deployment is built with -ffast-math; std::isfinite may be folded to true.
// Inspect IEEE-754 exponent bits so nonfinite input still fails closed.
inline bool HasBatchOneTensorShape(const std::vector<std::int64_t>& shape, std::int64_t width) {
  return shape.size() == 2 && (shape[0] == 1 || shape[0] == -1) && shape[1] == width;
}
inline bool IsFiniteFloat(float value) {
  const volatile std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
}
template <class Values>
inline bool AllFiniteFP32(const Values& values) {
  return std::all_of(values.begin(), values.end(), [](auto value) {
    return IsFiniteFloat(static_cast<float>(value));
  });
}
inline bool IsFiniteScalar(double value) {
  const volatile std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}
enum class ErrorSource { kReconstructed, kReference };
enum class SparseInputAction { kGatherReferenceOrExplicitHold, kNeutralUnusedReference, kRejectMissingReference };
using EncoderBackend = anchor::trt::FeedbackEncoderBackend;

inline EncoderBackend ResolveEncoderBackend(const std::string& contract,
                                            const std::string& yaml_backend,
                                            const std::string& cli_backend) {
  if (contract.empty()) {
    if (!yaml_backend.empty() || !cli_backend.empty())
      throw std::invalid_argument("feedback encoder backend is unsupported by legacy deployment models");
    return EncoderBackend::kTensorRT;
  }
  if (contract != kContract)
    throw std::invalid_argument("Unsupported feedback deployment_contract: " + contract);
  // Preserve the previously accepted recipe for existing native feedback YAMLs.
  const auto selected = !cli_backend.empty() ? cli_backend : yaml_backend;
  if (selected.empty()) return EncoderBackend::kCanonical;
  return anchor::trt::ParseFeedbackEncoderBackend(selected);
}
inline bool NeedsCanonicalEncoder(bool local_encoder, EncoderBackend backend) {
  return local_encoder && backend == EncoderBackend::kCanonical;
}

inline SparseInputAction SelectSparseInputAction(ErrorSource source, bool local_encoder,
                                                 bool complete_reference) {
  if (local_encoder || complete_reference) return SparseInputAction::kGatherReferenceOrExplicitHold;
  return source == ErrorSource::kReference ? SparseInputAction::kRejectMissingReference
                                          : SparseInputAction::kNeutralUnusedReference;
}

inline void ValidateModelFingerprint(const std::string& role,
                                     const std::string& expected_sha,
                                     const std::string& actual_sha) {
  if (expected_sha.size() != 64 || expected_sha != actual_sha) {
    throw std::invalid_argument("Feedback " + role + " ONNX file SHA256 does not match deployment_manifest");
  }
}

inline bool IsLowercaseSHA256(const std::string& sha) {
  return sha.size() == 64 && std::all_of(sha.begin(), sha.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

// The canonical encoder is opt-in. Legacy and pure external-token paths do
// not inspect an unused target dependency or acquire a new runtime requirement.
inline void ValidateEncoderLibraryConfig(bool local_feedback_encoder,
                                          const std::string& library_path,
                                          const std::string& library_sha,
                                          const std::string& library_version) {
  if (!local_feedback_encoder) return;
  if (library_path.empty() || !std::filesystem::path(library_path).is_absolute()) {
    throw std::invalid_argument("feedback_encoder_cublaslt_library must be an absolute target library path");
  }
  if (!IsLowercaseSHA256(library_sha)) {
    throw std::invalid_argument("feedback_encoder_cublaslt_sha256 must be a lowercase SHA256 fingerprint");
  }
  if (library_version != "12.8.3") {
    throw std::invalid_argument("feedback_encoder_cublaslt_version must be 12.8.3");
  }
  std::error_code error;
  if (!std::filesystem::is_regular_file(library_path, error) || error) {
    throw std::invalid_argument("Cannot read feedback_encoder_cublaslt_library regular file: " + library_path);
  }
}

// These fields come from the exact buffer passed to deserializeCudaEngine,
// not a separate candidate build or a later re-read of the cache file. The
// hash header is the cache identity; it is not the payload fingerprint.
inline void ValidateEngineCacheProvenance(const std::string& role,
                                          const std::string& path,
                                          const std::string& file_sha,
                                          const std::string& payload_sha,
                                          const std::string& hash_header) {
  if (path.empty() || !IsLowercaseSHA256(file_sha) ||
      !IsLowercaseSHA256(payload_sha) || !IsLowercaseSHA256(hash_header)) {
    throw std::runtime_error("Feedback " + role + " actual engine cache provenance is incomplete");
  }
}

inline std::string ResolveReferenceFKModel(bool feedback_enabled,
                                           const std::string& configured_model,
                                           const std::string& config_path) {
  if (!feedback_enabled) return "g1/g1_29dof.xml";
  if (configured_model.empty()) {
    throw std::invalid_argument("Feedback deployment requires reference_fk_model bound to the frozen checkpoint geometry");
  }
  const std::filesystem::path path(configured_model);
  return (path.is_absolute() ? path : std::filesystem::path(config_path).parent_path() / path)
      .lexically_normal().string();
}
inline void ValidateReferenceFKFingerprint(const std::string& expected_sha,
                                           const std::string& actual_sha) {
  if (expected_sha.size() != 64 || expected_sha != actual_sha) {
    throw std::invalid_argument("Feedback reference_fk_model XML SHA256 does not match configuration");
  }
}

inline double ValidateActionClipValue(double value) {
  if (!IsFiniteScalar(value) || value <= 0.0 || value != 20.0) {
    throw std::invalid_argument("Feedback action_clip_value must match frozen training value20.0");
  }
  return value;
}
inline float ProcessPolicyAction(float value, bool feedback_enabled, double clip_value) {
  if (!feedback_enabled) return value;
  ValidateActionClipValue(clip_value);
  if (!IsFiniteFloat(value)) throw std::invalid_argument("Feedback raw action is nonfinite before clipping");
  return std::clamp(value, -static_cast<float>(clip_value), static_cast<float>(clip_value));
}

inline ErrorSource ParseErrorSource(const std::string& value) {
  if (value == "reference") return ErrorSource::kReference;
  if (value == "reconstructed") return ErrorSource::kReconstructed;
  throw std::invalid_argument("error_source must be reference or reconstructed, got '" + value + "'");
}
inline const char* ErrorSourceName(ErrorSource value) {
  return value == ErrorSource::kReference ? "reference" : "reconstructed";
}
inline double SourceBit(ErrorSource value) {
  return value == ErrorSource::kReference ? 1.0 : 0.0;
}
inline ErrorSource ResolveErrorSource(const std::string& contract,
                                     const std::string& yaml_source,
                                     const std::string& cli_source) {
  if (contract.empty()) {
    if (!yaml_source.empty() || !cli_source.empty()) {
      throw std::invalid_argument("--error-source/error_source is unsupported by legacy deployment models");
    }
    return ErrorSource::kReconstructed;  // Unused by the legacy path.
  }
  if (contract != kContract)
    throw std::invalid_argument("Unsupported deployment_contract: " + contract);
  if (!yaml_source.empty()) ParseErrorSource(yaml_source);
  const auto& selected = cli_source.empty() ? yaml_source : cli_source;
  if (selected.empty()) throw std::invalid_argument("Feedback deployment requires explicit error_source in YAML or --error-source");
  return ParseErrorSource(selected);
}

inline void ValidateObservationLayout(const std::vector<std::string>& decoder,
                                      const std::vector<std::string>& encoder,
                                      std::size_t token_dimension,
                                      const std::string& contract = kContract) {
  if (contract != kContract)
    throw std::invalid_argument("Unsupported feedback layout contract: " + contract);
  std::vector<std::string> expected_decoder = {
      "token_state", kSparseObservation, "his_base_angular_velocity_10frame_step1",
      "his_body_joint_positions_10frame_step1", "his_body_joint_velocities_10frame_step1",
      "his_last_actions_10frame_step1", "his_gravity_dir_10frame_step1", kSourceObservation};
  const std::vector<std::string> expected_encoder = {"encoder_mode", kSparseObservation};
  if (decoder != expected_decoder || encoder != expected_encoder || token_dimension != 64) {
    throw std::invalid_argument("Feedback layout must exactly match its version: token64,sparse324,raw_proprio930,source1; encoder selector3,sparse324");
  }
}

inline void ValidateLegacyObservationLayout(const std::vector<std::string>& decoder,
                                             const std::vector<std::string>& encoder,
                                             std::size_t token_dimension) {
  const std::vector<std::string> expected = {"token_state", "his_base_angular_velocity_10frame_step1",
      "his_body_joint_positions_10frame_step1", "his_body_joint_velocities_10frame_step1",
      "his_last_actions_10frame_step1", "his_gravity_dir_10frame_step1"};
  if (decoder != expected || encoder != std::vector<std::string>{"encoder_mode", "sparse_observation_v1"}
      || token_dimension != 64)
    throw std::invalid_argument("Unsupported legacy observation layout: expected token64,raw_proprio930; encoder selector3,sparse324");
}

inline std::size_t DecoderDimension(const std::string& contract) {
  if (contract == kContract) return kDecoderDimension;
  throw std::invalid_argument("Unsupported feedback decoder contract: " + contract);
}
struct GraphIdentity {
  std::string contract, checkpoint_sha, role, error_source;
};
inline void ValidateGraphIdentity(const GraphIdentity& graph, const std::string& contract,
                                 const std::string& checkpoint_sha, const std::string& role) {
  DecoderDimension(contract);
  if (graph.contract != contract || graph.checkpoint_sha != checkpoint_sha ||
      graph.role != role || graph.error_source != "reference=1,reconstructed=0")
    throw std::invalid_argument("Graph/manifest provenance or feedback source contract mismatch");
}

// Identity rotations avoid a singular rot6d basis even though reconstructed
// mode does not consume the reference fields. Layout is term-major:
// position60,position_error48,pelvis_rotation24,endpoint_rotation96,rotation_error96.
inline std::array<double, kSparseDimension> NeutralSparseObservation() {
  std::array<double, kSparseDimension> result{};
  for (const auto block : {std::pair<std::size_t, std::size_t>{108, 24}, {132, 96}, {228, 96}}) {
    for (std::size_t i = block.first; i < block.first + block.second; i += 6) {
      result[i] = result[i + 4] = 1.0;
    }
  }
  return result;
}

// Cache both success and failure. One control tick must never advance sparse
// startup/exit blend state twice just because encoder and decoder request it.
class SparseTickCache {
 public:
  void BeginTick() { attempted_ = false; success_ = false; }
  template <class Gather>
  bool CopyTo(std::vector<double>& target, std::size_t offset, Gather gather) {
    if (offset > target.size() || target.size() - offset < kSparseDimension) return false;
    if (!attempted_) {
      attempted_ = true;
      std::vector<double> values(kSparseDimension, 0.0);
      success_ = gather(values) && values.size() == kSparseDimension &&
          std::all_of(values.begin(), values.end(), [](double value) { return IsFiniteScalar(value); });
      if (success_) std::copy(values.begin(), values.end(), values_.begin());
    }
    if (!success_) return false;
    std::copy(values_.begin(), values_.end(), target.begin() + offset);
    return true;
  }
 private:
  bool attempted_ = false;
  bool success_ = false;
  std::array<double, kSparseDimension> values_{};
};
}  // namespace anchor::feedback
#endif
