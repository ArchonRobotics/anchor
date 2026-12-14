// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include <gtest/gtest.h>
#include "feedback_deployment.hpp"
#include "observation_config.hpp"
#include <filesystem>
#include <fstream>
#include <limits>

TEST(FeedbackDeployment, ExplicitSourceAndLegacyCompatibility) {
  using namespace anchor::feedback;
  EXPECT_DOUBLE_EQ(SourceBit(ResolveErrorSource(kContract, "reference", "")), 1.0);
  EXPECT_DOUBLE_EQ(SourceBit(ResolveErrorSource(kContract, "reference", "reconstructed")), 0.0);
  EXPECT_THROW(ResolveErrorSource(kContract, "", ""), std::invalid_argument);
  EXPECT_THROW(ResolveErrorSource("", "", "reference"), std::invalid_argument);
  EXPECT_THROW(ResolveErrorSource("", "reference", ""), std::invalid_argument);
  EXPECT_THROW(ResolveErrorSource("unknown", "reference", ""), std::invalid_argument);
  EXPECT_THROW(ParseErrorSource("gt"), std::invalid_argument);
  EXPECT_NO_THROW(ResolveErrorSource("", "", ""));
}

TEST(FeedbackDeployment, EncoderBackendPreservesOldFeedbackDefaultAndAllowsCliOverride) {
  using namespace anchor::feedback;
  EXPECT_EQ(ResolveEncoderBackend(kContract, "", ""), EncoderBackend::kCanonical);
  EXPECT_EQ(ResolveEncoderBackend(kContract, "tensorrt", ""), EncoderBackend::kTensorRT);
  EXPECT_EQ(ResolveEncoderBackend(kContract, "canonical", "tensorrt"), EncoderBackend::kTensorRT);
  EXPECT_EQ(ResolveEncoderBackend(kContract, "tensorrt", "canonical"), EncoderBackend::kCanonical);
  EXPECT_NO_THROW(ResolveEncoderBackend("", "", ""));
  EXPECT_THROW(ResolveEncoderBackend("", "tensorrt", ""), std::invalid_argument);
  EXPECT_THROW(ResolveEncoderBackend("", "", "canonical"), std::invalid_argument);
  EXPECT_THROW(ResolveEncoderBackend("unknown", "tensorrt", ""), std::invalid_argument);
  EXPECT_THROW(ResolveEncoderBackend(kContract, "FP32", ""), std::invalid_argument);
  EXPECT_THROW(anchor::trt::ParseFeedbackEncoderBackend(""), std::invalid_argument);
}

TEST(FeedbackDeployment, OnlyLocalCanonicalBackendRequiresAnExplicitMathLibrary) {
  using namespace anchor::feedback;
  EXPECT_TRUE(NeedsCanonicalEncoder(true, EncoderBackend::kCanonical));
  EXPECT_FALSE(NeedsCanonicalEncoder(false, EncoderBackend::kCanonical));
  EXPECT_FALSE(NeedsCanonicalEncoder(true, EncoderBackend::kTensorRT));
  EXPECT_NO_THROW(ValidateEncoderLibraryConfig(
      NeedsCanonicalEncoder(true, EncoderBackend::kTensorRT), "missing.so", "invalid", "12.8.4"));
  EXPECT_THROW(ValidateEncoderLibraryConfig(
      NeedsCanonicalEncoder(true, EncoderBackend::kCanonical), "", "", ""), std::invalid_argument);
}

TEST(FeedbackDeployment, TensorRTBackendSelectionWorksWhenCanonicalPluginIsNotBuilt) {
  using namespace anchor::feedback;
  const auto backend = ResolveEncoderBackend(kContract, "tensorrt", "");
  EXPECT_FALSE(NeedsCanonicalEncoder(true, backend));
  EXPECT_NO_THROW(ValidateEncoderLibraryConfig(NeedsCanonicalEncoder(true, backend), "", "", ""));
  if (!anchor::trt::CanonicalEncoderSupported()) {
    EXPECT_THROW(anchor::trt::RegisterCanonicalEncoderPlugin(), std::runtime_error);
    // The disabled stub is linked without CUDA/plugin objects in CPU checks.
    EXPECT_EQ(backend, EncoderBackend::kTensorRT);
  }
}

TEST(FeedbackDeployment, LayoutRejectsSwappedProprioAndLegacyAlias) {
  using namespace anchor::feedback;
  std::vector<std::string> decoder = {"token_state", kSparseObservation,
      "his_base_angular_velocity_10frame_step1", "his_body_joint_positions_10frame_step1",
      "his_body_joint_velocities_10frame_step1", "his_last_actions_10frame_step1",
      "his_gravity_dir_10frame_step1", kSourceObservation};
  const std::vector<std::string> encoder = {"encoder_mode", kSparseObservation};
  EXPECT_NO_THROW(ValidateObservationLayout(decoder, encoder, 64));
  std::swap(decoder[3], decoder[4]);
  EXPECT_THROW(ValidateObservationLayout(decoder, encoder, 64), std::invalid_argument);
  std::swap(decoder[3], decoder[4]);
  decoder[1] = "sparse_observation_v1";
  EXPECT_THROW(ValidateObservationLayout(decoder, encoder, 64), std::invalid_argument);
}

TEST(FeedbackDeployment, PureTokensNeverUseUnrelatedStandingReference) {
  using namespace anchor::feedback;
  EXPECT_EQ(SelectSparseInputAction(ErrorSource::kReference, false, false),
            SparseInputAction::kRejectMissingReference);
  EXPECT_EQ(SelectSparseInputAction(ErrorSource::kReconstructed, false, false),
            SparseInputAction::kNeutralUnusedReference);
  EXPECT_EQ(SelectSparseInputAction(ErrorSource::kReference, false, true),
            SparseInputAction::kGatherReferenceOrExplicitHold);
  EXPECT_EQ(SelectSparseInputAction(ErrorSource::kReference, true, false),
            SparseInputAction::kGatherReferenceOrExplicitHold);
}

TEST(FeedbackDeployment, SparseCacheAdvancesStateOnlyOncePerControlTick) {
  using namespace anchor::feedback;
  SparseTickCache cache;
  std::vector<double> encoder(327), decoder(1319);
  int advances = 0;
  auto gather = [&advances](std::vector<double>& values) {
    ++advances;
    std::fill(values.begin(), values.end(), static_cast<double>(advances));
    return true;
  };
  cache.BeginTick();
  ASSERT_TRUE(cache.CopyTo(encoder, 3, gather));
  ASSERT_TRUE(cache.CopyTo(decoder, 64, gather));
  EXPECT_EQ(advances, 1);
  EXPECT_TRUE(std::equal(encoder.begin()+3, encoder.end(), decoder.begin()+64));
  cache.BeginTick();
  ASSERT_TRUE(cache.CopyTo(decoder, 64, gather));
  EXPECT_EQ(advances, 2);
  EXPECT_DOUBLE_EQ(decoder[64], 2.0);
}

TEST(FeedbackDeployment, SparseCacheFailureAndNonfiniteNeverRetriesWithinTick) {
  using namespace anchor::feedback;
  SparseTickCache cache;
  std::vector<double> out(324, -1.0);
  int calls = 0;
  auto bad = [&calls](std::vector<double>& values) {
    ++calls;
    values[2] = std::numeric_limits<double>::quiet_NaN();
    return true;
  };
  cache.BeginTick();
  EXPECT_FALSE(cache.CopyTo(out, 0, bad));
  EXPECT_FALSE(cache.CopyTo(out, 0, bad));
  EXPECT_EQ(calls, 1);
  EXPECT_DOUBLE_EQ(out[0], -1.0);
  EXPECT_FALSE(cache.CopyTo(out, 1, bad));
}

TEST(FeedbackDeployment, NeutralSparseHasFiniteIdentityRotations) {
  const auto values = anchor::feedback::NeutralSparseObservation();
  EXPECT_EQ(values.size(), 324u);
  EXPECT_TRUE(std::all_of(values.begin(), values.end(), [](double x) {return std::isfinite(x);}));
  for (std::size_t i = 0; i < 108; ++i) EXPECT_DOUBLE_EQ(values[i], 0.0);
  for (std::size_t i = 108; i < 324; i += 6) {
    EXPECT_DOUBLE_EQ(values[i], 1.0);
    EXPECT_DOUBLE_EQ(values[i+4], 1.0);
    EXPECT_DOUBLE_EQ(values[i+1]+values[i+2]+values[i+3]+values[i+5], 0.0);
  }
}

TEST(FeedbackDeployment, OptionalTopLevelConfigLeavesLegacyEmpty) {
  auto path = std::filesystem::temp_directory_path() / "anchor_feedback_config_unit_test.yaml";
  {
    std::ofstream file(path);
    file << "deployment_contract: anchor_feedback_v1\nerror_source: reference\n"
            "deployment_manifest: feedback_contract.json\nreference_fk_model: canonical.xml\n"
            "reference_fk_model_sha256: expected_hash\n"
            "feedback_encoder_backend: tensorrt\n"
            "feedback_encoder_cublaslt_library: /target/lib/libcublasLt.so.12\n"
            "feedback_encoder_cublaslt_sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
            "feedback_encoder_cublaslt_version: 12.8.3\nobservations:\n"
            "  - name: his_gravity_dir_10frame_step1\n    enabled: true\n";
  }
  const auto feedback = ObservationConfigParser::ParseFullConfig(path.string());
  EXPECT_EQ(feedback.deployment_contract, anchor::feedback::kContract);
  EXPECT_EQ(feedback.error_source, "reference");
  EXPECT_EQ(feedback.deployment_manifest, "feedback_contract.json");
  EXPECT_EQ(feedback.reference_fk_model, "canonical.xml");
  EXPECT_EQ(feedback.reference_fk_model_sha256, "expected_hash");
  EXPECT_EQ(feedback.feedback_encoder_backend, "tensorrt");
  EXPECT_EQ(feedback.feedback_encoder_cublaslt_library, "/target/lib/libcublasLt.so.12");
  EXPECT_EQ(feedback.feedback_encoder_cublaslt_sha256, std::string(64, 'a'));
  EXPECT_EQ(feedback.feedback_encoder_cublaslt_version, "12.8.3");
  {
    std::ofstream file(path);
    file << "observations:\n  - name: his_gravity_dir_10frame_step1\n    enabled: true\n";
  }
  const auto legacy = ObservationConfigParser::ParseFullConfig(path.string());
  EXPECT_TRUE(legacy.deployment_contract.empty());
  EXPECT_TRUE(legacy.error_source.empty());
  EXPECT_TRUE(legacy.deployment_manifest.empty());
  EXPECT_TRUE(legacy.reference_fk_model.empty());
  EXPECT_TRUE(legacy.reference_fk_model_sha256.empty());
  EXPECT_TRUE(legacy.feedback_encoder_backend.empty());
  EXPECT_TRUE(legacy.feedback_encoder_cublaslt_library.empty());
  EXPECT_TRUE(legacy.feedback_encoder_cublaslt_sha256.empty());
  EXPECT_TRUE(legacy.feedback_encoder_cublaslt_version.empty());
  EXPECT_EQ(legacy.observations.size(), 1u);
  std::filesystem::remove(path);
}

TEST(FeedbackDeployment, DynamicBatchPreservesOnlyFixedFeatureWidth) {
  using namespace anchor::feedback;
  EXPECT_TRUE(HasBatchOneTensorShape({1,1319}, 1319));
  EXPECT_TRUE(HasBatchOneTensorShape({-1,1319}, 1319));
  EXPECT_FALSE(HasBatchOneTensorShape({-1,-1}, 1319));
  EXPECT_FALSE(HasBatchOneTensorShape({2,1319}, 1319));
  EXPECT_FALSE(HasBatchOneTensorShape({1,994}, 1319));
}

TEST(FeedbackDeployment, ManifestFingerprintRejectsStaleGraphWithSameMetadata) {
  using namespace anchor::feedback;
  const std::string sha(64, 'a');
  EXPECT_NO_THROW(ValidateModelFingerprint("decoder", sha, sha));
  EXPECT_THROW(ValidateModelFingerprint("decoder", sha, std::string(64,'b')), std::invalid_argument);
  EXPECT_THROW(ValidateModelFingerprint("decoder", "", sha), std::invalid_argument);
}

TEST(FeedbackDeployment, FP32GuardRejectsNaNInfAndFiniteDoubleOverflowBeforeAction) {
  using namespace anchor::feedback;
  EXPECT_TRUE(AllFiniteFP32(std::vector<float>{0.0f,1.0f,-1.0f}));
  EXPECT_FALSE(AllFiniteFP32(std::vector<float>{std::numeric_limits<float>::quiet_NaN()}));
  EXPECT_FALSE(AllFiniteFP32(std::vector<float>{std::numeric_limits<float>::infinity()}));
  EXPECT_FALSE(AllFiniteFP32(std::vector<float>{-std::numeric_limits<float>::infinity()}));
  EXPECT_TRUE(IsFiniteScalar(std::numeric_limits<double>::max()));
  EXPECT_FALSE(AllFiniteFP32(std::vector<double>{std::numeric_limits<double>::max()}));
  std::array<float,29> action{};
  action[28]=std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(AllFiniteFP32(action));
  std::array<double,29> target{};
  target[0]=std::numeric_limits<double>::max();
  EXPECT_FALSE(AllFiniteFP32(target));
}

TEST(FeedbackDeployment, ReferenceFKModelIsOptInAndNeverChangesLegacyAsset) {
  using namespace anchor::feedback;
  EXPECT_EQ(ResolveReferenceFKModel(false, "new.xml", "/bundle/config.yaml"), "g1/g1_29dof.xml");
  EXPECT_THROW(ResolveReferenceFKModel(true, "", "/bundle/config.yaml"), std::invalid_argument);
  EXPECT_EQ(ResolveReferenceFKModel(true, "../fixtures/canonical.xml", "/bundle/config/config.yaml"),
            "/bundle/fixtures/canonical.xml");
  EXPECT_EQ(ResolveReferenceFKModel(true, "/frozen/canonical.xml", "/bundle/config.yaml"),
            "/frozen/canonical.xml");
  const std::string sha(64, 'a');
  EXPECT_NO_THROW(ValidateReferenceFKFingerprint(sha, sha));
  EXPECT_THROW(ValidateReferenceFKFingerprint(sha, std::string(64,'b')), std::invalid_argument);
}

TEST(FeedbackDeployment, FrozenActionClipMatchesMotorAndHistoryButKeepsLegacyRaw) {
  using namespace anchor::feedback;
  EXPECT_DOUBLE_EQ(ValidateActionClipValue(20.0),20.0);
  EXPECT_THROW(ValidateActionClipValue(0.0),std::invalid_argument);
  EXPECT_THROW(ValidateActionClipValue(10.0),std::invalid_argument);
  EXPECT_THROW(ValidateActionClipValue(std::numeric_limits<double>::quiet_NaN()),std::invalid_argument);
  EXPECT_FLOAT_EQ(ProcessPolicyAction(25.0f,true,20.0),20.0f);
  EXPECT_FLOAT_EQ(ProcessPolicyAction(-25.0f,true,20.0),-20.0f);
  EXPECT_FLOAT_EQ(ProcessPolicyAction(0.25f,true,20.0),0.25f);
  EXPECT_FLOAT_EQ(ProcessPolicyAction(25.0f,false,20.0),25.0f);
  EXPECT_FLOAT_EQ(ProcessPolicyAction(-25.0f,false,20.0),-25.0f);
  EXPECT_THROW(ProcessPolicyAction(std::numeric_limits<float>::infinity(),true,20.0),std::invalid_argument);
  const std::array<float,3> raw={-25.0f,0.25f,25.0f};
  std::array<float,3> history{};
  for(std::size_t i=0;i<raw.size();++i)history[i]=ProcessPolicyAction(raw[i],true,20.0);
  EXPECT_EQ(raw,(std::array<float,3>{-25.0f,0.25f,25.0f}));
  EXPECT_EQ(history,(std::array<float,3>{-20.0f,0.25f,20.0f}));
}

TEST(FeedbackDeployment, CanonicalLibraryGateRejectsMissingOrWrongTargetBinding) {
  using namespace anchor::feedback;
  const auto path = std::filesystem::temp_directory_path() / "anchor_feedback_encoder_library_unit_test.so";
  { std::ofstream file(path, std::ios::binary); file << "CPU-only fixture; not a loadable library"; }
  const auto library = path.string();
  const std::string sha(64, 'a');
  EXPECT_NO_THROW(ValidateEncoderLibraryConfig(true, library, sha, "12.8.3"));
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, "", sha, "12.8.3"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, "libcublasLt.so.12", sha, "12.8.3"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, library, "", "12.8.3"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, library, std::string(64, 'g'), "12.8.3"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, library, std::string(64, 'A'), "12.8.3"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, library, sha, "12.8.3.14"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, library, sha, "12.9.0"), std::invalid_argument);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, path.parent_path().string(), sha, "12.8.3"), std::invalid_argument);
  std::filesystem::remove(path);
  EXPECT_THROW(ValidateEncoderLibraryConfig(true, library, sha, "12.8.3"), std::invalid_argument);
}

TEST(FeedbackDeployment, LegacyAndExternalTokensDoNotInspectUnusedEncoderLibrary) {
  using namespace anchor::feedback;
  EXPECT_NO_THROW(ValidateEncoderLibraryConfig(false, "", "", ""));
  EXPECT_NO_THROW(ValidateEncoderLibraryConfig(false, "relative/missing.so", "invalid", "unsupported"));
  // This compatibility bypass does not bypass the explicit error-source gate.
  EXPECT_THROW(ResolveErrorSource("", "", "reference"), std::invalid_argument);
  EXPECT_EQ(SelectSparseInputAction(ErrorSource::kReference, false, false),
            SparseInputAction::kRejectMissingReference);
}

TEST(FeedbackDeployment, CacheMetadataRequiresActualHeaderAndSeparatePayloadFingerprint) {
  using namespace anchor::feedback;
  const std::string file_sha(64, 'a'), payload_sha(64, 'b'), cache_header(64, 'c');
  EXPECT_NO_THROW(ValidateEngineCacheProvenance("encoder", "/actual/cache.trt", file_sha, payload_sha, cache_header));
  EXPECT_THROW(ValidateEngineCacheProvenance("encoder", "", file_sha, payload_sha, cache_header), std::runtime_error);
  EXPECT_THROW(ValidateEngineCacheProvenance("encoder", "/actual/cache.trt", "", payload_sha, cache_header), std::runtime_error);
  EXPECT_THROW(ValidateEngineCacheProvenance("decoder", "/actual/cache.trt", file_sha, "", cache_header), std::runtime_error);
  EXPECT_THROW(ValidateEngineCacheProvenance("decoder", "/actual/cache.trt", file_sha, payload_sha, ""), std::runtime_error);
  EXPECT_THROW(ValidateEngineCacheProvenance("decoder", "/actual/cache.trt", file_sha, payload_sha, std::string(64, 'z')), std::runtime_error);
}

TEST(FeedbackDeployment, UnsupportedContractFailsBeforeInference) {
  using namespace anchor::feedback;
  const std::string unsupported = "unsupported_contract";
  EXPECT_THROW(DecoderDimension(unsupported), std::invalid_argument);
  EXPECT_THROW(ResolveEncoderBackend(unsupported, "", ""), std::invalid_argument);
  EXPECT_THROW(ResolveErrorSource(unsupported, "reconstructed", ""), std::invalid_argument);
  EXPECT_THROW(ValidateObservationLayout({}, {}, 64, unsupported), std::invalid_argument);
}
