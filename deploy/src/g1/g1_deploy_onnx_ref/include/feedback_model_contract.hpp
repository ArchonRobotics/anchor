// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// Shared preflight: controller and offline adapters validate identical model bytes and ABI.
#include <cctype>
#include <fstream>
#include <map>
#include <set>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <TRTInference/picosha2.h>
#include "feedback_deployment.hpp"
#include "feedback_diagnostics.hpp"

inline double ValidateFeedbackModelContract(const std::string& decoder_path,
                                          const std::string& encoder_path,
                                          const std::string& manifest_path,
                                          const std::string& deployment_contract,
                                          std::string& decoder_sha256,
                                          std::string& encoder_sha256,
                                          std::string& checkpoint_sha256) {
  std::ifstream manifest_file(manifest_path);
  if (!manifest_file) throw std::invalid_argument("Cannot read feedback deployment_manifest: " + manifest_path);
  const auto manifest = nlohmann::json::parse(manifest_file);
  if (deployment_contract != anchor::feedback::kContract ||
      manifest.value("deployment_contract", "") != deployment_contract) {
    throw std::invalid_argument("Feedback manifest deployment_contract mismatch");
  }
  if (deployment_contract == anchor::feedback::kContract) {
    const auto& provenance = manifest.at("provenance");
    const auto original_sha = provenance.value("original_file_sha256", "");
    const auto valid_sha = [](const std::string& value) {
      return value.size() == 64 && std::all_of(value.begin(), value.end(),
          [](unsigned char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
    };
    const bool redacted = provenance.value("transformation", "") == "metadata_only_redaction" &&
                          provenance.value("inference_artifacts_unchanged", false);
    bool renamed = provenance.value("transformation", "") == "public_interface_rename" &&
                   provenance.contains("inference_artifacts_unchanged") &&
                   !provenance.at("inference_artifacts_unchanged").get<bool>() &&
                   provenance.value("computation_graph_unchanged", false) &&
                   provenance.value("numeric_fixture_unchanged", false);
    if (renamed) {
      for (const auto* field : {"models_before_sha256", "models_after_sha256", "computation_graph_sha256"}) {
        for (const auto* role : {"encoder", "decoder"}) {
          renamed = renamed && provenance.contains(field) && valid_sha(provenance.at(field).value(role, ""));
        }
      }
      for (const auto* role : {"encoder", "decoder"}) {
        renamed = renamed && provenance.at("models_after_sha256").at(role) ==
                             manifest.at("models").at(role).at("sha256");
      }
    }
    if (manifest.value("public_metadata_schema", "") != "anchor_model_metadata_v1" ||
        !(redacted || renamed) || !valid_sha(original_sha)) {
      throw std::invalid_argument("Feedback manifest lacks public metadata provenance");
    }
  }
  if (!manifest.contains("action_clip_value")) {
    throw std::invalid_argument("Feedback manifest lacks explicit action_clip_value");
  }
  const auto clip_value = anchor::feedback::ValidateActionClipValue(
      manifest.at("action_clip_value").get<double>());
  const auto checkpoint_sha = manifest.value("checkpoint_sha256", "");
  if (checkpoint_sha.size() != 64 ||
      !std::all_of(checkpoint_sha.begin(), checkpoint_sha.end(),
                   [](unsigned char c) { return std::isxdigit(c); })) {
    throw std::invalid_argument("Feedback manifest lacks a valid checkpoint_sha256");
  }
  const auto& offsets = manifest.at("decoder").at("offsets");
  if (offsets.at("token") != nlohmann::json::array({0,64}) ||
      offsets.at("sparse") != nlohmann::json::array({64,388}) ||
      offsets.at("proprio") != nlohmann::json::array({388,1318}) ||
      offsets.at("error_source") != nlohmann::json::array({1318,1319})) {
    throw std::invalid_argument("Feedback manifest decoder layout mismatch");
  }
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "feedback_contract_preflight");
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
  auto validate = [&](const std::string& path, const char* role,
                      std::int64_t input_dim, std::int64_t output_dim) {
    std::ifstream model_file(path, std::ios::binary);
    if (!model_file) throw std::invalid_argument("Cannot read feedback ONNX file: " + path);
    const auto actual_sha = picosha2::hash256_hex_string(
        std::istreambuf_iterator<char>(model_file), std::istreambuf_iterator<char>());
    anchor::feedback::ValidateModelFingerprint(role,
        manifest.at("models").at(role).at("sha256").get<std::string>(), actual_sha);
    // Compare bytes before parsing the graph or initializing TensorRT/DDS.
    Ort::Session session(env, path.c_str(), options);
    const bool diagnostic_decoder=std::string(role)=="decoder" && manifest.contains("feedback_diagnostics");
    if(diagnostic_decoder && (manifest.at("feedback_diagnostics").value("schema","")!=anchor::feedback::kDiagnosticsSchema))
      throw std::invalid_argument("Unsupported feedback diagnostics schema");
    if (session.GetInputCount() != 1 || session.GetOutputCount() != (diagnostic_decoder?4u:1u)) {
      throw std::invalid_argument(std::string("Feedback ") + role + " must have single input/output");
    }
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto input_type = session.GetInputTypeInfo(0);
    std::size_t action_index=0;
    if(diagnostic_decoder) {
      const std::map<std::string,std::int64_t> required={{"action",29},{"feedback_reconstructed_near",180},
        {"feedback_selected_near",180},{"feedback_error",144}};
      std::set<std::string> seen;
      for(std::size_t i=0;i<session.GetOutputCount();++i) {
        const auto name=session.GetOutputNameAllocated(i,allocator);
        const std::string key=name.get();
        const auto type=session.GetOutputTypeInfo(i);const auto tensor=type.GetTensorTypeAndShapeInfo();
        if(!required.contains(key) || !seen.insert(key).second ||
           tensor.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
           !anchor::feedback::HasBatchOneTensorShape(tensor.GetShape(),required.at(key)))
          throw std::invalid_argument("Feedback diagnostic output name/type/shape mismatch: "+key);
        if(key=="action")action_index=i;
      }
    }
    auto output_type = session.GetOutputTypeInfo(action_index);
    auto input_tensor = input_type.GetTensorTypeAndShapeInfo();
    auto output_tensor = output_type.GetTensorTypeAndShapeInfo();
    if (std::string(input_name.get()) != "obs_dict" ||
        !anchor::feedback::HasBatchOneTensorShape(input_tensor.GetShape(), input_dim) ||
        !anchor::feedback::HasBatchOneTensorShape(output_tensor.GetShape(), output_dim) ||
        input_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::invalid_argument(std::string("Feedback ") + role + " FP32 interface shape mismatch");
    }
    auto metadata = session.GetModelMetadata();
    auto field = [&](const char* key) {
      auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
      return value ? std::string(value.get()) : std::string{};
    };
    if(diagnostic_decoder ? field("feedback_diagnostics_schema")!=anchor::feedback::kDiagnosticsSchema :
        !field("feedback_diagnostics_schema").empty())
      throw std::invalid_argument("Feedback diagnostic graph/contract schema mismatch");
    anchor::feedback::GraphIdentity identity{field("deployment_contract"), field("checkpoint_sha256"),
        field("contract_role"), field("error_source")};
    anchor::feedback::ValidateGraphIdentity(identity, deployment_contract, checkpoint_sha, role);
    if (manifest.at(role).at("input_dim") != input_dim ||
        manifest.at(role).at("output_dim") != output_dim) {
      throw std::invalid_argument(std::string("Feedback ") + role + " manifest dimension mismatch");
    }
    if (std::string(role) == "decoder") decoder_sha256 = actual_sha;
    else encoder_sha256 = actual_sha;
  };
  validate(decoder_path, "decoder", anchor::feedback::kDecoderDimension, 29);
  // Pure external-token mode may omit the encoder. Its graph is validated
  // whenever supplied; decoder metadata still binds the shared checkpoint.
  if (!encoder_path.empty()) validate(encoder_path, "encoder", 327, 64);
  checkpoint_sha256 = checkpoint_sha;
  return clip_value;
}

