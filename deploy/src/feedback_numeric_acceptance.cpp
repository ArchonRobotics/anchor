// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Offline production-API parity runner. No controller, robot SDK, DDS or sockets.
#include <control_policy.hpp>
#include <encoder.hpp>
#include <runtime_version.hpp>
#include <NvInfer.h>
#include <NvInferVersion.h>
#include "TRTInference/FeedbackFKBoundaries.h"
#include "TRTInference/FeedbackCopyBarrierPlugin.h"
#include <dlfcn.h>
#include <link.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
constexpr size_t kEncoder = 327, kToken = 64, kAction = 29;

void cuda_check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
std::vector<float> read_floats(const fs::path& path, size_t count) {
  if (fs::file_size(path) != count * sizeof(float))
    throw std::runtime_error("Unexpected fixture byte count: " + path.string());
  std::vector<float> values(count);
  std::ifstream stream(path, std::ios::binary);
  if (!stream.read(reinterpret_cast<char*>(values.data()), count * sizeof(float)))
    throw std::runtime_error("Cannot read fixture: " + path.string());
  return values;
}
void append(std::ofstream& stream, const float* values, size_t count) {
  if (!stream.write(reinterpret_cast<const char*>(values), count * sizeof(float)))
    throw std::runtime_error("Cannot write inference output");
}
void provenance(std::ostream& out, const EngineProvenance& value) {
  out << "{\"path\":" << std::quoted(value.path)
      << ",\"sha256\":" << std::quoted(value.file_sha256)
      << ",\"payload_sha256\":" << std::quoted(value.payload_sha256)
      << ",\"header\":" << std::quoted(value.hash_header) << "}";
}
template<class Engine> void graph_state(std::ostream& out, const Engine& engine) {
  out << "{\"status\":" << std::quoted(engine.GetGraphStatus())
      << ",\"reason\":" << std::quoted(engine.GetGraphFallbackReason())
      << ",\"nodes\":" << engine.GetGraphNodeCount() << "}";
}
void require_disabled(const EncoderEngine& encoder, const PolicyEngine& policy) {
  if (encoder.GetGraphStatus() != "disabled" || policy.GetGraphStatus() != "disabled" ||
      encoder.GetGraphNodeCount() != 0 || policy.GetGraphNodeCount() != 0)
    throw std::runtime_error("Initialize must destroy old graphs and reset Graph state");
}
template<class Engine> void capture(Engine& engine, bool require_ready = false) {
  const bool captured = engine.CaptureGraph();
  const auto status = engine.GetGraphStatus();
  if ((captured && (status != "ready" || engine.GetGraphNodeCount() == 0)) ||
      (!captured && (status != "fallback" || engine.GetGraphFallbackReason().empty() || engine.GetGraphNodeCount() != 0)))
    throw std::runtime_error("Graph capture result differs from actual ready/fallback state");
  if (require_ready && (!captured || status != "ready" || engine.GetGraphNodeCount() == 0))
    throw std::runtime_error("V7 requires actual successful CUDA Graph capture; fallback is not acceptance");
}

int main(int argc, char** argv) {
  try {
    // Probe the actual loader/GPU without creating engines, DDS or control threads.
    if (argc == 2 && std::string(argv[1]) == "--runtime-identity") {
      const int trt = ValidateTensorRTRuntime();
      cudaDeviceProp device{};
      int runtime = 0, driver = 0;
      cuda_check(cudaGetDeviceProperties(&device, 0));
      cuda_check(cudaRuntimeGetVersion(&runtime));
      cuda_check(cudaDriverGetVersion(&driver));
      std::vector<std::string> libraries;
      dl_iterate_phdr([](dl_phdr_info* info, size_t, void* data) {
        if (info->dlpi_name && info->dlpi_name[0] == '/')
          static_cast<std::vector<std::string>*>(data)->push_back(fs::canonical(info->dlpi_name).string());
        return 0;
      }, &libraries);
      std::sort(libraries.begin(), libraries.end());
      libraries.erase(std::unique(libraries.begin(), libraries.end()), libraries.end());
      std::cout << "{\"schema\":\"anchor_feedback_runtime_identity_v1\",\"TensorRT\":" << trt
                << ",\"cuda_runtime\":" << runtime << ",\"cuda_driver\":" << driver
                << ",\"GPU\":" << std::quoted(device.name) << ",\"GPU_uuid\":\"";
      for (unsigned char byte : device.uuid.bytes)
        std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(byte);
      std::cout << "\",\"libraries\":[";
      for (size_t i = 0; i < libraries.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::quoted(libraries[i]);
      }
      std::cout << "]}\n";
      return 0;
    }
    auto recipe = anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;
    constexpr size_t kDecoder = 1319;
    int positional_argc = argc;
    bool recipe_seen = false;
    while (positional_argc >= 3 && std::string(argv[positional_argc - 2]).rfind("--", 0) == 0) {
      const std::string option = argv[positional_argc - 2], value = argv[positional_argc - 1];
      if (option == "--feedback-decoder-recipe" && !recipe_seen) {
        recipe = anchor::trt::ParseDiagnosticDecoderRecipe(value);
        recipe_seen = true;
      } else {
        throw std::runtime_error("Unknown, duplicated or invalid numeric runner option: " + option);
      }
      positional_argc -= 2;
    }
    if (positional_argc != 11 && positional_argc != 13) throw std::runtime_error(
        "Usage: feedback_numeric_acceptance encoder.onnx decoder.onnx input-dir output-dir "
        "samples backend cublas-library cublas-sha256 cublas-version metadata.json "
        "[switch-encoder.onnx switch-decoder.onnx] [--feedback-decoder-recipe NAME]");
    const bool require_graph_ready = recipe == anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1;
    const size_t samples = std::stoul(argv[5]);
    if (samples < 8 || samples > 128)
      throw std::runtime_error("Numeric fixture count exceeds the selected feedback ABI");
    const auto backend = anchor::trt::ParseFeedbackEncoderBackend(argv[6]);
    const int trt_runtime_version = ValidateTensorRTRuntime();
    Dl_info trt_library{};
    if (!dladdr(reinterpret_cast<void*>(&getInferLibVersion), &trt_library) || !trt_library.dli_fname)
      throw std::runtime_error("Cannot establish the loaded TensorRT library identity");
    const anchor::trt::CanonicalEncoderRuntime dependency{argv[7], argv[8], argv[9]};
    const fs::path input = argv[3], output = argv[4];
    fs::create_directories(output);
    auto encoder_input = read_floats(input / "encoder_input.bin", samples * kEncoder);
    auto reference = read_floats(input / "decoder_reference_input.bin", samples * kDecoder);
    auto reconstructed = read_floats(input / "decoder_reconstructed_input.bin", samples * kDecoder);
    EncoderEngine encoder;
    PolicyEngine policy;
    auto initialize = [&](const char* encoder_path, const char* decoder_path,
                          anchor::trt::DiagnosticDecoderRecipe selected_recipe) {
      if (!encoder.Initialize(encoder_path, false, true, dependency, backend) ||
          !policy.Initialize(decoder_path, false, true, false, selected_recipe))
        throw std::runtime_error("Production engine initialization failed");
      if (encoder.GetInputDimension() != kEncoder || encoder.GetTokenDimension() != kToken ||
          policy.GetInputDimension() != kDecoder || policy.GetActionDimension() != kAction)
        throw std::runtime_error("Production engine dimensions differ from numeric fixture ABI");
      require_disabled(encoder, policy);
    };
    initialize(argv[1], argv[2], recipe);
    const bool diagnostics = policy.HasFeedbackDiagnostics();
    const auto original_encoder = encoder.GetEngineProvenance();
    const auto original_decoder = policy.GetEngineProvenance();
    std::vector<size_t> forward(samples), reverse(samples), permuted(samples);
    std::iota(forward.begin(), forward.end(), 0);
    reverse = forward;
    std::reverse(reverse.begin(), reverse.end());
    // A bijection for every supported sample count, including non-powers of two.
    size_t stride = 3;
    while (std::gcd(stride, samples) != 1) ++stride;
    for (size_t i = 0; i < samples; ++i) permuted[i] = (i * stride + 1) % samples;
    const std::vector<std::pair<std::string,std::vector<size_t>>> orders{
        {"forward",forward}, {"reverse",reverse}, {"permuted",permuted}};
    std::ostringstream phase_metadata;
    bool first_phase = true;
    auto phase = [&](const std::string& name) {
      const auto directory = output / name;
      fs::create_directories(directory);
      if (!first_phase) phase_metadata << ',';
      first_phase = false;
      phase_metadata << "{\"name\":" << std::quoted(name) << ",\"orders\":[";
      bool first_order = true;
      for (const auto& [order_name, rows] : orders) {
        const auto destination = directory / order_name;
        fs::create_directories(destination);
        std::ofstream tokens(destination / "token.bin", std::ios::binary);
        std::ofstream ref_fixed(destination / "reference_fixed.bin", std::ios::binary);
        std::ofstream ref_chain(destination / "reference_end_to_end.bin", std::ios::binary);
        std::ofstream rec_fixed(destination / "reconstructed_fixed.bin", std::ios::binary);
        std::ofstream rec_chain(destination / "reconstructed_end_to_end.bin", std::ios::binary);
        std::map<std::string,std::ofstream> diagnostic_files;
        if (diagnostics) {
          for (const auto* mode : {"reference", "reconstructed"})
            for (const auto* kind : {"fixed", "end_to_end"})
              for (const auto* name : {"feedback_reconstructed_near", "feedback_selected_near", "feedback_error"}) {
                const std::string key = std::string(mode) + "_" + kind + "_" + name;
                diagnostic_files.try_emplace(key, destination / (key + ".bin"), std::ios::binary);
              }
        }
        auto append_diagnostics = [&](int mode, const char* kind) {
          if (!diagnostics) return;
          if (!policy.HasFeedbackDiagnostics() || !policy.GetFeedbackDiagnostics().valid)
            throw std::runtime_error("Missing current same-inference diagnostic outputs");
          const auto& value = policy.GetFeedbackDiagnostics();
          const auto prefix = std::string(mode == 0 ? "reference_" : "reconstructed_") + kind + "_";
          append(diagnostic_files.at(prefix + "feedback_reconstructed_near"), value.reconstructed_near.data(), 180);
          append(diagnostic_files.at(prefix + "feedback_selected_near"), value.selected_near.data(), 180);
          append(diagnostic_files.at(prefix + "feedback_error"), value.error.data(), 144);
        };
        for (const auto row : rows) {
          std::copy_n(encoder_input.data() + row * kEncoder, kEncoder, encoder.GetInputBuffer().data());
          if (!encoder.Encode()) throw std::runtime_error("Production EncoderEngine::Encode failed");
          append(tokens, encoder.GetTokenBuffer().data(), kToken);
          for (int mode = 0; mode < 2; ++mode) {
            const auto& values = mode == 0 ? reference : reconstructed;
            auto& fixed = mode == 0 ? ref_fixed : rec_fixed;
            auto& chain = mode == 0 ? ref_chain : rec_chain;
            std::copy_n(values.data() + row * kDecoder, kDecoder, policy.GetInputBuffer().data());
            if (!policy.Infer()) throw std::runtime_error("Production fixed-token PolicyEngine::Infer failed");
            append(fixed, policy.GetActionBuffer().data(), kAction);
            append_diagnostics(mode, "fixed");
            std::copy_n(encoder.GetTokenBuffer().data(), kToken, policy.GetInputBuffer().data());
            if (!policy.Infer()) throw std::runtime_error("Production end-to-end PolicyEngine::Infer failed");
            append(chain, policy.GetActionBuffer().data(), kAction);
            append_diagnostics(mode, "end_to_end");
          }
        }
        if (!first_order) phase_metadata << ',';
        first_order = false;
        phase_metadata << "{\"name\":" << std::quoted(order_name) << ",\"rows\":[";
        for (size_t i = 0; i < rows.size(); ++i) { if (i) phase_metadata << ','; phase_metadata << rows[i]; }
        phase_metadata << "],\"graph\":{\"encoder\":";
        graph_state(phase_metadata, encoder);
        phase_metadata << ",\"decoder\":";
        graph_state(phase_metadata, policy);
        phase_metadata << "}}";
      }
      phase_metadata << "]}";
    };
    phase("graph_off");
    // Preserve the original top-level ABI files; they are the graph-off forward pass.
    for (const auto* name : {"token", "reference_fixed", "reference_end_to_end", "reconstructed_fixed", "reconstructed_end_to_end"})
      fs::copy_file(output / "graph_off/forward" / (std::string(name) + ".bin"), output / (std::string(name) + ".bin"));
    capture(encoder, require_graph_ready); capture(policy, require_graph_ready);
    phase("graph_requested");
    if (!encoder.DisableGraph("offline acceptance fallback verification") ||
        !policy.DisableGraph("offline acceptance fallback verification"))
      throw std::runtime_error("Could not recover an ordinary inference context for fallback verification");
    phase("fallback");
    // Change recipe on the same ONNX using the same engine objects, then return.
    // This warmup establishes lifecycle reset only; peer native PASS requires its
    // own complete validator run and is never inferred from successful capture.
    std::ostringstream recipe_switch_metadata;
    if (diagnostics && (recipe == anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1 || require_graph_ready)) {
      // V4/V5 fuse this diagnostic graph into an impractically large compiler
      // node on some GPUs. Dedicated recipes prove isolation without a peer build.
      const auto probe_dir = output / (require_graph_ready ? "v7_cache_isolation" : "v6_cache_isolation");
      fs::create_directories(probe_dir);
      const auto probe_model = probe_dir / "decoder.onnx";
      fs::copy_file(argv[2], probe_model, fs::copy_options::overwrite_existing);
      const auto& selected = anchor::trt::GetDiagnosticDecoderPolicy(recipe);
      const auto probe_cache = probe_dir / (std::string(selected.cache_prefix) + "decoder.trt");
      const auto original_bytes = anchor::fk::Read(original_decoder.path);
      const auto original_inventory = anchor::fk::Read(original_decoder.path + ".fk_inventory");
      auto rejects = [&]() {
        TRTInferenceEngine candidate;
        try {
          if (candidate.Initialize(probe_cache.string(), 0, {}, true))
            throw std::logic_error("Invalid copy/debug cache was accepted");
        } catch (const std::logic_error&) { throw; }
          catch (const std::exception&) { return; }
      };
      anchor::fk::AtomicWrite(probe_cache.string(), std::string(64, '0') + original_bytes.substr(64));
      anchor::fk::AtomicWrite(probe_cache.string() + ".fk_inventory", original_inventory);
      rejects();
      anchor::fk::AtomicWrite(probe_cache.string(), original_bytes);
      const auto v5_recipe = anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1).compile_recipe;
      anchor::fk::AtomicWrite(probe_cache.string() + ".fk_inventory",
                        std::string(v5_recipe) + original_inventory.substr(original_inventory.find('\n')));
      rejects();
      if (require_graph_ready) {
        anchor::copy178::CheckCreatorRejectsInvalidIdentity();
        std::string wrong_plugin = original_inventory;
        const std::string identity = anchor::copy178::ImplementationSHA();
        const auto position = wrong_plugin.find(identity);
        if (position == std::string::npos) throw std::runtime_error("V7 descriptor lacks plugin source identity");
        wrong_plugin.replace(position, identity.size(), std::string(64, '0'));
        anchor::fk::AtomicWrite(probe_cache.string() + ".fk_inventory", wrong_plugin);
        rejects();
        // Restore the wrong-recipe descriptor for the explicit recovery probe.
        anchor::fk::AtomicWrite(probe_cache.string() + ".fk_inventory",
                          std::string(v5_recipe) + original_inventory.substr(original_inventory.find('\n')));
      }
      PolicyEngine recovered;
      if (!recovered.Initialize(probe_model.string(), false, true, false, recipe) ||
          std::string(recovered.GetCompileRecipe()) != selected.compile_recipe)
        throw std::runtime_error("Could not recover selected recipe from wrong-recipe cache");
      std::copy_n(reference.data(), kDecoder, recovered.GetInputBuffer().data());
      if (!recovered.Infer()) throw std::runtime_error("Recovered selected cache inference failed");
      const auto golden = read_floats(input / "reference_native_action.bin", samples*kAction);
      for (size_t i=0;i<kAction;++i)
        if (!std::isfinite(recovered.GetActionBuffer()[i]) || std::abs(recovered.GetActionBuffer()[i]-golden[i])>1e-4f)
          throw std::runtime_error("Recovered selected cache differs from native golden");
      if (require_graph_ready) capture(recovered, true);
      if (anchor::fk::Read(original_decoder.path)!=original_bytes ||
          anchor::fk::Read(original_decoder.path+".fk_inventory")!=original_inventory)
        throw std::runtime_error("Isolation probe changed the selected cache");
      recipe_switch_metadata << "{\"performed\":false,\"returned_original\":true,"
          << (require_graph_ready ? "\"v7_cache_isolation\":{" : "\"v6_cache_isolation\":{")
          << "\"corrupt_header_rejected\":true,\"wrong_recipe_rejected\":true,\"original_unchanged\":true,"
          << (require_graph_ready ? "\"rebuilt_v7\":true,\"wrong_plugin_identity_rejected\":true,\"plugin_creator_mismatch_rejected\":true}}"
                                  : "\"rebuilt_v6\":true}}");
    } else if (diagnostics) {
      const auto peer_recipe = recipe == anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1
          ? anchor::trt::DiagnosticDecoderRecipe::kV4Opt0
          : anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;
      const char* peer_name = recipe == anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1
          ? "feedback_diagnostics_opt0_r1" : "feedback_diagnostics_batch1_opt1_r1";
      initialize(argv[1], argv[2], peer_recipe);
      std::copy_n(encoder_input.data(), kEncoder, encoder.GetInputBuffer().data());
      std::copy_n(reference.data(), kDecoder, policy.GetInputBuffer().data());
      if (!encoder.Encode() || !policy.Infer()) throw std::runtime_error("Recipe-switch warmup failed");
      capture(encoder, require_graph_ready); capture(policy, require_graph_ready);
      if (encoder.GetEngineProvenance().file_sha256 != original_encoder.file_sha256 ||
          policy.GetEngineProvenance().file_sha256 == original_decoder.file_sha256)
        throw std::runtime_error("Recipe-switch did not retain encoder and replace decoder cache");
      recipe_switch_metadata << "{\"performed\":true,\"peer_selection\":" << std::quoted(peer_name)
          << ",\"peer_graph_reset_verified\":true,\"peer_encoder\":";
      provenance(recipe_switch_metadata, encoder.GetEngineProvenance());
      recipe_switch_metadata << ",\"peer_decoder\":";
      provenance(recipe_switch_metadata, policy.GetEngineProvenance());
      recipe_switch_metadata << ",\"peer_graph\":{\"encoder\":";
      graph_state(recipe_switch_metadata, encoder);
      recipe_switch_metadata << ",\"decoder\":";
      graph_state(recipe_switch_metadata, policy);
      recipe_switch_metadata << "},\"optimization_profiles\":{\"encoder\":"
          << encoder.GetOptimizationProfilesJSON() << ",\"decoder\":" << policy.GetOptimizationProfilesJSON()
          << "},\"boundary_inventory\":" << policy.GetBoundaryInventoryJSON()
          << ",\"peer_native_numeric_acceptance_claimed\":false,\"returned_original\":true}";
      initialize(argv[1], argv[2], recipe);
    } else recipe_switch_metadata << "{\"performed\":false,\"returned_original\":true}";
    std::ostringstream switch_metadata;
    if (positional_argc == 13) {
      initialize(argv[11], argv[12], recipe);
      // Warm up the other model, then capture its own context before switching back.
      std::copy_n(encoder_input.data(), kEncoder, encoder.GetInputBuffer().data());
      std::copy_n(reference.data(), kDecoder, policy.GetInputBuffer().data());
      if (!encoder.Encode() || !policy.Infer()) throw std::runtime_error("Model-switch warmup failed");
      capture(encoder, require_graph_ready); capture(policy, require_graph_ready);
      if (encoder.GetEngineProvenance().file_sha256 == original_encoder.file_sha256 &&
          policy.GetEngineProvenance().file_sha256 == original_decoder.file_sha256)
        throw std::runtime_error("Model-switch acceptance requires different peer model engines");
      switch_metadata << "{\"performed\":true,\"peer_encoder\":";
      provenance(switch_metadata, encoder.GetEngineProvenance());
      switch_metadata << ",\"peer_decoder\":";
      provenance(switch_metadata, policy.GetEngineProvenance());
      switch_metadata << ",\"peer_graph\":{\"encoder\":";
      graph_state(switch_metadata, encoder);
      switch_metadata << ",\"decoder\":";
      graph_state(switch_metadata, policy);
      switch_metadata << "},\"peer_native_numeric_acceptance_claimed\":false,\"returned_original\":true}";
    } else switch_metadata << "{\"performed\":false,\"returned_original\":true}";
    initialize(argv[1], argv[2], recipe);
    if (encoder.GetEngineProvenance().file_sha256 != original_encoder.file_sha256 ||
        policy.GetEngineProvenance().file_sha256 != original_decoder.file_sha256)
      throw std::runtime_error("Reinitialize changed the selected engine bytes");
    phase("reinitialize_graph_off");
    capture(encoder, require_graph_ready); capture(policy, require_graph_ready);
    phase("reinitialize_graph_requested");
    cudaDeviceProp device{};
    int device_index = 0, runtime_version = 0, driver_version = 0;
    cuda_check(cudaGetDevice(&device_index));
    cuda_check(cudaGetDeviceProperties(&device, device_index));
    cuda_check(cudaRuntimeGetVersion(&runtime_version));
    cuda_check(cudaDriverGetVersion(&driver_version));
    std::ofstream metadata(argv[10]);
    metadata << "{\"schema\":\"anchor_feedback_production_api_numeric_v2\",\"samples\":" << samples
             << ",\"decoder_input_dim\":" << kDecoder
             << ",\"TensorRT_version\":\"" << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR
             << "." << NV_TENSORRT_PATCH << "." << NV_TENSORRT_BUILD
             << "\",\"TensorRT_runtime_version_integer\":" << trt_runtime_version
             << ",\"TensorRT_library\":" << std::quoted(fs::canonical(trt_library.dli_fname).string())
             << ",\"canonical_encoder_build_identity\":" << std::quoted(anchor::trt::CanonicalEncoderBuildIdentity())
             << ",\"GPU\":{\"index\":"
             << device_index << ",\"name\":" << std::quoted(device.name)
             << ",\"compute_capability\":\"" << device.major << "." << device.minor
             << "\",\"cuda_runtime_version\":" << runtime_version
             << ",\"cuda_driver_version\":" << driver_version << "},\"encoder_backend\":"
             << std::quoted(argv[6]) << ",\"controller_started\":false,\"encoder\":";
    provenance(metadata, encoder.GetEngineProvenance());
    metadata << ",\"decoder\":";
    provenance(metadata, policy.GetEngineProvenance());
    metadata << ",\"feedback_diagnostics_schema\":" << std::quoted(diagnostics ? "anchor_feedback_diagnostics_v1" : "")
             << ",\"optimization_profiles\":{\"encoder\":" << encoder.GetOptimizationProfilesJSON()
             << ",\"decoder\":" << policy.GetOptimizationProfilesJSON() << "}"
             << ",\"recipe_switch\":" << recipe_switch_metadata.str()
             << ",\"boundary_inventory\":" << policy.GetBoundaryInventoryJSON()
             << ",\"graph_acceptance\":{\"reinitialize_reset_verified\":true,\"model_switch\":"
             << switch_metadata.str() << ",\"phases\":[" << phase_metadata.str() << "]}}\n";
    if (!metadata) throw std::runtime_error("Cannot write production API metadata");
    std::cout << "Offline production API numeric inference completed; graph off/replay/fallback/reinitialize exercised; no controller started\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Feedback numeric acceptance: " << error.what() << '\n';
    return 1;
  }
}
