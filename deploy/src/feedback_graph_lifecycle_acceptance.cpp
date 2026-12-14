// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// GPU integration test only: no controller/SDK/DDS, no production fault switch.
// Link wrappers are present only in this optional executable.
#include <control_policy.hpp>
#include "FeedbackDecoderRecipeCLI.h"
#include <encoder.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
enum class Failure { none, begin, invalid_capture, instantiate, launch };
static Failure fail_next = Failure::none;
static size_t injected_failures = 0;
static size_t invalidated_capture_streams = 0;

static bool consume(Failure point) {
  if (fail_next != point) return false;
  fail_next = Failure::none;
  ++injected_failures;
  return true;
}
extern "C" cudaError_t CUDARTAPI __real_cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode);
extern "C" cudaError_t CUDARTAPI __wrap_cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
  if (consume(Failure::invalid_capture)) {
    const auto started = __real_cudaStreamBeginCapture(stream, mode);
    if (started != cudaSuccess) return started;
    // Synchronizing the capturing stream is prohibited by CUDA. Exercise a
    // genuinely invalidated capture, beyond merely returning an API error.
    const auto synchronized = cudaStreamSynchronize(stream);
    cudaStreamCaptureStatus state = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &state) == cudaSuccess &&
        synchronized != cudaSuccess && state == cudaStreamCaptureStatusInvalidated)
      ++invalidated_capture_streams;
    return cudaSuccess;
  }
  return consume(Failure::begin) ? cudaErrorNotSupported : __real_cudaStreamBeginCapture(stream, mode);
}
#if CUDART_VERSION >= 12000
extern "C" cudaError_t CUDARTAPI __real_cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
extern "C" cudaError_t CUDARTAPI __wrap_cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags) {
  if (consume(Failure::instantiate)) { *exec = nullptr; return cudaErrorNotSupported; }
  return __real_cudaGraphInstantiate(exec, graph, flags);
}
#else
extern "C" cudaError_t CUDARTAPI __real_cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, cudaGraphNode_t*, char*, size_t);
extern "C" cudaError_t CUDARTAPI __wrap_cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, cudaGraphNode_t* node, char* log, size_t size) {
  if (consume(Failure::instantiate)) { *exec = nullptr; return cudaErrorNotSupported; }
  return __real_cudaGraphInstantiate(exec, graph, node, log, size);
}
#endif
extern "C" cudaError_t CUDARTAPI __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI __wrap_cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
  return consume(Failure::launch) ? cudaErrorNotSupported : __real_cudaGraphLaunch(exec, stream);
}

static void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}
static std::vector<float> read(const fs::path& path, size_t count) {
  require(fs::file_size(path) == count * sizeof(float), "Invalid fixture size: " + path.string());
  std::vector<float> values(count);
  std::ifstream stream(path, std::ios::binary);
  require(bool(stream.read(reinterpret_cast<char*>(values.data()), count * sizeof(float))), "Cannot read fixture");
  for (float value : values) require(std::isfinite(value), "Nonfinite fixture");
  return values;
}
static double action_check(const float* actual, const float* expected) {
  double maximum = 0;
  for (size_t i = 0; i < 29; ++i) {
    require(std::isfinite(actual[i]) && std::isfinite(expected[i]), "Nonfinite action");
    maximum = std::max(maximum, std::abs(double(actual[i]) - double(expected[i])));
  }
  require(maximum <= 1e-4, "Native action absolute gate exceeded");
  return maximum;
}

int main(int argc, char** argv) {
  try {
    const auto recipe_argument = anchor::trt::ParseDecoderRecipeArgument(argc, argv);
    require(argc == 5, "Usage: feedback_graph_lifecycle_acceptance encoder.onnx decoder.onnx raw-fixture-dir samples [--feedback-decoder-recipe NAME]");
    const size_t samples = std::stoul(argv[4]);
    require(samples >= 8 && samples <= 128, "Expected 8..128 native fixture rows");
    const fs::path input = argv[3];
    auto encoder_input = read(input / "encoder_input.bin", samples * 327);
    auto native_token = read(input / "native_token.bin", samples * 64);
    std::array<std::vector<float>, 2> decoder_input{
      read(input / "decoder_reference_input.bin", samples * 1319),
      read(input / "decoder_reconstructed_input.bin", samples * 1319)};
    std::array<std::vector<float>, 2> native_action{
      read(input / "reference_native_action.bin", samples * 29),
      read(input / "reconstructed_native_action.bin", samples * 29)};
    std::array<std::array<std::vector<float>, 3>, 2> native_diagnostics;
    EncoderEngine encoder;
    PolicyEngine policy;
    auto initialize = [&] {
      require(encoder.Initialize(argv[1], false, true, {}, anchor::trt::FeedbackEncoderBackend::kTensorRT), "Encoder initialization failed");
      require(policy.Initialize(argv[2], false, true, false, recipe_argument.recipe), "Decoder initialization failed");
      if (recipe_argument.explicit_selection)
        require(std::string(policy.GetCompileRecipe()) == anchor::trt::GetDiagnosticDecoderPolicy(recipe_argument.recipe).compile_recipe,
                "Explicit feedback decoder recipe requires the matching diagnostic model");
      require(encoder.GetGraphStatus() == "disabled" && policy.GetGraphStatus() == "disabled", "Reinitialize retained old Graph state");
    };
    size_t checked_rows = 0;
    size_t diagnostic_rows = 0;
    double max_error = 0, diagnostic_max_error = 0;
    auto validate = [&](bool launch_encoder_failure = false, bool launch_decoder_failure = false, bool require_graph_ready = false) {
      auto check_graph = [&] {
        if (require_graph_ready)
          require(encoder.GetGraphStatus()=="ready" && policy.GetGraphStatus()=="ready" &&
                  encoder.GetGraphNodeCount()>0 && policy.GetGraphNodeCount()>0,
                  "A non-injected Graph replay silently fell back during fault recovery");
      };
      for (size_t step = 0; step < samples; ++step) {
        check_graph();
        const size_t row = samples - 1 - step;
        std::copy_n(encoder_input.data() + row * 327, 327, encoder.GetInputBuffer().data());
        if (!step && launch_encoder_failure) fail_next = Failure::launch;
        require(encoder.Encode(), "Encoder inference failed after recovery");
        check_graph();
        for (float value : encoder.GetTokenBuffer()) require(std::isfinite(value), "Nonfinite token");
        require(std::memcmp(encoder.GetTokenBuffer().data(), native_token.data() + row * 64, 64 * sizeof(float)) == 0,
                "Native token not bit exact after Graph recovery");
        for (int mode = 0; mode < 2; ++mode) {
          std::copy_n(decoder_input[mode].data() + row * 1319, 1319, policy.GetInputBuffer().data());
          std::copy_n(encoder.GetTokenBuffer().data(), 64, policy.GetInputBuffer().data());
          if (!step && !mode && launch_decoder_failure) fail_next = Failure::launch;
          require(policy.Infer(), "Decoder inference failed after recovery");
          check_graph();
          max_error = std::max(max_error, action_check(policy.GetActionBuffer().data(), native_action[mode].data() + row * 29));
          if (policy.HasFeedbackDiagnostics()) {
            const auto& actual = policy.GetFeedbackDiagnostics();
            require(actual.valid, "Missing same-inference diagnostics after Graph recovery");
            const std::array<const float*, 3> values{actual.reconstructed_near.data(), actual.selected_near.data(), actual.error.data()};
            const std::array<size_t, 3> widths{180,180,144};
            for (size_t output=0; output<3; ++output) {
              for (size_t column=0; column<widths[output]; ++column) {
                const float a=values[output][column], b=native_diagnostics[mode][output][row*widths[output]+column];
                require(std::isfinite(a), "Nonfinite diagnostic after Graph recovery");
                const double error=std::abs(double(a)-double(b));
                require(error<=1e-4, "Diagnostic native gate exceeded after Graph recovery");
                diagnostic_max_error=std::max(diagnostic_max_error,error);
              }
            }
            ++diagnostic_rows;
          }
          ++checked_rows;
        }
      }
    };
    initialize();
    if (policy.HasFeedbackDiagnostics()) {
      const std::array<const char*,2> modes{"reference","reconstructed"};
      const std::array<const char*,3> outputs{"feedback_reconstructed_near","feedback_selected_near","feedback_error"};
      const std::array<size_t,3> widths{180,180,144};
      for (size_t mode=0; mode<2; ++mode)
        for (size_t output=0; output<3; ++output)
          native_diagnostics[mode][output]=read(input/(std::string(modes[mode])+"_native_"+outputs[output]+".bin"),samples*widths[output]);
    }
    validate();
    for (Failure point : {Failure::begin, Failure::invalid_capture, Failure::instantiate}) {
      encoder.ResetGraph(); policy.ResetGraph();
      fail_next = point;
      require(!encoder.CaptureGraph() && fail_next == Failure::none, "Encoder capture failure was not exercised");
      require(encoder.GetGraphStatus() == "fallback" && !encoder.GetGraphFallbackReason().empty(), "Encoder did not report ordinary fallback");
      fail_next = point;
      require(!policy.CaptureGraph() && fail_next == Failure::none, "Decoder capture failure was not exercised");
      require(policy.GetGraphStatus() == "fallback" && !policy.GetGraphFallbackReason().empty(), "Decoder did not report ordinary fallback");
      validate();
      require(encoder.CaptureGraph() && policy.CaptureGraph(), "Recapture after failure was not possible");
      require(encoder.GetGraphStatus() == "ready" && policy.GetGraphStatus() == "ready", "Recapture did not become ready");
      validate(false, false, true);
    }
    validate(true, true);
    require(encoder.GetGraphStatus() == "fallback" && policy.GetGraphStatus() == "fallback", "Launch error did not recover ordinary mode");
    initialize();
    validate();
    require(encoder.CaptureGraph() && policy.CaptureGraph(), "Reinitialized engines could not capture Graph");
    validate(false, false, true);
    require(encoder.GetGraphStatus()=="ready" && policy.GetGraphStatus()=="ready" &&
            encoder.GetGraphNodeCount()>0 && policy.GetGraphNodeCount()>0, "Final Graph replay did not retain ready state");
    require(injected_failures == 8 && fail_next == Failure::none, "Not all eight encoder/decoder faults were consumed");
    require(invalidated_capture_streams == 2, "Actual invalidated encoder/decoder capture streams were not exercised");
    std::cout << "{\"schema\":\"anchor_feedback_graph_fault_recovery_acceptance_v1\",\"passed\":true,"
              << "\"injected_API_failures\":" << injected_failures << ",\"native_action_rows_checked\":" << checked_rows
              << ",\"actual_invalidated_capture_streams\":" << invalidated_capture_streams
              << ",\"token_bit_exact\":true,\"action_atol\":0.0001,\"action_rtol\":0,\"action_max_abs_error\":" << max_error
              << ",\"diagnostic_rows_checked\":" << diagnostic_rows << ",\"diagnostic_max_abs_error\":" << diagnostic_max_error
              << ",\"final_graph\":{\"encoder\":{\"status\":\"ready\",\"nodes\":" << encoder.GetGraphNodeCount()
              << "},\"decoder\":{\"status\":\"ready\",\"nodes\":" << policy.GetGraphNodeCount() << "}}"
              << ",\"decoder_recipe\":" << std::quoted(policy.HasFeedbackDiagnostics() ? anchor::trt::GetDiagnosticDecoderPolicy(recipe_argument.recipe).selector : "")
              << ",\"decoder_compile_recipe\":" << std::quoted(policy.GetCompileRecipe())
              << ",\"decoder_engine\":{\"path\":" << std::quoted(policy.GetEngineProvenance().path)
              << ",\"sha256\":" << std::quoted(policy.GetEngineProvenance().file_sha256)
              << ",\"payload_sha256\":" << std::quoted(policy.GetEngineProvenance().payload_sha256)
              << ",\"header\":" << std::quoted(policy.GetEngineProvenance().hash_header)
              << "},\"controller_started\":false}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Graph lifecycle acceptance failed: " << error.what() << '\n';
    return 1;
  }
}
