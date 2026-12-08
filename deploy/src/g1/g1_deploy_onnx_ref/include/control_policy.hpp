// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/control_policy.hpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

/**
 * @file control_policy.hpp
 * @brief TensorRT-accelerated control-policy engine (observations → actions).
 *
 * PolicyEngine loads an ONNX policy model, converts it to TensorRT at first
 * run (cached on disk), and provides GPU-accelerated inference with optional
 * CUDA graph capture for deterministic, sub-millisecond latency.
 *
 * ## I/O Contract
 *
 *   - **Input**: single tensor `obs_dict` (float32, dimension = policy obs size).
 *   - **Output**: `action` (float32, 29); v4 optionally copies three same-inference
 *     feedback diagnostics. All 178 FK outputs remain GPU-only materialization boundaries.
 *
 * ## Typical Usage
 *
 *   1. `Initialize(model_path)` – convert + load the TRT engine.
 *   2. Fill `GetInputBuffer()` with observation data.
 *   3. `Infer()` – runs GPU inference and populates `GetActionBuffer()`.
 *   4. (Optional) `CaptureGraph()` after the first successful `Infer()` to
 *      lock the CUDA graph for all subsequent calls.
 */

#ifndef POLICY_ENGINE_HPP
#define POLICY_ENGINE_HPP

#include <memory>
#include <string>
#include <array>
#include <vector>
#include <map>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <cuda_runtime.h>
#include <TRTInference/InferenceEngine.h>
#include "robot_parameters.hpp"
#include "feedback_diagnostics.hpp"

/**
 * @class PolicyEngine
 * @brief Runs the main RL control policy on GPU via TensorRT.
 *
 * Owns CUDA resources (stream, graph, graph-exec) and pinned-memory I/O
 * buffers.  Non-copyable; destroyed via `Destroy()` or the destructor.
 */
class PolicyEngine {
public:
  PolicyEngine() = default;
  PolicyEngine(const PolicyEngine&) = delete;
  PolicyEngine& operator=(const PolicyEngine&) = delete;
  ~PolicyEngine() { Destroy(); }

  /**
   * @brief Initialize the control policy from a model path
   * @param model_path Path to ONNX model file (will be converted to TensorRT)
   * @param use_fp16 Whether to use FP16 precision
   * @return true if initialization successful, false otherwise
   */
  bool Initialize(const std::string& model_path, bool use_fp16 = false, bool strict_fp32 = false, bool legacy_v2_decoder = false,
      anchor::trt::DiagnosticDecoderRecipe diagnostic_recipe = anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1) {
    Destroy();
    if (model_path.empty()) {
      std::cerr << "✗ PolicyEngine::Initialize - Empty model path" << std::endl;
      return false;
    }

    config_.model_path = model_path;
    config_.use_fp16 = use_fp16;

    try {
      std::cout << "Loading policy model..." << std::endl;

      inference_engine_ = std::make_unique<TRTInferenceEngine>();

      // Setup options for ONNX to TensorRT conversion
      Options options;
      options.deviceID = config_.device_id;
      std::string prefix("policy_");
      options.strict_fp32 = strict_fp32;
      options.feedback_decoder_v2 = legacy_v2_decoder;
      feedback_diagnostics_available_ = strict_fp32 && !legacy_v2_decoder && FeedbackDecoderHasDiagnostics(model_path);
      options.feedback_decoder_diagnostics = feedback_diagnostics_available_;
      diagnostic_recipe_ = diagnostic_recipe;
      options.feedback_diagnostic_recipe = diagnostic_recipe;
      feedback_outputs_v3_ = strict_fp32 && !legacy_v2_decoder;
      if (strict_fp32) prefix += legacy_v2_decoder ? "feedback_fp32_opt0_fk_reduce_producer_barrier_v2_" : "feedback_fp32_opt0_fk_178_outputs_action_only_r1_";
      if (feedback_diagnostics_available_) {
        const auto& policy=anchor::trt::GetDiagnosticDecoderPolicy(diagnostic_recipe);
        options.defaultSizes=policy.BatchSizes();
        prefix=policy.cache_prefix;
      }
      if (use_fp16) { 
        options.precision = Precision::FP16; 
        prefix += "fp16_"; 
      }

      std::string cached_trt_file;
      if (!ConvertONNXToTRT(options, model_path, cached_trt_file, prefix, false)) {
        std::cerr << "✗ Failed to convert policy ONNX to TRT: " << model_path << std::endl;
        Destroy();
        return false;
      }

      cached_trt_file_ = cached_trt_file;
      axis_names_ = options.dynamic_axes_names;
      disable_debug_tensors_ = strict_fp32;
      if (!inference_engine_->Initialize(cached_trt_file, options.deviceID, options.dynamic_axes_names, strict_fp32)) {
        std::cerr << "✗ Failed to initialize policy TensorRT model: " << cached_trt_file << std::endl;
        Destroy();
        return false;
      }

      if (!inference_engine_->InitInputs({})) {
        std::cerr << "✗ Failed to initialize policy TensorRT model inputs" << std::endl;
        Destroy();
        return false;
      }

      std::cout << "✓ Successfully converted ONNX to TRT: " << cached_trt_file << std::endl;

      // Validate required inputs
      auto input_names = inference_engine_->GetInputTensorNames();
      if (input_names.size() != 1) {
        std::cerr << "✗ Policy must have exactly 1 input, found " << input_names.size() << ": ";
        for (const auto& n : input_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      if (std::find(input_names.begin(), input_names.end(), std::string("obs_dict")) == input_names.end()) {
        std::cerr << "✗ Policy input tensor 'obs_dict' not found. Available inputs: ";
        for (const auto& n : input_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      input_tensor_name_ = "obs_dict";
      if (inference_engine_->GetTensorDataType(input_tensor_name_) != DataType::FLOAT) {
        std::cerr << "✗ Policy input 'obs_dict' must be float32" << std::endl;
        Destroy();
        return false;
      }

      // Initialize input buffer
      std::vector<int64_t> input_dims;
      inference_engine_->GetTensorShape(input_tensor_name_, input_dims);
      
      config_.input_dimension = std::accumulate(
        input_dims.begin(), input_dims.end(), static_cast<size_t>(1), std::multiplies<size_t>()
      );
      policy_input_buffer_.resize(config_.input_dimension, 0.0f);
      
      // Set initial input data (zeros)
      inference_engine_->SetInputData(input_tensor_name_, policy_input_buffer_);

      // Validate required outputs
      auto output_names = inference_engine_->GetOutputTensorNames();
      if (output_names.empty()) {
        std::cerr << "✗ Policy model has no outputs" << std::endl;
        Destroy();
        return false;
      }
      if (output_names.size() != (feedback_outputs_v3_ ? (feedback_diagnostics_available_ ? 182u : 179u) : 1u)) {
        std::cerr << "✗ Policy has an unexpected output count, found " << output_names.size() << ": ";
        for (const auto& n : output_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      if (std::find(output_names.begin(), output_names.end(), std::string("action")) == output_names.end()) {
        std::cerr << "✗ Policy output tensor 'action' not found. Available outputs: ";
        for (const auto& n : output_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      output_tensor_name_ = "action";

      // Get output dimensions
      std::vector<int64_t> output_dims;
      if (inference_engine_->GetTensorShape(output_tensor_name_, output_dims)) {
        config_.action_dimension = std::accumulate(
          output_dims.begin(), output_dims.end(), 1, std::multiplies<size_t>()
        );
      }

      // Validate action dimension matches robot configuration
      if (config_.action_dimension != G1_NUM_MOTOR) {
        std::cerr << "✗ Policy action dimension (" << config_.action_dimension 
                  << ") doesn't match G1 robot motors (" << G1_NUM_MOTOR << ")" << std::endl;
        Destroy();
        return false;
      }

      action_buffer_.resize(config_.action_dimension, 0.0f);
      if(feedback_diagnostics_available_) {
        const std::array<std::pair<const char*,std::size_t>,3> required={{{"feedback_reconstructed_near",180},
            {"feedback_selected_near",180},{"feedback_error",144}}};
        if(config_.input_dimension!=1319)throw std::runtime_error("Feedback diagnostic schema requires input1319");
        for(const auto& [name,size]:required) {
          std::vector<int64_t> shape;
          if(inference_engine_->GetTensorDataType(name)!=DataType::FLOAT ||
             !inference_engine_->GetTensorShape(name,shape) || shape!=std::vector<int64_t>{1,int64_t(size)})
            throw std::runtime_error(std::string("Feedback diagnostic tensor mismatch: ")+name);
        }
        reconstructed_buffer_.assign(180,0.f);selected_buffer_.assign(180,0.f);error_buffer_.assign(144,0.f);
      }

      // Create CUDA stream
      cudaError_t cuda_status = cudaStreamCreate(&cuda_stream_);
      if (cuda_status != cudaSuccess) {
        std::cerr << "✗ Failed to create CUDA stream: " << cudaGetErrorString(cuda_status) << std::endl;
        Destroy();
        return false;
      }

      initialized_ = true;
      std::cout << "✓ Policy engine initialized successfully!" << std::endl;
      std::cout << "  Model: " << model_path << std::endl;
      std::cout << "  Input dimension: " << config_.input_dimension << std::endl;
      std::cout << "  Action dimension: " << config_.action_dimension << std::endl;
      std::cout << "  Input tensor: " << input_tensor_name_ << std::endl;
      std::cout << "  Output tensor: " << output_tensor_name_ << std::endl;
      std::cout << "  Precision: " << (use_fp16 ? "FP16" : "FP32") << std::endl;
      return true;

    } catch (const std::exception& e) {
      std::cerr << "✗ PolicyEngine::Initialize - Exception: " << e.what() << std::endl;
      Destroy();
      return false;
    }
  }

  /**
   * @brief Set input data for the control policy
   * @param data Input data buffer
   * @param element_count Number of elements
   */
  template<typename T>
  void SetInputData(const T* data, size_t element_count) {
    if (!initialized_ || !inference_engine_) { return; }
    inference_engine_->SetInputData(input_tensor_name_, data, element_count);
  }

  /**
   * @brief Set input data asynchronously
   * @param data Input data buffer
   * @param element_count Number of elements
   * @param stream CUDA stream for async operation
   */
  template<typename T>
  void SetInputDataAsync(const T* data, size_t element_count, cudaStream_t stream) {
    if (!initialized_ || !inference_engine_) { return; }
    inference_engine_->SetInputDataAsync(input_tensor_name_, data, element_count, stream);
  }

  /**
   * @brief Set input data using TPinnedVector
   * @param data Input data in TPinnedVector
   */
  template<typename T>
  void SetInputData(const TPinnedVector<T>& data) {
    if (!initialized_ || !inference_engine_) { return; }
    inference_engine_->SetInputData(input_tensor_name_, data);
  }

  /**
   * @brief Run control policy inference and populate internal action buffer
   * @param stream CUDA stream for inference (uses internal stream if nullptr)
   * @return true if inference successful, false otherwise
   */
  bool Infer(cudaStream_t stream = nullptr) {
    diagnostics_.valid=false;
    if (!initialized_ || !inference_engine_) return false;
    cudaStream_t active = stream ? stream : cuda_stream_;
    last_inference_stream_ = active;
    try {
      inference_engine_->SetInputData(input_tensor_name_, policy_input_buffer_);
      if (graph_captured_) {
        const auto code = cudaGraphLaunch(cuda_graph_exec_, active);
        if (code != cudaSuccess) return DisableGraph(std::string("graph replay: ") + cudaGetErrorString(code));
      } else if (!inference_engine_->Enqueue(active)) {
        return false;
      }
      inference_engine_->GetOutputDataAsync(output_tensor_name_, action_buffer_, active);
      if(feedback_diagnostics_available_) {
        inference_engine_->GetOutputDataAsync("feedback_reconstructed_near",reconstructed_buffer_,active);
        inference_engine_->GetOutputDataAsync("feedback_selected_near",selected_buffer_,active);
        inference_engine_->GetOutputDataAsync("feedback_error",error_buffer_,active);
      }
      const auto code = cudaStreamSynchronize(active);
      if (code != cudaSuccess) {
        if (graph_captured_) return DisableGraph(std::string("graph replay synchronization: ") + cudaGetErrorString(code));
        std::cerr << "decoder synchronization failed: " << cudaGetErrorString(code) << std::endl;
        return false;
      }
      if(feedback_diagnostics_available_) {
        if(!anchor::feedback::DiagnosticsFinite(reconstructed_buffer_) || !anchor::feedback::DiagnosticsFinite(selected_buffer_) ||
           !anchor::feedback::DiagnosticsFinite(error_buffer_))throw std::runtime_error("Nonfinite feedback diagnostic output");
        std::copy(reconstructed_buffer_.begin(),reconstructed_buffer_.end(),diagnostics_.reconstructed_near.begin());
        std::copy(selected_buffer_.begin(),selected_buffer_.end(),diagnostics_.selected_near.begin());
        std::copy(error_buffer_.begin(),error_buffer_.end(),diagnostics_.error.begin());diagnostics_.valid=true;
      }
      return true;
    } catch (const std::exception& error) {
      diagnostics_.valid=false;
      std::cerr << "decoder inference failed: " << error.what() << std::endl;
      return false;
    }
  }

  /**
   * @brief Capture CUDA graph for optimized execution
   * @return true if capture successful, false otherwise
   */
  bool CaptureGraph() {
    if (!initialized_ || !inference_engine_) return false;
    if (graph_captured_) return true;
    // An uncaptured warmup flushes TensorRT's deferred shape/resource work.
    if (!Infer()) {
      DisableGraph("ordinary warmup failed before graph capture");
      return false;
    }
    auto fail = [&](const std::string& reason) { DisableGraph(reason); return false; };
    auto code = cudaStreamBeginCapture(cuda_stream_, cudaStreamCaptureModeRelaxed);
    if (code != cudaSuccess) return fail(std::string("capture begin: ") + cudaGetErrorString(code));
    capture_in_progress_ = true;
    bool enqueued = false;
    try { enqueued = inference_engine_->Enqueue(cuda_stream_); } catch (...) { enqueued = false; }
    cudaGraph_t captured = nullptr;
    code = cudaStreamEndCapture(cuda_stream_, &captured);
    capture_in_progress_ = false;
    cuda_graph_ = captured; // Own partial graphs on every error path.
    if (!enqueued) return fail("TensorRT enqueue rejected CUDA graph capture; see TensorRT error log");
    if (code != cudaSuccess) return fail(std::string("capture end: ") + cudaGetErrorString(code));
    if (!cuda_graph_) return fail("capture returned no graph");
    size_t count = 0;
    code = cudaGraphGetNodes(cuda_graph_, nullptr, &count);
    if (code != cudaSuccess || count == 0) return fail("capture contains no executable nodes");
    code = cudaGraphInstantiate(&cuda_graph_exec_, cuda_graph_, nullptr, nullptr, 0);
    if (code != cudaSuccess || !cuda_graph_exec_)
      return fail(std::string("graph instantiate: ") + cudaGetErrorString(code));
    // Validate the instantiated executable before advertising ready.
    code = cudaGraphLaunch(cuda_graph_exec_, cuda_stream_);
    if (code != cudaSuccess) return fail(std::string("initial graph replay: ") + cudaGetErrorString(code));
    code = cudaStreamSynchronize(cuda_stream_);
    if (code != cudaSuccess) return fail(std::string("initial graph replay synchronization: ") + cudaGetErrorString(code));
    graph_node_count_ = count;
    graph_captured_ = true;
    graph_status_ = "ready";
    graph_fallback_reason_.clear();
    std::cout << "[CUDA Graph] decoder state=ready nodes=" << count << std::endl;
    return true;
  }

  bool HasFeedbackDiagnostics() const { return feedback_diagnostics_available_; }
  const anchor::feedback::DecoderDiagnostics& GetFeedbackDiagnostics() const { return diagnostics_; }
  const char* GetCompileRecipe() const {
    return feedback_diagnostics_available_ ? anchor::trt::GetDiagnosticDecoderPolicy(diagnostic_recipe_).compile_recipe :
      (feedback_outputs_v3_ ? "strict_fp32_tf32_off_opt0_fk_178_outputs_action_only_r1" : "strict_fp32_tf32_off_opt0_fk_reduce_producer_barrier_v2");
  }
  const std::string& GetGraphStatus() const { return graph_status_; }
  const std::string& GetGraphFallbackReason() const { return graph_fallback_reason_; }
  size_t GetGraphNodeCount() const { return graph_node_count_; }

  // Disable an existing graph without changing engines/buffers. Call before any
  // model/input allocation change; Initialize/Destroy do this automatically.
  bool ResetGraph() {
    diagnostics_.valid=false;
    const bool healthy = ReleaseGraphResources();
    graph_status_ = "disabled";
    graph_fallback_reason_.clear();
    if (!healthy) { initialized_ = false; graph_fallback_reason_ = "graph cleanup synchronization failed"; }
    return healthy;
  }

  // A failed/invalidated capture stream and context are never reused. Rebuild
  // both from the identical accepted cache and redo the current observation.
  // Only a successfully synchronized ordinary inference earns fallback status.
  bool DisableGraph(const std::string& reason) {
    diagnostics_.valid=false;
    const auto accepted = inference_engine_ ? inference_engine_->GetProvenance() : EngineProvenance{};
    graph_fallback_reason_ = reason;
    graph_status_ = "disabled";
    ReleaseGraphResources();
    initialized_ = false;
    if (inference_engine_) { inference_engine_->Destroy(); inference_engine_.reset(); }
    if (cuda_stream_) { cudaStreamDestroy(cuda_stream_); cuda_stream_ = nullptr; }
    last_inference_stream_ = nullptr;
    try {
      inference_engine_ = std::make_unique<TRTInferenceEngine>();
      if (!inference_engine_->Initialize(cached_trt_file_, config_.device_id, axis_names_, disable_debug_tensors_) ||
          !inference_engine_->InitInputs({})) throw std::runtime_error("ordinary fallback context initialization failed");
      if (!accepted.file_sha256.empty()) {
        const auto& recovered = inference_engine_->GetProvenance();
        if (recovered.path != accepted.path || recovered.file_sha256 != accepted.file_sha256 ||
            recovered.payload_sha256 != accepted.payload_sha256 || recovered.hash_header != accepted.hash_header)
          throw std::runtime_error("accepted engine bytes changed during Graph recovery; numerical reacceptance required");
      }
      auto code = cudaStreamCreate(&cuda_stream_);
      if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
      initialized_ = true;
      if (!Infer()) throw std::runtime_error("ordinary fallback inference failed");
      graph_status_ = "fallback";
      std::cerr << "[CUDA Graph] decoder state=fallback reason=" << graph_fallback_reason_ << std::endl;
      return true;
    } catch (const std::exception& error) {
      const std::string failure = reason + "; recovery failed: " + error.what();
      Destroy();
      graph_fallback_reason_ = failure;
      std::cerr << "[CUDA Graph] decoder state=disabled reason=" << failure << std::endl;
      return false;
    }
  }

  /**
   * @brief Get CUDA stream used by control policy
   * @return CUDA stream handle
   */
  cudaStream_t GetCudaStream() const { return cuda_stream_; }

  /**
   * @brief Get CUDA graph (if captured)
   * @return CUDA graph handle
   */
  cudaGraph_t GetCudaGraph() const { return cuda_graph_; }

  /**
   * @brief Get CUDA graph execution instance
   * @return CUDA graph execution handle
   */
  cudaGraphExec_t GetCudaGraphExec() const { return cuda_graph_exec_; }

  /**
   * @brief Get input dimension
   * @return Input dimension size
   */
  size_t GetInputDimension() const { return config_.input_dimension; }

  /**
   * @brief Get action dimension
   * @return Action dimension size
   */
  size_t GetActionDimension() const { return config_.action_dimension; }
  std::string GetBoundaryInventoryJSON() const {
    return inference_engine_ ? inference_engine_->GetBoundaryInventoryJSON() : std::string{};
  }
  std::string GetOptimizationProfilesJSON() const {
    return inference_engine_ ? inference_engine_->GetOptimizationProfilesJSON() : std::string{};
  }
  const EngineProvenance& GetEngineProvenance() const {
    if (!inference_engine_) throw std::runtime_error("Decoder engine is not initialized");
    return inference_engine_->GetProvenance();
  }

  /**
   * @brief Check if control policy is initialized
   * @return true if initialized, false otherwise
   */
  bool IsInitialized() const { return initialized_; }

  /**
   * @brief Get input tensor names
   * @return Vector of input tensor names
   */
  std::vector<std::string> GetInputTensorNames() const {
    if (!initialized_ || !inference_engine_) { return {}; }
    return inference_engine_->GetInputTensorNames();
  }

  /**
   * @brief Get output tensor names
   * @return Vector of output tensor names
   */
  std::vector<std::string> GetOutputTensorNames() const {
    if (!initialized_ || !inference_engine_) { return {}; }
    return inference_engine_->GetOutputTensorNames();
  }

  /**
   * @brief Get reference to internal input buffer
   * @return Reference to input buffer
   */
  TPinnedVector<float>& GetInputBuffer() { return policy_input_buffer_; }

  /**
   * @brief Get reference to internal action buffer
   * @return Reference to action buffer
   */
  TPinnedVector<float>& GetActionBuffer() { return action_buffer_; }

  /**
   * @brief Get input tensor name
   * @return Input tensor name
   */
  const std::string& GetInputTensorName() const { return input_tensor_name_; }

  /**
   * @brief Get output tensor name
   * @return Output tensor name
   */
  const std::string& GetOutputTensorName() const { return output_tensor_name_; }

  /**
   * @brief Destroy and clean up control policy resources
   */
  void Destroy() {
    // Graphs refer to context-owned memory; destroy/synchronize them before any
    // context or pinned/device buffer is released, even on partial Initialize.
    ReleaseGraphResources();
    if (inference_engine_) { inference_engine_->Destroy(); inference_engine_.reset(); }
    if (cuda_stream_) { cudaStreamDestroy(cuda_stream_); cuda_stream_ = nullptr; }
    last_inference_stream_ = nullptr;
    initialized_ = false;
    graph_status_ = "disabled";
    graph_fallback_reason_.clear();
    cached_trt_file_.clear();axis_names_.clear();
    diagnostics_={};feedback_diagnostics_available_=false;feedback_outputs_v3_=false;
    diagnostic_recipe_=anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;
    reconstructed_buffer_.clear();selected_buffer_.clear();error_buffer_.clear();
  }

private:
  bool ReleaseGraphResources() noexcept {
    bool healthy = true;
    if (capture_in_progress_ && cuda_stream_) {
      cudaGraph_t partial = nullptr;
      const auto code = cudaStreamEndCapture(cuda_stream_, &partial);
      if (partial) cudaGraphDestroy(partial);
      // EndCapture may return the expected invalidated-capture error. The
      // context/stream is replaced by DisableGraph before it can run again.
      if (code != cudaSuccess) healthy = false;
      capture_in_progress_ = false;
    }
    if (last_inference_stream_ && last_inference_stream_ != cuda_stream_)
      if (cudaStreamSynchronize(last_inference_stream_) != cudaSuccess) healthy = false;
    if (cuda_stream_ && cudaStreamSynchronize(cuda_stream_) != cudaSuccess) healthy = false;
    if (cuda_graph_exec_) { if(cudaGraphExecDestroy(cuda_graph_exec_) != cudaSuccess) healthy = false; cuda_graph_exec_ = nullptr; }
    if (cuda_graph_) { if(cudaGraphDestroy(cuda_graph_) != cudaSuccess) healthy = false; cuda_graph_ = nullptr; }
    graph_captured_ = false;graph_node_count_ = 0;
    return healthy;
  }
  std::string cached_trt_file_;
  Options::AxisNames axis_names_;
  bool disable_debug_tensors_ = false;
  bool capture_in_progress_ = false;
  cudaStream_t last_inference_stream_ = nullptr;
  size_t graph_node_count_ = 0;
  std::string graph_status_ = "disabled", graph_fallback_reason_;

  // Internal configuration state
  struct Config {
    std::string model_path;
    int device_id = 0;
    size_t input_dimension = 0;
    size_t action_dimension = 0;
    bool use_fp16 = false;
  };
  Config config_;

  // TensorRT inference engine
  std::unique_ptr<TRTInferenceEngine> inference_engine_;

  // Tensor names
  std::string input_tensor_name_;
  std::string output_tensor_name_;

  // CUDA resources
  cudaStream_t cuda_stream_ = nullptr;
  cudaGraph_t cuda_graph_ = nullptr;
  cudaGraphExec_t cuda_graph_exec_ = nullptr;

  // Input buffer
  TPinnedVector<float> policy_input_buffer_;

  // Action output buffer
  TPinnedVector<float> action_buffer_;

  TPinnedVector<float> reconstructed_buffer_,selected_buffer_,error_buffer_;
  anchor::feedback::DecoderDiagnostics diagnostics_;
  bool feedback_diagnostics_available_=false;
  anchor::trt::DiagnosticDecoderRecipe diagnostic_recipe_=anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;

  // State
  bool feedback_outputs_v3_ = false;
  bool initialized_ = false;
  bool graph_captured_ = false;
};

#endif // POLICY_ENGINE_HPP

