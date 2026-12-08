// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/encoder.hpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

/**
 * @file encoder.hpp
 * @brief TensorRT-accelerated encoder engine (observations → token state).
 *
 * EncoderEngine loads an ONNX encoder model, converts it to TensorRT, and
 * provides GPU-accelerated inference with optional CUDA graph capture.
 *
 * The encoder compresses high-dimensional robot observations into a compact
 * latent / token representation that is then consumed by the control policy
 * as the `token_state` observation.
 *
 * ## I/O Contract
 *
 *   - **Input**: single tensor `obs_dict` (float32, encoder observation dim).
 *   - **Output**: single tensor `encoded_tokens` (float32, token dimension).
 *
 * ## Configuration
 *
 * Driven by the `encoder:` section of `observation_config.yaml` (parsed by
 * ObservationConfigParser).  The encoder is created only when `token_state`
 * is enabled in the observation config.  The model path is provided via the
 * `--encoder-model` command-line argument.
 *
 * ## Typical Usage
 *
 *   1. `Initialize(model_path)` – convert + load TRT engine.
 *   2. Fill `GetInputBuffer()` with encoder observations.
 *   3. `Encode()` – runs GPU inference and populates `GetTokenBuffer()`.
 *   4. (Optional) `CaptureGraph()` for deterministic latency.
 */

#ifndef ENCODER_HPP
#define ENCODER_HPP

#include <memory>
#include <string>
#include <array>
#include <vector>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <cuda_runtime.h>
#include <TRTInference/InferenceEngine.h>

/**
 * @class EncoderEngine
 * @brief Runs the observation encoder on GPU via TensorRT.
 *
 * Mirrors the PolicyEngine architecture: owns CUDA resources, pinned-memory
 * buffers, and supports CUDA graph capture.  Non-copyable.
 */
class EncoderEngine {
public:
  EncoderEngine() = default;
  EncoderEngine(const EncoderEngine&) = delete;
  EncoderEngine& operator=(const EncoderEngine&) = delete;
  ~EncoderEngine() { Destroy(); }

  /**
   * @brief Initialize the encoder engine from a model path
   * @param model_path Path to ONNX model file (will be converted to TensorRT)
   * @param use_fp16 Whether to use FP16 precision
   * @return true if initialization successful, false otherwise
   */
  bool Initialize(const std::string& model_path, bool use_fp16 = false, bool strict_fp32 = false,
                  const anchor::trt::CanonicalEncoderRuntime& canonical_runtime = {},
                  anchor::trt::FeedbackEncoderBackend feedback_backend = anchor::trt::FeedbackEncoderBackend::kCanonical) {
    Destroy();
    if (model_path.empty()) {
      std::cerr << "✗ EncoderEngine::Initialize - Empty model path" << std::endl;
      return false;
    }

    config_.model_path = model_path;
    config_.use_fp16 = use_fp16;
    canonical_feedback_encoder_ = strict_fp32 && feedback_backend == anchor::trt::FeedbackEncoderBackend::kCanonical;

    try {
      std::cout << "Loading encoder model..." << std::endl;

      inference_engine_ = std::make_unique<TRTInferenceEngine>();

      Options options;
      options.deviceID = config_.device_id;
      std::string prefix("encoder_");
      options.strict_fp32 = strict_fp32;
      if (strict_fp32) {
        options.defaultSizes = {1,1,1};  // Feedback control executes one sample per tick.
        if (canonical_feedback_encoder_) {
          options.canonical_feedback_encoder = true;
          options.canonical_encoder_runtime = canonical_runtime;
          prefix += anchor::trt::kCanonicalEncoderCachePrefix;
        } else {
          options.feedback_tensorrt_encoder = true;
          prefix += anchor::trt::kTensorRTEncoderCachePrefix;
        }
      }
      if (use_fp16) { options.precision = Precision::FP16; prefix += "fp16_"; }

      std::string cached_trt_file;
      if (!ConvertONNXToTRT(options, model_path, cached_trt_file, prefix, false)) {
        std::cerr << "✗ Failed to convert encoder ONNX to TRT: " << model_path << std::endl;
        Destroy();
        return false;
      }

      cached_trt_file_ = cached_trt_file;
      axis_names_ = options.dynamic_axes_names;
      disable_debug_tensors_ = strict_fp32;
      if (!inference_engine_->Initialize(cached_trt_file, options.deviceID, options.dynamic_axes_names, strict_fp32)) {
        std::cerr << "✗ Failed to initialize encoder TensorRT model: " << cached_trt_file << std::endl;
        Destroy();
        return false;
      }

      if (!inference_engine_->InitInputs({})) {
        std::cerr << "✗ Failed to initialize encoder TensorRT model inputs" << std::endl;
        Destroy();
        return false;
      }

      auto output_names = inference_engine_->GetOutputTensorNames();
      if (output_names.empty()) {
        std::cerr << "✗ Encoder model has no outputs" << std::endl;
        Destroy();
        return false;
      }
      if (output_names.size() != 1) {
        std::cerr << "✗ Encoder must have exactly 1 output, found " << output_names.size() << ": ";
        for (const auto& n : output_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      if (std::find(output_names.begin(), output_names.end(), std::string("encoded_tokens")) == output_names.end()) {
        std::cerr << "✗ Encoder output tensor 'encoded_tokens' not found. Available outputs: ";
        for (const auto& n : output_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      output_tensor_name_ = "encoded_tokens";

      std::vector<int64_t> output_dims;
      if (inference_engine_->GetTensorShape(output_tensor_name_, output_dims)) {
        config_.token_dimension = std::accumulate(output_dims.begin(), output_dims.end(), static_cast<size_t>(1), std::multiplies<size_t>());
      }

      token_buffer_.resize(config_.token_dimension, 0.0f);

      auto input_names = inference_engine_->GetInputTensorNames();
      if (input_names.empty()) {
        std::cerr << "✗ Encoder model has no inputs" << std::endl;
        Destroy();
        return false;
      }
      if (input_names.size() != 1) {
        std::cerr << "✗ Encoder must have exactly 1 input, found " << input_names.size() << ": ";
        for (const auto& n : input_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      if (std::find(input_names.begin(), input_names.end(), std::string("obs_dict")) == input_names.end()) {
        std::cerr << "✗ Encoder input tensor 'obs_dict' not found. Available inputs: ";
        for (const auto& n : input_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        Destroy();
        return false;
      }
      input_tensor_name_ = "obs_dict";
      if (inference_engine_->GetTensorDataType(input_tensor_name_) != DataType::FLOAT) {
        std::cerr << "✗ Encoder input 'obs_dict' must be float32" << std::endl;
        Destroy();
        return false;
      }

      // Initialize input buffer
      std::vector<int64_t> input_dims;
      if (!inference_engine_->GetTensorShape(input_tensor_name_, input_dims)) {
        std::cerr << "✗ Failed to get encoder input shape" << std::endl;
        Destroy();
        return false;
      }
      
      config_.input_dimension = std::accumulate(
        input_dims.begin(), input_dims.end(), static_cast<size_t>(1), std::multiplies<size_t>()
      );
      encoder_input_buffer_.resize(config_.input_dimension, 0.0f);
      
      // Set initial input data (zeros)
      inference_engine_->SetInputData(input_tensor_name_, encoder_input_buffer_);

      cudaError_t cuda_status = cudaStreamCreate(&cuda_stream_);
      if (cuda_status != cudaSuccess) {
        std::cerr << "✗ Failed to create CUDA stream: " << cudaGetErrorString(cuda_status) << std::endl;
        Destroy();
        return false;
      }

      initialized_ = true;
      std::cout << "✓ Encoder initialized successfully!" << std::endl;
      std::cout << "  Model: " << model_path << std::endl;
      std::cout << "  Input dimension: " << config_.input_dimension << std::endl;
      std::cout << "  Token dimension: " << config_.token_dimension << std::endl;
      std::cout << "  Input tensor: " << input_tensor_name_ << std::endl;
      std::cout << "  Output tensor: " << output_tensor_name_ << std::endl;
      return true;

    } catch (const std::exception& e) {
      std::cerr << "✗ EncoderEngine::Initialize - Exception: " << e.what() << std::endl;
      Destroy();
      return false;
    }
  }


  /**
   * @brief Set input data for the encoder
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
   * @brief Run encoder inference and populate internal token buffer
   * @param stream CUDA stream for inference (uses internal stream if nullptr)
   * @return true if inference successful, false otherwise
   */
  bool Encode(cudaStream_t stream = nullptr) {
    if (!initialized_ || !inference_engine_) return false;
    cudaStream_t active = stream ? stream : cuda_stream_;
    last_inference_stream_ = active;
    try {
      inference_engine_->SetInputData(input_tensor_name_, encoder_input_buffer_);
      if (graph_captured_) {
        const auto code = cudaGraphLaunch(cuda_graph_exec_, active);
        if (code != cudaSuccess) return DisableGraph(std::string("graph replay: ") + cudaGetErrorString(code));
      } else if (!inference_engine_->Enqueue(active)) {
        return false;
      }
      inference_engine_->GetOutputDataAsync(output_tensor_name_, token_buffer_, active);
      const auto code = cudaStreamSynchronize(active);
      if (code != cudaSuccess) {
        if (graph_captured_) return DisableGraph(std::string("graph replay synchronization: ") + cudaGetErrorString(code));
        std::cerr << "encoder synchronization failed: " << cudaGetErrorString(code) << std::endl;
        return false;
      }
      return true;
    } catch (const std::exception& error) {
      std::cerr << "encoder inference failed: " << error.what() << std::endl;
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
    if (!Encode()) {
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
    std::cout << "[CUDA Graph] encoder state=ready nodes=" << count << std::endl;
    return true;
  }

  const std::string& GetGraphStatus() const { return graph_status_; }
  const std::string& GetGraphFallbackReason() const { return graph_fallback_reason_; }
  size_t GetGraphNodeCount() const { return graph_node_count_; }

  // Disable an existing graph without changing engines/buffers. Call before any
  // model/input allocation change; Initialize/Destroy do this automatically.
  bool ResetGraph() {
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
      if (!Encode()) throw std::runtime_error("ordinary fallback inference failed");
      graph_status_ = "fallback";
      std::cerr << "[CUDA Graph] encoder state=fallback reason=" << graph_fallback_reason_ << std::endl;
      return true;
    } catch (const std::exception& error) {
      const std::string failure = reason + "; recovery failed: " + error.what();
      Destroy();
      graph_fallback_reason_ = failure;
      std::cerr << "[CUDA Graph] encoder state=disabled reason=" << failure << std::endl;
      return false;
    }
  }

  /**
   * @brief Get CUDA stream used by encoder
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
   * @brief Get token dimension
   * @return Token dimension size
   */
  size_t GetTokenDimension() const { return config_.token_dimension; }
  const EngineProvenance& GetEngineProvenance() const {
    if (!inference_engine_) throw std::runtime_error("Encoder engine is not initialized");
    return inference_engine_->GetProvenance();
  }
  std::string GetOptimizationProfilesJSON() const {
    if (!inference_engine_) throw std::runtime_error("Encoder engine is not initialized");
    return inference_engine_->GetOptimizationProfilesJSON();
  }

  /**
   * @brief Get current token source type
   * @return Token source type
   */
  // EncoderTokenSource GetTokenSource() const { return config_.source; } // Removed

  /**
   * @brief Set token source type
   * @param source Token source type
   */
  // void SetTokenSource(EncoderTokenSource source) { config_.source = source; } // Removed

  /**
   * @brief Check if encoder is initialized
   * @return true if initialized, false otherwise
   */
  bool IsInitialized() const { return initialized_; }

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
   * @brief Get reference to internal input buffer
   * @return Reference to input buffer
   */
  TPinnedVector<float>& GetInputBuffer() { return encoder_input_buffer_; }

  /**
   * @brief Get reference to internal token buffer
   * @return Reference to token buffer
   */
  TPinnedVector<float>& GetTokenBuffer() { return token_buffer_; }

  /**
   * @brief Destroy and clean up encoder resources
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
    size_t token_dimension = 0;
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
  TPinnedVector<float> encoder_input_buffer_;

  // Token storage
  TPinnedVector<float> token_buffer_;

  // State
  bool canonical_feedback_encoder_ = false;
  bool initialized_ = false;
  bool graph_captured_ = false;
};

#endif // ENCODER_HPP
