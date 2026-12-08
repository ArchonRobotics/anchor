// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
// Planner integration provenance and MotionBricks third-party terms: see NOTICE.

/** MotionBricks G1 FP32 adapter for the existing FK / sparse-policy pipeline.
 * Model interface and endpoint processing follow NVlabs/motionbricks (Apache-2.0).
 * Keyboard target placement is a local, conservative locomotion implementation.
 */
#ifndef ANCHOR_LOCOMOTION_PLANNER_MOTIONBRICKS_HPP
#define ANCHOR_LOCOMOTION_PLANNER_MOTIONBRICKS_HPP

#include <Eigen/Geometry>
#include <fstream>
#include <nlohmann/json.hpp>
#include "locomotion_planner.hpp"
#include "runtime_version.hpp"
#include "planner_progress_retiming.hpp"
#include "planner_turn_reference.hpp"
#include "planner_turn_arms.hpp"
#include "planner_reference_cycle.hpp"
#include "planner_translation_cycle.hpp"
#include <onnxruntime_cxx_api.h>
#include <TRTInference/InferenceEngine.h>
#include <cuda_runtime.h>

class LocomotionPlannerMotionBricks : public LocomotionPlannerBase {
    using Quat = Eigen::Quaternionf;
    using Vec = Eigen::Vector3f;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<TRTInferenceEngine> trt_;
    struct Stream {
      cudaStream_t value = nullptr;
      ~Stream() { if (value) cudaStreamDestroy(value); }
    } stream_;
    std::array<float, 2304> raw_ {};
    std::array<float, 256> contacts_ {};
    int32_t predicted_tokens_ = 0;
    Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<float, 144> context_ {}, input_context_ {}, target_ {};
    std::array<float, 720> bank_ {}; // idle, forward, backward, left, right; XYZW
    std::array<float, 2304> output_ {};
    std::array<float, 36> standing_ {};
    std::array<float, 3> movement_ {}, facing_ {1, 0, 0};
    std::array<int32_t, 8> global_mask_ {1, 1, 1, 1, 1, 1, 1, 1};
    std::array<int32_t, 8> local_mask_ {1, 1, 1, 0, 1, 1, 1, 0};
    std::array<int32_t, 11> tokens_ {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0};
    static constexpr int valid_frames_ = 34;
    int32_t frames_ = 37, mode_ = 0;
    float speed_ = -1, height_ = -1;
    bool capture_standing_ = true;
    int last_unsupported_mode_ = -1;
    float slow_strafe_pose_weight_ = 0.f;
    std::array<float, 288> slow_strafe_targets_ {};
    bool has_slow_strafe_targets_ = false;
    std::array<float, 2> slow_fore_aft_pose_weights_ {}; // forward, backward
    bool symmetric_standing_pose_ = false;
    float progress_retiming_strength_ = 0.f;
    float progress_ramp_s_ = .3f;
    float progress_min_speed_ = .35f;
    bool turning_reference_ = false;
    bool turning_free_pose_ = false;
    bool turning_inplace_ = true;
    double turning_replan_interval_s_ = .4;
    double turning_max_yaw_rate_ = .8;
    double turning_heading_lead_s_ = 0.;
    anchor::PlannerTurnCommand turn_command_;
    anchor::PlannerTurnArms turn_arms_;
    anchor::PlannerReferenceCycle turn_cycle_;
    anchor::PlannerTranslationCycle translation_cycle_;
    bool sonic_root_spring_enabled_ = false;
    double sonic_root_speed_scale_ = 2.;

    static void SymmetrizeStandingPose(float* q) {
      // Hardware joint order. Sagittal reflection reverses roll/yaw axes,
      // while pitch and elbow/knee flexion keep their sign.
      constexpr float leg_sign[] = {1, -1, -1, 1, 1, -1};
      constexpr float arm_sign[] = {1, -1, -1, 1, -1, 1, -1};
      for (int j = 0; j < 6; ++j) {
        const float mean = .5f * (q[7 + j] + leg_sign[j] * q[7 + 6 + j]);
        q[7 + j] = mean;
        q[7 + 6 + j] = leg_sign[j] * mean;
      }
      for (int j = 0; j < 7; ++j) {
        const float mean = .5f * (q[7 + 15 + j] + arm_sign[j] * q[7 + 22 + j]);
        q[7 + 15 + j] = mean;
        q[7 + 22 + j] = arm_sign[j] * mean;
      }
      q[7 + 12] = 0.f; // waist yaw
      q[7 + 13] = 0.f; // waist roll; keep the captured waist pitch
    }

    static Quat ReadQuat(const float* p) { return Quat(p[6], p[3], p[4], p[5]).normalized(); }

    static void WriteQuat(float* p, const Quat& q) {
      const Quat n = q.normalized();
      p[3] = n.x();
      p[4] = n.y();
      p[5] = n.z();
      p[6] = n.w();
    }

    static Vec ReadPos(const float* p) { return Vec(p[0], p[1], p[2]); }

    static void WritePos(float* p, const Vec& v) {
      for (int j = 0; j < 3; ++j) p[j] = v[j];
    }

    static bool LoadTargetPair(const nlohmann::json& settings, const std::string& key,
                               std::array<float, 288>& targets) {
      if (!settings.contains(key)) return false;
      const auto& poses = settings.at(key);
      if (!poses.is_array() || poses.size() != 2)
        throw std::runtime_error(key + " must have shape [2, 4, 36]");
      for (int side = 0; side < 2; ++side) {
        if (!poses[side].is_array() || poses[side].size() != 4)
          throw std::runtime_error(key + " requires four 30 Hz poses per direction");
        for (int f = 0; f < 4; ++f) {
          if (!poses[side][f].is_array() || poses[side][f].size() != 36)
            throw std::runtime_error(key + " requires root XYZ/XYZW plus 29 joint angles");
          float* q = targets.data() + side * 144 + f * 36;
          for (int j = 0; j < 36; ++j) {
            q[j] = poses[side][f][j].get<float>();
            if (!std::isfinite(q[j])) throw std::runtime_error("Nonfinite " + key);
          }
          if (std::abs(Eigen::Quaternionf(q[6], q[3], q[4], q[5]).norm() - 1.f) > .001f)
            throw std::runtime_error(key + " requires unit XYZW quaternions");
        }
      }
      return true;
    }

    static float Fade(float x) {
      x = std::clamp(x, 0.f, 1.f);
      return x < .5f ? 1 - 2 * x * x : 2 * (1 - x) * (1 - x);
    }

    template <class T, size_t N> Ort::Value Tensor(std::array<T, N>& data, std::initializer_list<int64_t> shape) {
      return Ort::Value::CreateTensor<T>(memory_, data.data(), data.size(), shape.begin(), shape.size());
    }

    static void CheckCUDA(cudaError_t result) {
      if (result != cudaSuccess)
        throw std::runtime_error(std::string("MotionBricks CUDA: ") + cudaGetErrorString(result));
    }

    void InitializeTRT(const PlannerConfig& config) {
      ValidateTensorRTRuntime();
      Options options;
      options.motionbricks_planner_fp32 = true;
      options.defaultSizes = {1, 1, 1};
      std::string cache;
      CheckCUDA(cudaSetDevice(0));
      if (!ConvertONNXToTRT(options, config.model_path, cache, "motionbricks_fp32_tf32off_"))
        throw std::runtime_error("MotionBricks TensorRT conversion failed");
      trt_ = std::make_unique<TRTInferenceEngine>();
      if (!trt_->Initialize(cache, 0) || !trt_->InitInputs())
        throw std::runtime_error("MotionBricks TensorRT initialization failed");
      const std::vector<std::string> inputs = {"context_qpos", "target_qpos", "has_global_root_values",
          "has_local_root_values", "has_local_poses", "allowed_pred_num_tokens"};
      const std::vector<std::string> outputs = {"pred_qpos", "pred_num_tokens", "pred_foot_contacts"};
      const std::vector<std::vector<int64_t>> shapes = {
          {1,4,36}, {1,4,36}, {1,8}, {1,8}, {1,8}, {1,11}, {1,64,36}, {1}, {1,64,4}};
      if (trt_->GetInputTensorNames().size() != inputs.size() || trt_->GetOutputTensorNames().size() != outputs.size())
        throw std::runtime_error("Unexpected MotionBricks TensorRT input/output count");
      for (size_t i = 0; i < shapes.size(); ++i) {
        const auto& name = i < 6 ? inputs[i] : outputs[i - 6];
        const auto names = i < 6 ? trt_->GetInputTensorNames() : trt_->GetOutputTensorNames();
        std::vector<int64_t> shape;
        const auto type = (i >= 2 && i <= 5) || i == 7 ? DataType::INT32 : DataType::FLOAT;
        if (std::find(names.begin(), names.end(), name) == names.end() ||
            !trt_->GetTensorShape(name, shape) || shape != shapes[i] || trt_->GetTensorDataType(name) != type)
          throw std::runtime_error("Unexpected MotionBricks TensorRT tensor contract: " + name);
      }
      // The policy still performs synchronous H2D copies on the legacy default
      // stream. A blocking planner stream makes those copies wait for the whole
      // planner inference. Keep planner work ordered on its own stream only.
      CheckCUDA(cudaStreamCreateWithFlags(&stream_.value, cudaStreamNonBlocking));
      std::cout << "[MotionBricks] TensorRT engine=" << cache << std::endl;
    }

    void CheckContract(Ort::AllocatorWithDefaultOptions& allocator) {
      const std::vector<std::string> names = {"context_qpos",          "target_qpos",     "has_global_root_values",
                                              "has_local_root_values", "has_local_poses", "allowed_pred_num_tokens"};
      const std::vector<std::vector<int64_t>> dims = {{1, 4, 36}, {1, 4, 36}, {1, 8}, {1, 8}, {1, 8}, {1, 11}};
      if (session_->GetInputCount() != 6 || session_->GetOutputCount() != 3)
        throw std::runtime_error("Expected the official MotionBricks G1 ONNX interface");
      for (size_t i = 0; i < names.size(); ++i) {
        const std::string name = session_->GetInputNameAllocated(i, allocator).get();
        auto found = std::find(names.begin(), names.end(), name);
        if (found == names.end()) throw std::runtime_error("Unknown MotionBricks input: " + name);
        size_t k = found - names.begin();
        auto type = session_->GetInputTypeInfo(i);
        auto info = type.GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        if (!shape.empty() && shape[0] == -1) shape[0] = 1;
        if (shape != dims[k] || info.GetElementType() !=
                                    (k < 2 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32))
          throw std::runtime_error("Invalid MotionBricks input shape/type: " + name);
      }
    }
  public:
    LocomotionPlannerMotionBricks(Ort::Env& env, Ort::AllocatorWithDefaultOptions& allocator,
                                   const PlannerConfig& config, bool use_tensorrt = false)
      : LocomotionPlannerBase(config) {
      if (use_tensorrt) InitializeTRT(config);
      else {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        session_ = std::make_unique<Ort::Session>(env, config.model_path.c_str(), options);
        CheckContract(allocator);
      }
      auto bank = cnpy::npy_load(config.model_path + ".targets.npy");
      if (bank.shape != std::vector<size_t>({5, 4, 36}) || bank.word_size != sizeof(float) || bank.fortran_order)
        throw std::runtime_error("Invalid MotionBricks target bank; run export_motionbricks_g1.py");
      std::copy_n(bank.data<float>(), bank_.size(), bank_.begin());
      if (!std::all_of(bank_.begin(), bank_.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Nonfinite MotionBricks target bank");
      std::ifstream tuning(config.model_path + ".locomotion.json");
      if (tuning) {
        const auto settings = nlohmann::json::parse(tuning);
        symmetric_standing_pose_ = settings.value("symmetric_standing_pose", false);
        turn_cycle_.Configure(settings);
        turn_arms_.Configure(settings);
        translation_cycle_.Configure(settings);
        if(settings.contains("sonic_root_spring")) {
          const auto& spring=settings.at("sonic_root_spring");
          sonic_root_spring_enabled_=spring.value("enabled",false);
          sonic_root_speed_scale_=spring.value("speed_scale",2.);
          if(!std::isfinite(sonic_root_speed_scale_) || sonic_root_speed_scale_<.5 || sonic_root_speed_scale_>2.5)
            throw std::runtime_error("Invalid SONIC root spring speed scale");
          std::cout << "[MotionBricks SONIC root spring] enabled=" << sonic_root_spring_enabled_
                    << " speed_scale=" << sonic_root_speed_scale_ << " target_and_output=1 phase_from_root=1" << std::endl;
        }
        turning_reference_ = settings.value("turning_reference", false);
        turning_free_pose_ = settings.value("turning_free_pose", false);
        turning_inplace_ = settings.value("turning_inplace", true);
        turning_replan_interval_s_ = settings.value("turning_replan_interval_s", .4);
        turning_max_yaw_rate_ = settings.value("turning_max_yaw_rate_rad_s", .8);
        turning_heading_lead_s_ = settings.value("turning_heading_lead_s", 0.);
        if (!std::isfinite(turning_replan_interval_s_) || turning_replan_interval_s_<.2 ||
            turning_replan_interval_s_>.8 || !std::isfinite(turning_max_yaw_rate_) ||
            turning_max_yaw_rate_<.1 || turning_max_yaw_rate_>1.5 ||
            !std::isfinite(turning_heading_lead_s_) || turning_heading_lead_s_<0 || turning_heading_lead_s_>1.2 ||
            (turning_reference_ && turning_replan_interval_s_<
                (config_.tuning.blend_frames+config_.motion_look_ahead_steps)*.02))
          throw std::runtime_error("Invalid MotionBricks turning reference configuration");
        progress_retiming_strength_ = settings.value("lateral_progress_retiming_strength", 0.f);
        progress_ramp_s_ = settings.value("lateral_progress_ramp_s", .3f);
        progress_min_speed_ = settings.value("lateral_progress_min_speed_mps", .35f);
        if(!std::isfinite(progress_min_speed_) || progress_min_speed_<.1f || progress_min_speed_>.8f)
          throw std::runtime_error("Invalid lateral progress minimum speed");
        if (!std::isfinite(progress_retiming_strength_) || progress_retiming_strength_<0.f ||
            progress_retiming_strength_>1.f || !std::isfinite(progress_ramp_s_) ||
            progress_ramp_s_<.1f || progress_ramp_s_>.8f)
          throw std::runtime_error("Invalid lateral progress retiming settings");
        slow_strafe_pose_weight_ = settings.at("slow_strafe_pose_weight").get<float>();
        if (!std::isfinite(slow_strafe_pose_weight_) || slow_strafe_pose_weight_ < 0.f || slow_strafe_pose_weight_ > 1.f)
          throw std::runtime_error("slow_strafe_pose_weight must be in [0, 1]");
        const float common_weight = settings.value("slow_fore_aft_pose_weight", 0.f);
        if (!std::isfinite(common_weight) || common_weight < 0.f || common_weight > 1.f)
          throw std::runtime_error("slow_fore_aft_pose_weight must be in [0, 1]");
        const char* weight_keys[] = {"slow_forward_pose_weight", "slow_backward_pose_weight"};
        for (int i = 0; i < 2; ++i) {
          slow_fore_aft_pose_weights_[i] = settings.value(weight_keys[i], common_weight);
          if (!std::isfinite(slow_fore_aft_pose_weights_[i]) || slow_fore_aft_pose_weights_[i] < 0.f ||
              slow_fore_aft_pose_weights_[i] > 1.f)
            throw std::runtime_error(std::string(weight_keys[i]) + " must be in [0, 1]");
        }
        has_slow_strafe_targets_ = LoadTargetPair(settings, "slow_strafe_targets", slow_strafe_targets_);
        std::cout << "[MotionBricks] Slow strafe pose weight: " << slow_strafe_pose_weight_ << std::endl;
        if (has_slow_strafe_targets_)
          std::cout << "[MotionBricks] Mode 1 uses calibrated slow left/right target poses." << std::endl;
        std::cout << "[MotionBricks] Slow forward/backward pose weights: "
                  << slow_fore_aft_pose_weights_[0] << "/" << slow_fore_aft_pose_weights_[1] << std::endl;
        if (symmetric_standing_pose_)
          std::cout << "[MotionBricks] Standing target uses mirrored joint pairs; captured context is preserved." << std::endl;
      }
      std::cout << "[MotionBricks] G1 FP32, " << (trt_ ? "TensorRT GPU (TF32 off)" : "ONNX Runtime CPU")
                << "; modes 0/1/2, speed capped at 0.8 m/s. "
                   "Other modes stop; height/seed commands are not supported."
                << std::endl;
    }

    bool InitializeSpecific() override {
      capture_standing_ = true;
      turn_command_.Reset();
      turn_cycle_.Reset();
      translation_cycle_.Reset();
      context_.fill(0);
      output_.fill(0);
      return true;
    }

    void ObserveCommandHeading(const std::array<double,3>& facing, double dt) override {
      if (turning_reference_)
        turn_command_.Update(std::atan2(facing[1],facing[0]),dt,turning_max_yaw_rate_);
      turn_cycle_.Advance(turn_command_.Rate(),dt);
    }
    void ObserveReferenceTick(std::uint64_t tick, double control_dt) override {
      translation_cycle_.AdvanceToTick(tick,control_dt);
    }
    bool FilterReplanRequest(bool requested, bool urgent) const override {
      const bool moving = mode_ != 0 && speed_ != 0 && std::hypot(movement_[0],movement_[1])>1e-6f;
      return turning_reference_ && (turning_inplace_ || moving)
          ? turn_command_.Replan(requested,urgent,turning_replan_interval_s_) : requested;
    }

    void UpdateInputTensors(int mode, float speed, float height, const std::array<float, 3>& movement,
                            const std::array<float, 3>& facing, int seed) override {
      mode_ = mode;
      speed_ = speed;
      height_ = height;
      movement_ = movement;
      facing_ = facing;
      if (seed != -1) current_random_seed_ = seed;
      if (mode < 0 || mode > 2) {
        if (last_unsupported_mode_ != mode) {
          std::cerr << "[MotionBricks] Unsupported mode " << mode << "; commanding standstill." << std::endl;
          last_unsupported_mode_ = mode;
        }
        mode_ = 0;
      }
    }

    void RunInference() override {
      // The base class supplies WXYZ and hardware/MuJoCo joint order. G1 uses XYZW.
      for (int f = 0; f < 4; ++f) {
        const float* c = context_.data() + 36 * f;
        float* p = input_context_.data() + 36 * f;
        std::copy_n(c, 36, p);
        p[3] = c[4];
        p[4] = c[5];
        p[5] = c[6];
        p[6] = c[3];
      }
      const float* last = input_context_.data() + 108;
      if (capture_standing_) {
        std::copy_n(last, 36, standing_.begin());
        if (symmetric_standing_pose_) SymmetrizeStandingPose(standing_.data());
        capture_standing_ = false;
      }
      const Vec start = ReadPos(last);
      const Vec forward = ReadQuat(last) * Vec::UnitX();
      const float yaw = std::atan2(forward.y(), forward.x());
      const Quat align(Eigen::AngleAxisf(yaw, Vec::UnitZ()));
      const Vec origin(start.x(), start.y(), 0);
      const float face_norm = std::hypot(facing_[0], facing_[1]);
      const float desired_yaw = face_norm > 1e-6f ? std::atan2(facing_[1], facing_[0]) : yaw;
      const Quat desired(Eigen::AngleAxisf(desired_yaw, Vec::UnitZ()));
      const float move_norm = std::hypot(movement_[0], movement_[1]);
      float speed =
          mode_ == 0 || move_norm < 1e-6f ? 0.f : std::clamp(speed_ < 0 ? (mode_ == 1 ? .2f : .8f) : speed_, 0.f, .8f);
      const Vec velocity =
          move_norm < 1e-6f ? Vec::Zero().eval() : Vec(movement_[0], movement_[1], 0) * (speed / move_norm);
      const Vec relative = desired.conjugate() * velocity;
      const float turn_rate = turning_reference_ && (turning_inplace_ || speed>1e-6f) && turn_command_.Active() ? turn_command_.Rate() : 0.f;
      // This optional profile addresses fast lateral motion. Preserve the
      // existing 0.2 m/s slow-step behavior rather than extrapolating the fix.
      const bool retime_lateral=progress_retiming_strength_>0.f && speed>=progress_min_speed_ &&
          std::abs(relative.y())>2.f*std::abs(relative.x());
      Vec initial_velocity=(ReadPos(input_context_.data()+108)-ReadPos(input_context_.data()))*10.f;
      initial_velocity.z()=0.f;
      if (initial_velocity.norm()>.8f) initial_velocity*=.8f/initial_velocity.norm();
      // Blend neighboring cardinal targets with the neutral pose at low speeds.
      float weights[5] = {1, 0, 0, 0, 0};
      if (speed > 0) {
        const float sum = std::abs(relative.x()) + std::abs(relative.y());
        weights[relative.x() >= 0 ? 1 : 2] = std::abs(relative.x()) / sum;
        weights[relative.y() >= 0 ? 3 : 4] = std::abs(relative.y()) / sum;
        weights[0] = 0;
      }
      const bool cycle_active=turn_cycle_.Prepare(speed<1e-6f?turn_rate:0.f,last);
      // Optional fore/aft/translation experiment. Existing dedicated turn
      // cycles retain their own trajectories. STOP/PAUSE remain control actions.
      const bool sonic_active=sonic_root_spring_enabled_ && turn_rate==0.f && !cycle_active;
      anchor::PlannerSonicRootSpring sonic_path;
      if(sonic_active) {
        const double previous_yaw=anchor::PlannerSonicRootSpring::Yaw(ReadQuat(input_context_.data()+72).cast<double>());
        const double yaw_rate=std::remainder(double(yaw)-previous_yaw,2*M_PI)*30.;
        sonic_path.SetState(start.head<2>().cast<double>(),initial_velocity.head<2>().cast<double>(),
                            yaw,yaw_rate,velocity.head<2>().cast<double>(),desired_yaw,sonic_root_speed_scale_);
      }
      const bool translation_active=translation_cycle_.Prepare(velocity.head<2>().cast<double>(),desired_yaw,last,initial_velocity.head<2>().cast<double>(),turn_rate==0.f,sonic_active?&sonic_path:nullptr);
      constexpr float horizon = 33.f / 30.f; // 10 tokens, remove 3 frames at each end.
      for (int f = 0; f < 4; ++f) {
        float* p = target_.data() + 36 * f;
        std::copy(standing_.begin(), standing_.end(), p);
        for (int b = 1; b < 5; ++b) {
          const float* first = bank_.data() + b * 144;
          if (mode_ == 1 && b >= 3 && has_slow_strafe_targets_)
            first = slow_strafe_targets_.data() + (b - 3) * 144;
          const float* pose = first + f * 36;
          const float* end = first + 108;
          float sample_speed = std::hypot(end[0] - first[0], end[1] - first[1]) * 10;
          float blend = weights[b] * std::clamp(speed / std::max(sample_speed, .1f), 0.f, 1.f);
          p[2] += blend * (pose[2] - standing_[2]);
          // Slow steps need a finite swing pose even at small root speeds.
          // Keep the original height scaling; lowering the entire root with a
          // fast strafe sample caused crouching and backward drift in simulation.
          if (mode_ == 1 && b >= 3)
            blend = std::max(blend, weights[b] * slow_strafe_pose_weight_ * std::clamp(speed / .2f, 0.f, 1.f));
          if (mode_ == 1 && b <= 2)
            blend = std::max(blend, weights[b] * slow_fore_aft_pose_weights_[b - 1] * std::clamp(speed / .2f, 0.f, 1.f));
          for (int j = 7; j < 36; ++j) p[j] += blend * (pose[j] - standing_[j]);
        }
        // Four root positions encode both the target displacement and velocity.
        p[0] = start.x() + velocity.x() * (horizon + f / 30.f);
        p[1] = start.y() + velocity.y() * (horizon + f / 30.f);
        if (retime_lateral) {
          for(int j=0;j<2;++j)
            p[j]=start[j]+anchor::RampDisplacement(initial_velocity[j],velocity[j],horizon+f/30.f,progress_ramp_s_);
        }
        if(cycle_active)turn_cycle_.Condition(p,horizon+f/30.f);
        WriteQuat(p, desired);
        if (turn_rate != 0.f) {
          const float t=horizon+f/30.f;
          // Match the root arc's terminal tangent to the terminal facing.
          const Vec initial_arc_velocity=Eigen::AngleAxisf(
              turn_rate*(turning_heading_lead_s_-horizon),Vec::UnitZ())*velocity;
          const auto delta=anchor::TurnDisplacement(initial_arc_velocity.x(),initial_arc_velocity.y(),turn_rate,t);
          p[0]=start.x()+delta[0]; p[1]=start.y()+delta[1];
          WriteQuat(p,Quat(Eigen::AngleAxisf(desired_yaw+turn_rate*(turning_heading_lead_s_+f/30.f),Vec::UnitZ())));
        }
        if(cycle_active) {turn_cycle_.TiltTarget(p,horizon+f/30.f);turn_cycle_.RootTarget(p,horizon+f/30.f);}
        if(translation_active)translation_cycle_.Condition(p,horizon+f/30.f);
        if(sonic_active)sonic_path.Apply(p,horizon+f/30.f,false);
      }
      if (turning_reference_) {
        std::cout << "[MotionBricks turning] rate=" << turn_rate
                  << " interval=" << turning_replan_interval_s_ << std::endl;
        turn_command_.Applied();
      }
      // Keep a copy in the base class's coordinates for endpoint correction.
      const auto target_world = target_;
      auto pose_mask = global_mask_;
      const bool free_turn_pose = turning_free_pose_ && turn_rate != 0.f && !cycle_active;
      if (free_turn_pose) std::fill(pose_mask.begin()+4,pose_mask.end(),0);
      for (auto* token : {&input_context_, &target_})
        for (int f = 0; f < 4; ++f) {
          float* p = token->data() + 36 * f;
          WritePos(p, align.conjugate() * (ReadPos(p) - origin));
          WriteQuat(p, align.conjugate() * ReadQuat(p));
        }
      const char* names[] = {"context_qpos", "target_qpos", "has_global_root_values",
          "has_local_root_values", "has_local_poses", "allowed_pred_num_tokens"};
      if (trt_) {
        trt_->SetInputDataAsync(names[0], input_context_.data(), input_context_.size(), stream_.value);
        trt_->SetInputDataAsync(names[1], target_.data(), target_.size(), stream_.value);
        trt_->SetInputDataAsync(names[2], global_mask_.data(), global_mask_.size(), stream_.value);
        trt_->SetInputDataAsync(names[3], local_mask_.data(), local_mask_.size(), stream_.value);
        trt_->SetInputDataAsync(names[4], pose_mask.data(), pose_mask.size(), stream_.value);
        trt_->SetInputDataAsync(names[5], tokens_.data(), tokens_.size(), stream_.value);
        if (!trt_->Enqueue(stream_.value)) throw std::runtime_error("MotionBricks TensorRT enqueue failed");
        trt_->GetOutputDataAsync("pred_qpos", raw_.data(), raw_.size(), stream_.value);
        trt_->GetOutputDataAsync("pred_num_tokens", &predicted_tokens_, 1, stream_.value);
        trt_->GetOutputDataAsync("pred_foot_contacts", contacts_.data(), contacts_.size(), stream_.value);
        CheckCUDA(cudaStreamSynchronize(stream_.value));
      } else {
        std::vector<Ort::Value> inputs;
        inputs.push_back(Tensor(input_context_, {1, 4, 36}));
        inputs.push_back(Tensor(target_, {1, 4, 36}));
        inputs.push_back(Tensor(global_mask_, {1, 8}));
        inputs.push_back(Tensor(local_mask_, {1, 8}));
        inputs.push_back(Tensor(pose_mask, {1, 8}));
        inputs.push_back(Tensor(tokens_, {1, 11}));
        const char* outputs[] = {"pred_qpos", "pred_num_tokens", "pred_foot_contacts"};
        auto result = session_->Run(Ort::RunOptions {nullptr}, names, inputs.data(), 6, outputs, 3);
        if (result[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>({1,64,36}) ||
            result[1].GetTensorTypeAndShapeInfo().GetElementCount() != 1 ||
            result[2].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>({1,64,4}))
          throw std::runtime_error("Unexpected MotionBricks output shape");
        std::copy_n(result[0].GetTensorData<float>(), raw_.size(), raw_.begin());
        predicted_tokens_ = result[1].GetTensorData<int32_t>()[0];
        std::copy_n(result[2].GetTensorData<float>(), contacts_.size(), contacts_.begin());
      }
      if (predicted_tokens_ != 10) throw std::runtime_error("Unexpected MotionBricks output token count");
      const float* raw = raw_.data();
      if (!std::all_of(raw, raw + 40 * 36, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("MotionBricks generated nonfinite poses");
      constexpr float taps[] = {-.0465f, .0639f, .2827f, .3998f, .2827f, .0639f, -.0465f};
      for (int f = 0; f < valid_frames_; ++f) {
        float* p = output_.data() + (f + 3) * 36;
        std::copy_n(raw + (f + 3) * 36, 36, p);
        Vec pos = Vec::Zero();
        for (int t = 0; t < 7; ++t) pos += taps[t] * ReadPos(raw + (f + t) * 36);
        WritePos(p, align * pos + origin);
        WriteQuat(p, align * ReadQuat(p));
      }
      std::array<float, 36> first {}, end {}, context_last {};
      std::copy_n(output_.data() + 108, 36, first.begin());
      std::copy_n(output_.data() + (frames_ - 1) * 36, 36, end.begin());
      std::copy_n(context_.data() + 108, 36, context_last.begin());
      context_last[3] = context_[112];
      context_last[4] = context_[113];
      context_last[5] = context_[114];
      context_last[6] = context_[111];
      const Quat delta0 = ReadQuat(first.data()).conjugate() * ReadQuat(context_last.data());
      const Quat delta1 = ReadQuat(end.data()).conjugate() * ReadQuat(target_world.data());
      for (int f = 0; f < valid_frames_; ++f) {
        float* p = output_.data() + 36 * (f + 3);
        const float w = float(f) / (valid_frames_ - 1);
        WritePos(p, ReadPos(p) + (ReadPos(context_last.data()) - ReadPos(first.data())) * (1 - w) +
                        (ReadPos(target_world.data()) - ReadPos(end.data())) * w);
        Quat q = ReadQuat(p) * Quat::Identity().slerp(1 - w, delta0) * Quat::Identity().slerp(w, delta1);
        for (int j = 7; j < 36; ++j)
          p[j] += (context_last[j] - first[j]) * Fade(f / 9.f) +
                  (free_turn_pose ? 0.f : (target_world[j] - end[j]) * Fade((valid_frames_ - 1 - f) / 9.f));
        q.normalize();
        p[3] = q.w();
        p[4] = q.x();
        p[5] = q.y();
        p[6] = q.z();
      }
      if(cycle_active)for(int f=0;f<valid_frames_;++f) {
        turn_cycle_.Guide(output_.data()+36*(f+3),f/30.);
        turn_cycle_.RootGuide(output_.data()+36*(f+3),f/30.);
      }
      if(translation_active)for(int f=0;f<valid_frames_;++f)translation_cycle_.Guide(output_.data()+36*(f+3),f/30.);
      if(turn_rate!=0.f)for(int f=0;f<valid_frames_;++f)
        turn_arms_.Guide(output_.data()+36*(f+3),context_last.data(),f/30.);
      if (retime_lateral && !translation_active) {
        const float initial_speed=initial_velocity.head<2>().dot(velocity.head<2>()/speed);
        const bool applied=anchor::RetimePlanarProgress(output_.data()+108,valid_frames_,1.f/30.f,
            velocity.head<2>(),initial_speed,progress_ramp_s_,progress_retiming_strength_);
        std::cout << "[MotionBricks progress] applied=" << applied
                  << " initial_speed=" << initial_speed << " command=" << speed << std::endl;
      }
      // Apply AFTER endpoint correction and cycle guidance: both the model's
      // target and the actually delivered planar root follow the same spring.
      if(sonic_active)for(int f=0;f<valid_frames_;++f)
        sonic_path.Apply(output_.data()+36*(f+3),f/30.,true);
      // The deploy base timestamps output at the FIRST context frame. Keep its
      // first three frames, then append the corrected motion starting at frame 3.
      std::copy_n(context_.data(), 108, output_.data());
    }

    // Raw outputs are exposed for backend numerical acceptance before endpoint correction.
    const auto& GetRawQpos() const { return raw_; }
    // Acceptance diagnostics only; these buffers are the actual backend inputs.
    const auto& GetBackendContext() const { return input_context_; }
    const auto& GetBackendTarget() const { return target_; }
    const auto& GetRawContacts() const { return contacts_; }
    int32_t GetRawTokenCount() const { return predicted_tokens_; }

    float* GetContextBuffer() override { return context_.data(); }

    int32_t GetNumPredFrames() override { return frames_; }

    const float* GetMujocoQposBuffer() override { return output_.data(); }

    float* GetMovementDirectionValues() override { return movement_.data(); }

    float* GetFacingDirectionValues() override { return facing_.data(); }

    float GetTargetVelValue() override { return speed_; }

    float GetHeightValue() override { return height_; }

    int32_t GetRandomSeedValue() override { return current_random_seed_; }

    int32_t GetModeValue() override { return mode_; }
};
#endif
