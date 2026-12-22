// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

/**
 * @file g1_deploy_onnx_ref.cpp
 * @brief Main application: deploys an RL locomotion policy on the Unitree G1 robot.
 *
 * This single-file application contains:
 *
 *   - **G1Deploy** class – the top-level controller that wires together all
 *     sub-systems (input, output, policy, encoder, planner, hands).
 *   - **main()** – CLI argument parser and run-loop.
 *
 * ## Threading Model
 *
 * Four real-time threads are created by the Unitree SDK's
 * `CreateRecurrentThreadEx`:
 *
 *   Thread           | Rate     | Method              | Responsibility
 *   -----------------|----------|---------------------|-------------------------------
 *   Input            | 100 Hz   | G1Deploy::Input     | Poll input interface, handle commands.
 *   Control          | 50 Hz    | G1Deploy::Control   | Gather obs, run policy, compute motor targets.
 *   Planner          | 10 Hz    | G1Deploy::Planner   | Re-plan locomotion trajectory.
 *   Command Writer   | 500 Hz   | G1Deploy::LowCommandWriter | Publish motor commands via DDS.
 *
 * ## Control-Loop State Machine (ProgramState)
 *
 *   INIT → WAIT_FOR_CONTROL → CONTROL
 *
 *   - **INIT**: Wait for a valid LowState message from the robot.
 *   - **WAIT_FOR_CONTROL**: Robot is ready; wait for operator "start" signal.
 *   - **CONTROL**: Active policy execution – gather observations, infer actions,
 *     write motor commands.  Exits on operator "stop" or error.
 *
 * ## CLI Arguments (selected)
 *
 *   Flag                  | Description
 *   ----------------------|------------
 *   --network             | DDS network interface (e.g. "eth0")
 *   --model               | Path to the policy ONNX model
 *   --motion-data         | Directory of pre-loaded reference motions
 *   --obs-config          | Observation config YAML
 *   --encoder-model       | Encoder ONNX model (for token_state)
 *   --planner-model       | Locomotion planner ONNX model
 *   --input-type          | keyboard / gamepad / zmq / ros2 / interface_manager / gamepad_manager / zmq_manager
 *   --output-type         | zmq / ros2 / all
 *   --disable-crc-check   | Skip CRC validation (for MuJoCo sim)
 *   --planner-fp16        | Use FP16 for planner TensorRT engine
 *   --policy-fp16         | Use FP16 for policy TensorRT engine
 */
#include "runtime_version.hpp"
#include "feedback_model_contract.hpp"
#include "motor_command_safety.hpp"
#include <cmath>
#include <cctype>
#include <set>
#include <string_view>
#include <nlohmann/json.hpp>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <pthread.h>
#include <sched.h>
#include <array>
#include <vector>
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include <cstring>
#include <functional>
#include <filesystem>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <atomic>
#include <cstdlib>
#include "deployment_runtime.hpp"
#include <thread>

// Google Logger
#include <glog/logging.h>

// DDS
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

// IDL
#include <unitree/idl/hg/IMUState_.hpp>
#include <unitree/idl/hg/BmsState_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

// TRTInference
#include <TRTInference/InferenceEngine.h>
#include <TRTInference/picosha2.h>

// ONNX
#include <onnxruntime_cxx_api.h>

// Motion Data Reader
#include "../include/motion_data_reader.hpp"

// Math utilities
#include "../include/math_utils.hpp"
#include "../include/fk.hpp"
#include "../include/sparse_observation.hpp"
#include "../include/planner_idle_hold.hpp"

// Observation configuration
#include "../include/observation_config.hpp"
#include "../include/feedback_deployment.hpp"

// Token-space easing across a motion-token source change (DAgger handover)
#include "../include/token_source_blender.hpp"

// New Planner Classes
#include "../include/locomotion_planner.hpp"
#include "../include/locomotion_planner_tensorrt.hpp"
#include "../include/locomotion_planner_motionbricks.hpp"
#include "../include/planner_foot_separation.hpp"
#include "../include/input_interface/managed_planner.hpp"

// Utility classes
#include "../include/utils.hpp"

// Robot parameters
#include "../include/robot_parameters.hpp"
#include "../include/policy_parameters.hpp"

// Input interface and input handlers
#include "../include/input_interface/keyboard_handler.hpp"
#include "../include/input_interface/gamepad.hpp"
#include "../include/input_interface/zmq_endpoint_interface.hpp"
#include "../include/input_interface/interface_manager.hpp"
#include "../include/input_interface/gamepad_manager.hpp"
#include "../include/input_interface/zmq_manager.hpp"

// Output interface and output handlers
#include "../include/output_interface/output_interface.hpp"

// Optional ROS2 input handler
#if HAS_ROS2
#include "../include/input_interface/ros2_input_handler.hpp"
#include "../include/output_interface/ros2_output_handler.hpp"
#endif

#include "../include/output_interface/zmq_output_handler.hpp"

#include <cuda_runtime.h>
#include "../include/state_logger.hpp"
#include <filesystem>

// Encoder
#include "../include/encoder.hpp"

// Control policy
#include "../include/control_policy.hpp"

// Dex3 hands
#include "../include/dex3_hands.hpp"

// Error monitor
#include "../include/error_monitor.hpp"

#include "audio_thread/audio_thread.hpp"

// DDS
using namespace unitree::common;
using namespace unitree::robot;
using namespace unitree_hg::msg::dds_;

using SparseRootLocalizationState = unitree_go::msg::dds_::SportModeState_;



/**
 * @class G1Deploy
 * @brief Top-level controller that orchestrates the entire G1 deployment pipeline.
 *
 * Owns and wires together:
 *  - InputInterface (keyboard / gamepad / ZMQ / ROS2 / managers)
 *  - PolicyEngine (TensorRT control policy)
 *  - EncoderEngine (optional TensorRT observation encoder)
 *  - LocomotionPlannerBase (optional TensorRT locomotion planner)
 *  - Dex3Hands (optional Dex3 hand controller)
 *  - StateLogger (ring buffer + CSV persistence)
 *  - OutputInterface(s) (ZMQ / ROS2 state publishers)
 *  - MotionDataReader (pre-loaded reference motions)
 *
 * Four real-time threads handle Input (100 Hz), Control (50 Hz),
 * Planner (10 Hz), and Command Writing (500 Hz).
 */
class G1Deploy {
  private:
    /// State machine for the control loop lifecycle.
    enum class ProgramState { INIT, WAIT_FOR_CONTROL, CONTROL };
    
    // =========================================================================
    // Core timing, mode, and counters
    // =========================================================================
    double time_;          ///< Elapsed time since start (used during INIT ramp-up).
    double publish_dt_;    ///< Command writer period (500 Hz = 0.002 s).
    double control_dt_;    ///< Control loop period  (50 Hz = 0.02 s).
    double planner_dt_;    ///< Planner loop period  (10 Hz = 0.1 s).
    double input_dt_;      ///< Input poll period    (100 Hz = 0.01 s).
    double duration_;      ///< Duration of the INIT ramp-up to default pose (3 s).
    int counter_;          ///< General-purpose tick counter.
    Mode mode_pr_;         ///< Ankle control mode (series PR vs. parallel AB).
    std::atomic<uint8_t> mode_machine_; ///< Robot variant code received from LowState.
    bool managed_control_ = false;
    std::atomic<bool> takeover_confirmed_{false};
    std::atomic<bool> stop_started_{false};
    static_assert(std::atomic<const char*>::is_always_lock_free);
    std::atomic<const char*> writer_fault_reason_{nullptr}; // Static literals only; never log in the writer.
    motor_safety::WriterWatchdog writer_watchdog_; // Only the writer accesses this latch.
    
    // =========================================================================
    // Input interface and buffered input data
    // =========================================================================
    std::unique_ptr<InputInterface> input_interface_;
    
    // Buffered input data (the real data to the policy engine)
    // has_*_data_ flags indicate whether the getter returned valid buffered data (true) or defaults (false)
    bool has_vr_3point_data_ = false;
    std::array<double, 9> vr_3point_position_buffer_;
    std::array<double, 12> vr_3point_orientation_buffer_;
    std::array<double, 3> vr_3point_compliance_buffer_;
    bool has_vr_5point_data_ = false;
    std::array<double, 15> vr_5point_position_buffer_;
    std::array<double, 20> vr_5point_orientation_buffer_;
    bool has_left_hand_data_ = false;
    bool has_right_hand_data_ = false;
    std::array<double, 7> left_hand_joint_buffer_;
    std::array<double, 7> right_hand_joint_buffer_;
    bool has_upper_body_data_ = false;
    std::array<double, 17> upper_body_joint_positions_buffer_;
    std::array<double, 17> upper_body_joint_velocities_buffer_;
    std::vector<double> token_state_data_;  // Token buffer (size from config)
    
    // =========================================================================
    // Motion data, current motion, and recording
    // =========================================================================
    // Motion data reader and current motion
    MotionDataReader motion_reader_;
    
    // Current motion and frame (using shared_ptr for thread safety)
    std::shared_ptr<const MotionSequence> current_motion_ = nullptr;
    int current_frame_ = 0;
    int saved_frame_for_observation_window_ = 0; // for observation window
    std::mutex current_motion_mutex_; // for current motion and frame synchronization
    
    // =========================================================================
    // Local motion planner and movement state
    // =========================================================================
    // New unified planner interface
    std::string planner_path;
    std::unique_ptr<Ort::Env> planner_ort_env_;
    std::unique_ptr<Ort::AllocatorWithDefaultOptions> planner_ort_allocator_;
    std::unique_ptr<LocomotionPlannerBase> planner_;
    PlannerTuning planner_tuning_;
    SparseHumanWindow sparse_planner_window_;
    bool sparse_planner_active_ = false;
    PlannerStandMeasurement planner_stand_measurement_;
    PlannerIdleHold planner_idle_hold_;
    PlannerHeadingLead planner_heading_lead_;
    SparseHumanWindow planner_canonical_stand_;
    std::array<double,3> planner_idle_previous_facing_ = {1.,0.,0.};
    std::shared_ptr<MotionSequence> planner_motion_;
    
    // Movement momentum system
    MovementState last_movement_state_ = MovementState(static_cast<int>(LocomotionMode::IDLE), {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -1.0f, -1.0f);
    float replan_interval_running_ = 0.1;
    float replan_interval_crawling_ = 0.2;
    float replan_interval_boxing_ = 1.0;
    float replan_interval_ = 1.0;
    float replan_interval_counter_ = 0.0f;

    // Idle-mode error-based readaptation with double-threshold state machine.
    // States: IDLE (do nothing), ADAPTING (toward robot state), RECOVERING (toward planner target).
    // Each state has a trigger threshold (enter) and stop threshold (exit).
    enum class IdleReadaptState { IDLE, ADAPTING, RECOVERING };
    std::array<double, 29> idle_readapt_original_targets_{};
    bool idle_readapt_stored_ = false;
    IdleReadaptState idle_readapt_state_ = IdleReadaptState::IDLE;
    static constexpr double kAdaptTrigger  = 0.10;   // rad: start adapting
    static constexpr double kAdaptStop     = 0.05;   // rad: stop adapting → IDLE
    static constexpr double kRecoverTrigger = 0.045;  // rad: start recovering

    // --- Smooth policy fade-in on play onset (Execute) -----------------------
    // When operator_state.play goes false→true (operator presses Execute), the
    // policy's first commanded q_target can be far from the robot's current
    // standing pose: the streamed motion's frame 0 (≈ the VLA/default token pose)
    // need not match where the robot actually stands, so the robot jumps. To
    // remove the jump we capture the measured joint pose at the play edge and,
    // for kSmoothStartSecs, blend q_target from that measured pose into the raw
    // policy output (smoothstep easing). Re-arms on every false→true edge, so a
    // pause→resume also fades in cleanly. Set kSmoothStartSecs = 0 to disable.
    static constexpr double kSmoothStartSecs = 1.0;  // fade-in duration on Execute
    // VLA engage/disengage is detected as edges of is_using_encoder_: it flips false
    // when external relay tokens take over (VLA engaged) and back true when they stop
    // (VLA paused/disengaged). These edges occur ONLY in the VLA deploy (teleop keeps
    // is_using_encoder_ == true), so they need no extra gate. Init true = matches the
    // VLA startup state (encoder file loaded), so no spurious edge before the first token.
    // Fallback only: on Pause the whole-body token easing (token_blender_) is
    // the smoothing, and this q_target fade is skipped. It still runs if that
    // easing could not engage — see the disengage branch in CreatePolicyCommand.
    static constexpr double kPauseSettleSecs = 1.5;  // ease-to-SONIC-standing duration on Pause
    bool prev_using_encoder_ = true;
    int  play_blend_idx_   = -1;   // frame index within fade; -1 = inactive
    int  play_blend_total_ = 0;    // total fade frames
    std::array<double, G1_NUM_MOTOR> play_blend_q_start_{};  // measured pose (hw order) at edge


    // =========================================================================
    // Low-level robot I/O buffers, channels, and threads
    // =========================================================================
    // Packet validation only. Simulation and scheduling are independent.
    bool disable_crc_check_ = false;
    bool simulation_ = false;
    std::string simulation_backend_;
    bool allow_non_realtime_ = false;
    
    bool reinitialize_heading_ = true;
    bool report_temperature_ = false;
    std::string pending_tts_;  // One-shot TTS message, consumed by GatherInputInterfaceData()

    // Per-motor high temperature hysteresis (enter at >= 90, exit at < 85)
    std::array<bool, G1_NUM_MOTOR> motor_high_temp_ = {};
    static constexpr int16_t HIGH_TEMP_ENTER = 90;
    static constexpr int16_t HIGH_TEMP_EXIT = 85;
    bool high_temp_warning_ = false;
    std::string high_temp_message_;

    std::array<double, 4> init_ref_data_root_rot_array_;

    DataBuffer<LowState_> low_state_buffer_;
    DataBuffer<BmsState_> bms_state_buffer_;
    DataBuffer<MotorCommand> motor_command_buffer_;
    DataBuffer<IMUState_> imu_torso_buffer_;
    DataBuffer<SparseRootLocalizationState> sparse_root_localization_buffer_;
    DataBuffer<HeadingState> heading_state_buffer_;
    DataBuffer<MovementState> movement_state_buffer_;
    
    ChannelPublisherPtr<LowCmd_> lowcmd_publisher_;
    ChannelSubscriberPtr<LowState_> lowstate_subscriber_;
    ChannelSubscriberPtr<BmsState_> bmsstate_subscriber_;
    ChannelSubscriberPtr<IMUState_> imutorso_subscriber_;
    ChannelSubscriberPtr<SparseRootLocalizationState> sparse_root_localization_subscriber_;
    ThreadPtr input_thread_ptr_, command_writer_ptr_, control_thread_ptr_, planner_thread_ptr_;
    
    // =========================================================================
    // External clients and peripheral managers
    // =========================================================================
    std::unique_ptr<unitree::robot::b2::MotionSwitcherClient> msc_;
    
    // Dex3 hands manager
    Dex3Hands dex3_hands_;
    bool hands_enabled_ = false;
    bool hybrid_input_ = false, hybrid_pose_accepted_ = false, hybrid_pose_blocked_ = false;

    // Motor error monitor (tracks fault state transitions)
    ErrorMonitor error_monitor_;

    static constexpr std::chrono::milliseconds STREAMING_DATA_ABSENT_THRESHOLD{150};
    CounterDebouncer streaming_data_absent_debouncer_{100, 500, 50, 1};
    RollingStats<1000> streaming_data_delay_rolling_stats_;
    double encoder_inference_us_ = -1.0;
    double decoder_inference_us_ = -1.0;
    std::unique_ptr<AudioThread> audio_thread_;
    
    // =========================================================================
    // Program state and last commanded actions
    // =========================================================================
    static constexpr std::chrono::milliseconds LOW_STATE_LATE_THRESHOLD{50};
    static constexpr auto LOW_STATE_ABSENT_THRESHOLD = motor_safety::kLowStateTtl;
    std::atomic<ProgramState> program_state_;
    std::array<double, G1_NUM_MOTOR> last_action;
    std::array<double, 7> last_left_hand_action;
    std::array<double, 7> last_right_hand_action;
    
    // =========================================================================
    // Logging / recording streams
    // =========================================================================
    std::unique_ptr<std::ofstream> target_motion_file_;
    std::unique_ptr<std::ofstream> planner_motion_file_;
    std::unique_ptr<std::ofstream> policy_input_file_;
    std::unique_ptr<std::ofstream> record_input_file_;
    std::unique_ptr<std::ifstream> playback_input_file_;

    // Simulation-only, bounded first-CONTROL-tick tensor snapshots. This is
    // intentionally separate from the long-running StateLogger: it captures
    // the exact float buffers consumed/produced by TensorRT and automatically
    // stops writing after debug_snapshot_tick_limit_ ticks.
    std::filesystem::path debug_snapshot_dir_;
    std::size_t debug_snapshot_tick_limit_ = 0;
    std::size_t debug_snapshot_ticks_written_ = 0;
    bool debug_snapshot_enabled_ = false;
    std::ofstream debug_encoder_input_file_;
    std::ofstream debug_token_file_;
    std::ofstream debug_decoder_input_file_;
    std::ofstream debug_raw_action_file_;
    std::ofstream debug_q_target_file_;
    std::ofstream debug_robot_state_file_;
    std::ofstream debug_sparse_observation_file_;
    std::ofstream debug_sparse_points_file_;
    std::ofstream debug_feedback_timing_file_;
    std::optional<std::chrono::steady_clock::time_point> debug_feedback_previous_tick_;

    // Motion recorders for streamed and planner_motion
    MotionRecorder zmq_motion_recorder_;
    MotionRecorder planner_motion_recorder_;
    bool enable_motion_recording_ = false;
    
    // =========================================================================
    // Initial compliance values for VR 3-point control (set from command line)
    // These are keyboard-controlled and are the ONLY source of compliance values
    // =========================================================================
    std::array<double, 3> initial_vr_3point_compliance_ = {0.5, 0.5, 0.0};
    
    // Initial max close ratio for Dex3 hands (set from command line)
    // Default 1.0 allows full closure, use --max-close-ratio to limit
    // Keyboard controls (J/K) always available for runtime adjustment
    double initial_max_close_ratio_ = 1.0;
    
    // Track if vr_3point_compliance is observed by the policy
    // If false, adjusting compliance via keyboard has no effect on the policy
    bool has_vr_3point_compliance_obs_ = false;
    
    // Independent logging counter (not affected by planner buffer cleaning)
    int logging_counter_ = 0;
    TimestampedData<LowState_> used_low_state_data_;
    TimestampedData<IMUState_> used_imu_torso_data_;

    // State logger
    std::unique_ptr<StateLogger> state_logger_;

    // Sparse Human Encoder V1 is instantiated only when its observation is
    // actually gathered, leaving every existing deploy configuration untouched.
    std::unique_ptr<RobotFK> sparse_robot_fk_;
    SparseRobotLinkIndices sparse_robot_link_indices_ = {-1, -1, -1, -1, -1};
    bool has_sparse_human_data_ = false;
    SparseHumanWindow sparse_human_window_buffer_;
    bool has_sparse_direct_data_ = false;
    SparseDirectWindow sparse_direct_window_buffer_;
    SparseStartupHold sparse_startup_hold_;
    std::optional<SparseHumanWindow> sparse_exit_hold_window_;
    bool sparse_exit_hold_pending_ = false;
    bool sparse_exit_hold_active_ = false;
    bool sparse_timing_hold_active_ = false;
    std::uint64_t sparse_timing_session_ = 0;
    // The last v6 target, converted to the world frame at the tick it was
    // current. Kept because ResetStreamedMotion() clears the v6 window on the
    // very Enter press that starts the handback, so by the time the exit hold
    // is built the target it should ease away from is already gone.
    std::optional<SparseHumanWindow> sparse_last_v6_world_window_;
    // Tick-counted ease from that target into the exit hold. Both ends are
    // world-frame, so the restoring force a hold provides is present for the
    // whole transition rather than appearing at the end of it.
    SparseHumanWindow sparse_exit_hold_blend_window_;
    std::optional<SparseHumanWindow> sparse_exit_hold_blend_from_;
    int sparse_exit_hold_blend_idx_ = -1;
    int sparse_exit_hold_blend_total_ = 0;
    SparseReferenceFrame sparse_reference_frame_ = SparseReferenceFrame::kRelocate;
    std::string sparse_root_topic_ = "rt/sparse_root_localization";
    bool sparse_global_session_initialized_ = false;
    bool previous_has_sparse_human_data_ = false;
    std::optional<std::int64_t> last_sparse_human_frame_index_;
    std::array<double, 3> sparse_human_session_origin_w_ = {0.0, 0.0, 0.0};
    std::array<double, 3> sparse_robot_session_origin_w_ = {0.0, 0.0, 0.0};
    std::atomic<std::uint64_t> sparse_root_generation_{0};
    std::optional<std::array<double, 3>> sparse_last_valid_root_position_w_;
    std::optional<SparseHumanWindow> sparse_last_effective_window_;
    std::optional<SparseHumanWindow> sparse_global_hold_window_;
    std::array<double, 3> sparse_global_hold_root_position_w_ = {0.0, 0.0, 0.0};
    std::array<double, 4> sparse_last_heading_alignment_wxyz_ = {1.0, 0.0, 0.0, 0.0};
    std::array<double, 4> sparse_global_hold_heading_alignment_wxyz_ = {1.0, 0.0, 0.0, 0.0};
    bool sparse_global_hold_session_initialized_ = false;
    std::array<double, 3> sparse_global_hold_human_session_origin_w_ = {0.0, 0.0, 0.0};
    std::array<double, 3> sparse_global_hold_robot_session_origin_w_ = {0.0, 0.0, 0.0};
    SparseRootRecoveryGate sparse_root_recovery_gate_{5};
    bool managed_root_reset_pending_ = false; // Control thread; cleared by Input's exit-hold acknowledgement.
    SparseObservationV1Diagnostics sparse_diagnostics_;
    DataBuffer<SparseObservationV1Diagnostics> sparse_diagnostics_buffer_;
    DataBuffer<anchor::feedback::FeedbackDiagnosticsSnapshot> feedback_diagnostics_buffer_;
    anchor::feedback::FeedbackDiagnosticsSnapshot feedback_diagnostics_snapshot_;
    std::uint64_t feedback_control_tick_=0;
    std::uint64_t feedback_state_index_=std::numeric_limits<std::uint64_t>::max();
    const std::string feedback_deployment_session_id_=std::to_string(getpid())+"_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    bool publish_sparse_diagnostics_ = false;
    static constexpr std::chrono::milliseconds SPARSE_ROOT_LATE_THRESHOLD{100};
    std::unique_ptr<std::ofstream> sparse_root_tracking_file_;
    
    // Output interfaces (supports multiple simultaneous outputs)
    std::vector<std::unique_ptr<OutputInterface>> output_interfaces_;

    // =========================================================================
    // Core ML components (encoder + policy) and interfaces
    // =========================================================================
    // Encoder engine
    std::string model_path;
    // Dependency outlives the encoder context (members destruct in reverse order).
    anchor::trt::CanonicalEncoderRuntime feedback_encoder_runtime_;
    std::shared_ptr<void> feedback_encoder_dependency_;
    std::unique_ptr<EncoderEngine> encoder_engine_;
    EncoderConfig encoder_config_;  // Encoder configuration from observation config
    bool feedback_deployment_ = false;
    std::string feedback_deployment_contract_;
    anchor::feedback::EncoderBackend feedback_encoder_backend_ = anchor::feedback::EncoderBackend::kCanonical;
    anchor::feedback::ErrorSource feedback_error_source_ = anchor::feedback::ErrorSource::kReconstructed;
    anchor::feedback::SparseTickCache feedback_sparse_cache_;
    std::string feedback_manifest_path_;
    std::string feedback_checkpoint_sha256_;
    std::string feedback_encoder_onnx_sha256_;
    std::string feedback_decoder_onnx_sha256_;
    std::string feedback_reference_fk_model_;
    std::string feedback_reference_fk_model_sha256_;
    double feedback_action_clip_value_ = 20.0;
    bool is_using_encoder_ = false;
    int initial_encoder_mode_ = -2;  // -2: no token state. -1: need token state but no encoder. 0,1,2,...: encoder mode.
    int last_logged_encoder_mode_ = -999;  // Track last logged mode to avoid spam
    
    // --- Token-space blending across an encoder engage/disengage ------------
    // See include/token_source_blender.hpp for why this exists: the q_target
    // fade further down only eases the upper body, so without this a DAgger
    // handover snaps the legs. Duration is a constant rather than a flag —
    // it is a smoothing detail, not an operating mode.
    // control_dt_ is declared above, so it is already initialised by the time
    // this default member initialiser runs (members init in declaration order).
    static constexpr double kTokenBlendSecs = 1.0;
    TokenSourceBlender token_blender_{kTokenBlendSecs, control_dt_};

    // Token input safety tracking
    bool first_token_received_ = false;  // True once we've received at least one token
    std::optional<std::chrono::steady_clock::time_point> last_token_time_;  // Timestamp of last token received
    static constexpr std::chrono::milliseconds TOKEN_TIMEOUT_MS{200};  // Max time between tokens before warning (200ms = 5Hz min)
    
    // Control policy
    std::unique_ptr<PolicyEngine> policy_engine_;
    
    // =========================================================================
    // Observation system configuration and runtime state
    // =========================================================================
    // Function pointer type for observation functions (returns bool for success/failure)
    // Functions read from internal state (state_logger_, current_motion_, etc.)
    // and write to the provided target buffer at the given offset
    using ObservationFunction = std::function<bool(std::vector<double>&, size_t)>;
    
    // Observation registry - single place to define all observations
    struct ObservationRegistry {
      std::string name;
      size_t dimension;
      ObservationFunction function;
      
      ObservationRegistry(const std::string& n, size_t d, ObservationFunction f) 
        : name(n), dimension(d), function(f) {}
    };
 
    // Structure for active observation function with metadata
    struct ActiveObservation {
      std::string name;
      ObservationFunction function;
      size_t offset;
      size_t dimension;
      
      ActiveObservation(const std::string& n, ObservationFunction f, size_t off, size_t dim) 
        : name(n), function(f), offset(off), dimension(dim) {}
    };
    
    // Pre-allocated observation buffers to avoid allocation in control loop
    std::vector<double> obs_buffer_;          // Policy observation buffer
    std::vector<double> encoder_obs_buffer_;  // Encoder observation buffer
    
    // Observation configuration
    std::vector<ObservationConfig> obs_config_; 
    
    // Active observation functions (validated and ready for runtime)
    std::vector<ActiveObservation> active_obs_functions_;
    
    // Active encoder observation functions (for encoder input)
    std::vector<ActiveObservation> active_encoder_obs_functions_;

    template <typename Range>
    static void WriteDebugVectorRow(
        std::ofstream& stream, std::size_t tick, const Range& values) {
      stream << tick;
      for (const auto& value : values) {
        stream << ',' << static_cast<double>(value);
      }
      stream << '\n';
    }

    static void WriteDebugVectorHeader(
        std::ofstream& stream, const std::string& prefix, std::size_t size) {
      stream << "tick";
      for (std::size_t i = 0; i < size; ++i) {
        stream << ',' << prefix << i;
      }
      stream << '\n';
    }

    static void OpenDebugSnapshotFile(
        std::ofstream& stream, const std::filesystem::path& path) {
      stream.open(path, std::ios::out | std::ios::trunc);
      if (!stream) {
        throw std::runtime_error(
            "Failed to open policy debug snapshot file: " + path.string());
      }
      stream << std::setprecision(std::numeric_limits<double>::max_digits10);
    }

    void WriteFeedbackRuntimeMetadata(std::ostream& metadata) const {
      if (!feedback_deployment_) return;
      const auto& decoder = policy_engine_->GetEngineProvenance();
      anchor::feedback::ValidateEngineCacheProvenance("decoder", decoder.path,
          decoder.file_sha256, decoder.payload_sha256, decoder.hash_header);
      metadata << "deployment_contract=" << feedback_deployment_contract_ << '\n'
               << "feedback_encoder_backend=" << anchor::trt::FeedbackEncoderBackendName(feedback_encoder_backend_) << '\n'
               << "error_source=" << anchor::feedback::ErrorSourceName(feedback_error_source_) << '\n'
               << "error_source_bit=" << anchor::feedback::SourceBit(feedback_error_source_) << '\n'
               << "deployment_manifest=" << feedback_manifest_path_ << '\n'
               << "checkpoint_sha256=" << feedback_checkpoint_sha256_ << '\n'
               << "decoder_onnx_sha256=" << feedback_decoder_onnx_sha256_ << '\n'
               << "reference_fk_model=" << feedback_reference_fk_model_ << '\n'
               << "reference_fk_model_sha256=" << feedback_reference_fk_model_sha256_ << '\n'
               << "action_clip_value=" << feedback_action_clip_value_ << '\n'
               << "trt_execution=" << policy_engine_->GetGraphStatus() << '\n'
               << "decoder_compile_recipe=" << FeedbackDecoderRecipe() << '\n'
               << "decoder_graph_nodes=" << policy_engine_->GetGraphNodeCount() << '\n'
               << "decoder_graph_fallback_reason=" << policy_engine_->GetGraphFallbackReason() << '\n'
               << "feedback_decoder_fp32=1\nfeedback_decoder_tf32=0\n"
               << "decoder_engine_path=" << decoder.path << '\n'
               << "decoder_engine_sha256=" << decoder.file_sha256 << '\n'
               << "decoder_engine_payload_sha256=" << decoder.payload_sha256 << '\n'
               << "decoder_engine_hash_header=" << decoder.hash_header << '\n';
      if (encoder_engine_) {
        const auto& encoder = encoder_engine_->GetEngineProvenance();
        anchor::feedback::ValidateEngineCacheProvenance("encoder", encoder.path,
            encoder.file_sha256, encoder.payload_sha256, encoder.hash_header);
        metadata << "feedback_encoder_present=1\n"
                 << "encoder_graph_state=" << encoder_engine_->GetGraphStatus() << '\n'
                 << "encoder_graph_nodes=" << encoder_engine_->GetGraphNodeCount() << '\n'
                 << "encoder_graph_fallback_reason=" << encoder_engine_->GetGraphFallbackReason() << '\n'
                 << "encoder_onnx_sha256=" << feedback_encoder_onnx_sha256_ << '\n'
                 << "encoder_engine_path=" << encoder.path << '\n'
                 << "encoder_engine_sha256=" << encoder.file_sha256 << '\n'
                 << "encoder_engine_payload_sha256=" << encoder.payload_sha256 << '\n'
                 << "encoder_engine_hash_header=" << encoder.hash_header << '\n';
        if (feedback_encoder_backend_ == anchor::feedback::EncoderBackend::kCanonical) {
          metadata << "feedback_encoder_policy=" << anchor::trt::kCanonicalEncoderPolicy << '\n'
                   << "feedback_encoder_build_identity=" << anchor::trt::CanonicalEncoderBuildIdentity() << '\n'
                   << "feedback_encoder_builder_optimization=0\n"
                   << "feedback_encoder_cublaslt_library=" << feedback_encoder_runtime_.library_path << '\n'
                   << "feedback_encoder_cublaslt_sha256=" << feedback_encoder_runtime_.library_sha256 << '\n'
                   << "feedback_encoder_cublaslt_version=" << feedback_encoder_runtime_.library_version << '\n';
        } else {
          metadata << "feedback_encoder_policy=" << anchor::trt::kTensorRTEncoderPolicy << '\n'
                   << "feedback_encoder_build_identity=TensorRT_native_builder\n"
                   << "feedback_encoder_builder_optimization=TensorRT_default\n"
                   << "feedback_encoder_cublaslt_library=not_applicable\n"
                   << "feedback_encoder_cublaslt_sha256=not_applicable\n"
                   << "feedback_encoder_cublaslt_version=not_applicable\n";
        }
        metadata << "feedback_encoder_fp32=1\nfeedback_encoder_tf32=0\n";
      } else {
        metadata << "feedback_encoder_present=0\n"
                 << "encoder_onnx_sha256=not_applicable\n"
                 << "encoder_engine_path=not_applicable\n"
                 << "encoder_engine_sha256=not_applicable\n"
                 << "encoder_engine_payload_sha256=not_applicable\n"
                 << "encoder_engine_hash_header=not_applicable\n"
                 << "feedback_encoder_policy=not_applicable\n"
                 << "feedback_encoder_build_identity=not_applicable\n"
                 << "feedback_encoder_cublaslt_library=not_applicable\n"
                 << "feedback_encoder_cublaslt_sha256=not_applicable\n"
                 << "feedback_encoder_cublaslt_version=not_applicable\n"
                 << "feedback_encoder_fp32=not_applicable\nfeedback_encoder_tf32=not_applicable\n";
      }
    }

    // Report only actual process state. An accepted disk cache does not imply
    // that a Graph has been captured in this process.
    void ReportFeedbackGraphRuntimeState() {
      if (!feedback_deployment_ || !policy_engine_) return;
      const std::string encoder_state = encoder_engine_ ? encoder_engine_->GetGraphStatus() : "disabled";
      const std::string decoder_state = policy_engine_->GetGraphStatus();
      const std::string key = encoder_state + ":" + decoder_state + ":" + FeedbackDecoderRecipe() + ":" +
          policy_engine_->GetEngineProvenance().file_sha256 + ":" +
          (encoder_engine_ ? encoder_engine_->GetEngineProvenance().file_sha256 : "");
      if (key == feedback_graph_reported_state_) return;
      feedback_graph_reported_state_ = key;
      nlohmann::json state = {
          {"compile_recipe", FeedbackDecoderRecipe()},
          {"decoder_engine", policy_engine_->GetEngineProvenance().path},
          {"decoder_engine_sha256", policy_engine_->GetEngineProvenance().file_sha256},
          {"encoder_engine", encoder_engine_ ? encoder_engine_->GetEngineProvenance().path : ""},
          {"encoder_graph", encoder_state}, {"decoder_graph", decoder_state},
          {"encoder_graph_nodes", encoder_engine_ ? encoder_engine_->GetGraphNodeCount() : 0},
          {"decoder_graph_nodes", policy_engine_->GetGraphNodeCount()},
          {"encoder_graph_reason", encoder_engine_ ? encoder_engine_->GetGraphFallbackReason() : "encoder not configured"},
          {"decoder_graph_reason", policy_engine_->GetGraphFallbackReason()}};
      if (policy_engine_->HasFeedbackDiagnostics()) {
        const auto inventory = nlohmann::json::parse(policy_engine_->GetBoundaryInventoryJSON());
        state["decoder_builder_optimization_level"] = inventory.at("builder_optimization_level");
        state["decoder_optimization_profiles"] =
            nlohmann::json::parse(policy_engine_->GetOptimizationProfilesJSON());
        if (encoder_engine_) {
          state["encoder_optimization_profiles"] =
              nlohmann::json::parse(encoder_engine_->GetOptimizationProfilesJSON());
        }
      }
      std::cout << "[Feedback runtime] " << state.dump() << std::endl;
    }
    std::string feedback_graph_reported_state_;
    bool feedback_legacy_decoder_v2_ = false;
    anchor::trt::DiagnosticDecoderRecipe feedback_decoder_recipe_ =
        anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;
    const char* FeedbackDecoderRecipe() const {
      if(policy_engine_ && policy_engine_->HasFeedbackDiagnostics())return policy_engine_->GetCompileRecipe();
      return feedback_legacy_decoder_v2_
          ? "strict_fp32_tf32_off_opt0_fk_reduce_producer_barrier_v2"
          : "strict_fp32_tf32_off_opt0_fk_178_outputs_action_only_r1";
    }

    void SelectFeedbackDecoderCompatibility(const std::string& decoder_path,
                                             const std::string& recipe_override = "") {
      std::ifstream stream(feedback_manifest_path_);
      const auto contract = nlohmann::json::parse(stream);
      const auto numeric = contract.value("numerical_acceptance", nlohmann::json::object());
      const bool required = numeric.value("target_engine_acceptance_required", false);
      const std::filesystem::path model(decoder_path);
      const std::string name = model.filename().string();
      std::filesystem::path fixture = model.parent_path() / "numeric_fixture.npz";
      std::filesystem::path manifest = model.parent_path() / "numeric_manifest.json";
      constexpr std::string_view suffix = "_decoder.onnx";
      if (name.ends_with(suffix)) {
        const auto prefix = name.substr(0, name.size() - suffix.size());
        fixture = model.parent_path() / (prefix + "_numeric_fixture.npz");
        manifest = model.parent_path() / (prefix + "_numeric_manifest.json");
      }
      const bool have_fixture = std::filesystem::is_regular_file(fixture);
      const bool have_manifest = std::filesystem::is_regular_file(manifest);
      if (have_fixture != have_manifest || (required && !have_fixture)) {
        throw std::invalid_argument("Feedback native numeric fixture/manifest pair is incomplete");
      }
      feedback_legacy_decoder_v2_ = !required && !have_fixture;
      if (!recipe_override.empty()) {
        if (feedback_legacy_decoder_v2_ || !contract.contains("feedback_diagnostics")) {
          throw std::invalid_argument("--feedback-decoder-recipe requires a diagnostic feedback model with native fixtures");
        }
        feedback_decoder_recipe_ = anchor::trt::ParseDiagnosticDecoderRecipe(recipe_override);
      }
      if (feedback_legacy_decoder_v2_) {
        std::cout << "[Feedback] UNVERIFIED older package: preserving v2 ordinary inference; "
                     "backfill native numeric fixtures before enabling v3/Graph" << std::endl;
      }
    }

    void InitializeDebugSnapshotFiles(
        const std::string& model_file_path,
        const std::string& encoder_file_path,
        const std::string& obs_config_path) {
      if (!debug_snapshot_enabled_) {
        return;
      }

      std::error_code error;
      std::filesystem::create_directories(debug_snapshot_dir_, error);
      if (error) {
        throw std::runtime_error(
            "Failed to create policy debug snapshot directory '" +
            debug_snapshot_dir_.string() + "': " + error.message());
      }

      OpenDebugSnapshotFile(
          debug_encoder_input_file_, debug_snapshot_dir_ / "encoder_input.csv");
      OpenDebugSnapshotFile(debug_token_file_, debug_snapshot_dir_ / "token.csv");
      OpenDebugSnapshotFile(
          debug_decoder_input_file_, debug_snapshot_dir_ / "decoder_input.csv");
      OpenDebugSnapshotFile(
          debug_raw_action_file_, debug_snapshot_dir_ / "raw_action.csv");
      OpenDebugSnapshotFile(
          debug_q_target_file_, debug_snapshot_dir_ / "q_target.csv");
      OpenDebugSnapshotFile(
          debug_robot_state_file_, debug_snapshot_dir_ / "robot_state.csv");
      OpenDebugSnapshotFile(
          debug_sparse_observation_file_,
          debug_snapshot_dir_ / "sparse_observation.csv");
      OpenDebugSnapshotFile(
          debug_sparse_points_file_, debug_snapshot_dir_ / "sparse_points.csv");

      const std::size_t encoder_input_size =
          encoder_engine_ ? encoder_engine_->GetInputBuffer().size() : 0;
      WriteDebugVectorHeader(
          debug_encoder_input_file_, "encoder_input_", encoder_input_size);
      WriteDebugVectorHeader(
          debug_token_file_, "token_", token_state_data_.size());
      WriteDebugVectorHeader(
          debug_decoder_input_file_, "decoder_input_", obs_buffer_.size());
      WriteDebugVectorHeader(
          debug_raw_action_file_, "raw_action_isaaclab_",
          policy_engine_->GetActionBuffer().size());
      WriteDebugVectorHeader(debug_q_target_file_, "q_target_hw_", G1_NUM_MOTOR);

      debug_robot_state_file_ << "tick";
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        debug_robot_state_file_ << ",q_hw_" << i;
      }
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        debug_robot_state_file_ << ",dq_hw_" << i;
      }
      for (const char* name : {
               "base_qw", "base_qx", "base_qy", "base_qz",
               "base_wx", "base_wy", "base_wz",
               "base_ax", "base_ay", "base_az",
               "torso_qw", "torso_qx", "torso_qy", "torso_qz",
               "torso_wx", "torso_wy", "torso_wz",
               "torso_ax", "torso_ay", "torso_az"}) {
        debug_robot_state_file_ << ',' << name;
      }
      debug_robot_state_file_ << '\n';

      debug_sparse_observation_file_ << "tick,valid";
      for (std::size_t i = 0;
           i < SparseObservationV1Diagnostics::kObservationDimension; ++i) {
        debug_sparse_observation_file_ << ",sparse_" << i;
      }
      debug_sparse_observation_file_ << '\n';

      static constexpr const char* kSparsePointNames[] = {
          "hips", "left_hand", "right_hand", "left_foot", "right_foot"};
      debug_sparse_points_file_ << "tick,valid,has_live_sparse_window";
      for (const char* point : kSparsePointNames) {
        for (const char* axis : {"x", "y", "z"}) {
          debug_sparse_points_file_ << ",target_pos_" << point << '_' << axis;
        }
        for (const char* axis : {"w", "x", "y", "z"}) {
          debug_sparse_points_file_ << ",target_quat_" << point << '_' << axis;
        }
        for (const char* axis : {"x", "y", "z"}) {
          debug_sparse_points_file_ << ",robot_pos_" << point << '_' << axis;
        }
        for (const char* axis : {"w", "x", "y", "z"}) {
          debug_sparse_points_file_ << ",robot_quat_" << point << '_' << axis;
        }
        for (const char* axis : {"x", "y", "z"}) {
          debug_sparse_points_file_ << ",pos_error_" << point << '_' << axis;
        }
        for (const char* axis : {"w", "x", "y", "z"}) {
          debug_sparse_points_file_ << ",quat_error_" << point << '_' << axis;
        }
      }
      debug_sparse_points_file_ << '\n';

      if (feedback_deployment_) {
        debug_feedback_timing_file_.open(debug_snapshot_dir_ / "timing.csv");
        if (!debug_feedback_timing_file_) throw std::runtime_error("Cannot create feedback timing.csv");
        debug_feedback_timing_file_ << "control_tick,steady_clock_ns,observation_us,policy_command_us,observation_plus_policy_us,snapshot_dump_us,control_tick_interval_us\n";
      }

      std::ofstream metadata(debug_snapshot_dir_ / "metadata.txt");
      if (!metadata) {
        throw std::runtime_error(
            "Failed to open policy debug snapshot metadata file");
      }
      metadata << "schema=anchor_policy_debug_snapshot_v1\n"
               << "tick_limit=" << debug_snapshot_tick_limit_ << '\n'
               << "control_dt=" << control_dt_ << '\n'
               << "model_file=" << model_file_path << '\n'
               << "encoder_file=" << encoder_file_path << '\n'
               << "obs_config=" << obs_config_path << '\n'
               << "sparse_reference_frame="
               << (sparse_reference_frame_ == SparseReferenceFrame::kGlobal
                       ? "global" : "relocate")
               << '\n'
               << "encoder_input_dim=" << encoder_input_size << '\n'
               << "token_dim=" << token_state_data_.size() << '\n'
               << "decoder_input_dim=" << obs_buffer_.size() << '\n'
               << "action_dim=" << policy_engine_->GetActionBuffer().size()
               << '\n';
      WriteFeedbackRuntimeMetadata(metadata);

      std::cout << "[Policy Debug Snapshot] Will capture the first "
                << debug_snapshot_tick_limit_ << " CONTROL ticks in "
                << debug_snapshot_dir_ << std::endl;
    }

    void WriteDebugSnapshot() {
      if (!debug_snapshot_enabled_ ||
          debug_snapshot_ticks_written_ >= debug_snapshot_tick_limit_) {
        return;
      }

      const std::size_t tick = debug_snapshot_ticks_written_;
      if (encoder_engine_) {
        WriteDebugVectorRow(
            debug_encoder_input_file_, tick, encoder_engine_->GetInputBuffer());
      } else {
        debug_encoder_input_file_ << tick << '\n';
      }
      WriteDebugVectorRow(debug_token_file_, tick, token_state_data_);
      WriteDebugVectorRow(
          debug_decoder_input_file_, tick, policy_engine_->GetInputBuffer());
      WriteDebugVectorRow(
          debug_raw_action_file_, tick, policy_engine_->GetActionBuffer());

      const auto motor_command = motor_command_buffer_.GetDataWithTime().data;
      if (motor_command) {
        WriteDebugVectorRow(
            debug_q_target_file_, tick, motor_command->q_target);
      } else {
        debug_q_target_file_ << tick << '\n';
      }

      const auto low_state = used_low_state_data_.data;
      const auto torso_imu = used_imu_torso_data_.data;
      debug_robot_state_file_ << tick;
      if (low_state) {
        for (int i = 0; i < G1_NUM_MOTOR; ++i) {
          debug_robot_state_file_ << ',' << low_state->motor_state()[i].q();
        }
        for (int i = 0; i < G1_NUM_MOTOR; ++i) {
          debug_robot_state_file_ << ',' << low_state->motor_state()[i].dq();
        }
        for (const auto value : low_state->imu_state().quaternion()) {
          debug_robot_state_file_ << ',' << value;
        }
        for (const auto value : low_state->imu_state().gyroscope()) {
          debug_robot_state_file_ << ',' << value;
        }
        for (const auto value : low_state->imu_state().accelerometer()) {
          debug_robot_state_file_ << ',' << value;
        }
      }
      if (torso_imu) {
        for (const auto value : torso_imu->quaternion()) {
          debug_robot_state_file_ << ',' << value;
        }
        for (const auto value : torso_imu->gyroscope()) {
          debug_robot_state_file_ << ',' << value;
        }
        for (const auto value : torso_imu->accelerometer()) {
          debug_robot_state_file_ << ',' << value;
        }
      }
      debug_robot_state_file_ << '\n';

      debug_sparse_observation_file_
          << tick << ',' << sparse_diagnostics_.has_encoder_observation;
      for (const double value : sparse_diagnostics_.encoder_observation) {
        debug_sparse_observation_file_ << ',' << value;
      }
      debug_sparse_observation_file_ << '\n';

      const bool sparse_valid = sparse_diagnostics_.has_encoder_observation;
      debug_sparse_points_file_
          << tick << ',' << sparse_valid << ','
          << sparse_diagnostics_.has_live_sparse_window;
      for (std::size_t point = 0;
           point < SparseHumanWindow::kNumPoints; ++point) {
        const auto& target_position =
            sparse_diagnostics_.current_target_positions_w[point];
        const auto& target_orientation =
            sparse_diagnostics_.current_target_orientations_wxyz[point];
        const auto& robot_position =
            sparse_diagnostics_.current_robot_positions_w[point];
        const auto& robot_orientation =
            sparse_diagnostics_.current_robot_orientations_wxyz[point];
        const std::array<double, 3> position_error = {
            target_position[0] - robot_position[0],
            target_position[1] - robot_position[1],
            target_position[2] - robot_position[2]};
        const auto orientation_error = quat_mul_d(
            quat_conjugate_d(quat_unit_d(robot_orientation)),
            quat_unit_d(target_orientation));
        for (const double value : target_position) {
          debug_sparse_points_file_ << ',' << value;
        }
        for (const double value : target_orientation) {
          debug_sparse_points_file_ << ',' << value;
        }
        for (const double value : robot_position) {
          debug_sparse_points_file_ << ',' << value;
        }
        for (const double value : robot_orientation) {
          debug_sparse_points_file_ << ',' << value;
        }
        for (const double value : position_error) {
          debug_sparse_points_file_ << ',' << value;
        }
        for (const double value : orientation_error) {
          debug_sparse_points_file_ << ',' << value;
        }
      }
      debug_sparse_points_file_ << '\n';

      for (std::ofstream* stream : {
               &debug_encoder_input_file_, &debug_token_file_,
               &debug_decoder_input_file_, &debug_raw_action_file_,
               &debug_q_target_file_, &debug_robot_state_file_,
               &debug_sparse_observation_file_, &debug_sparse_points_file_}) {
        stream->flush();
      }

      ++debug_snapshot_ticks_written_;
      if (debug_snapshot_ticks_written_ == debug_snapshot_tick_limit_) {
        std::cout << "[Policy Debug Snapshot] Capture complete: "
                  << debug_snapshot_dir_ << std::endl;
      }
    }
    
    // VR3Point index
    std::array<int, 3> actual_vr_3point_index = {-1, -1, -1};

    // VR5Point index
    std::array<int, 5> actual_vr_5point_index = {-1, -1, -1, -1, -1};

    // =========================================================================
    // Motion-based observation gatherers
    // 
    // These functions read from the currently-active MotionSequence to build
    // observation vectors for the policy neural network.  They support
    // multi-frame look-ahead (gathering future frames at a configurable
    // step interval) for temporal context.
    //
    // Each gatherer writes its output into `target_buffer` at `offset` and
    // updates `saved_frame_for_observation_window_` so that streamed motions
    // know how many look-ahead frames are needed before the end.
    // =========================================================================

    /// Gather root Z position from N future frames (1 value per frame).
    bool GatherMotionRootZPositionMultiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Check if motion has valid body data
      if (current_motion_->GetNumBodies() == 0) {
        std::cerr << "✗ Error: Motion has no bodies - cannot gather root z position" << std::endl;
        return false;
      }
      saved_frame_for_observation_window_ = std::max(saved_frame_for_observation_window_, (num_frames - 1) * step_size + 1);
      // Gather root z position from multiple future frames with step intervals
      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate target frame: if playing, advance through frames; if not playing, hold current frame
        int target_frame = static_cast<int>(current_frame_);
        if (operator_state.play) {
          target_frame += frame_idx * step_size;
          // If beyond motion length, clamp to last frame (hold final pose)
          if (target_frame >= static_cast<int>(current_motion_->timesteps)) {
            target_frame = static_cast<int>(current_motion_->timesteps) - 1;
          }
        }

        const auto motion_root_z_pos = current_motion_->BodyPositions(target_frame)[0][2];
        target_buffer[offset + frame_idx * 1] = motion_root_z_pos;
      }
      return true;
    }

    /// Gather body positions from N future frames (3 values per body per frame).
    /// If body_part_indexes is empty, gathers all bodies; otherwise only the specified subset.
    bool GatherMotionBodyPositionsMultiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5, std::vector<int> body_part_indexes = {}) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Check if motion has valid body data
      if (current_motion_->GetNumBodies() == 0) {
        std::cerr << "✗ Error: Motion has no bodies - cannot gather body positions" << std::endl;
        return false;
      }
      saved_frame_for_observation_window_ = std::max(saved_frame_for_observation_window_, (num_frames - 1) * step_size + 1);
      // Gather positions from multiple future frames with step intervals
      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate target frame: if playing, advance through frames; if not playing, hold current frame
        int target_frame = static_cast<int>(current_frame_);
        if (operator_state.play) {
          target_frame += frame_idx * step_size;
          // If beyond motion length, clamp to last frame (hold final pose)
          if (target_frame >= static_cast<int>(current_motion_->timesteps)) {
            target_frame = static_cast<int>(current_motion_->timesteps) - 1;
          }
        }

        const auto motion_body_pos = current_motion_->BodyPositions(target_frame);

        // If body part indexes are empty, gather all bodies (all x, y, z coordinates)
        if (body_part_indexes.empty()) {
          size_t num_bodies = current_motion_->GetNumBodies();
          size_t frame_offset = offset + frame_idx * num_bodies * 3;  // 3 coordinates per body
          
          std::vector<double> all_body_pos(num_bodies * 3);
          for (size_t i = 0; i < num_bodies; i++) {
            all_body_pos[i * 3 + 0] = motion_body_pos[i][0];  // x
            all_body_pos[i * 3 + 1] = motion_body_pos[i][1];  // y
            all_body_pos[i * 3 + 2] = motion_body_pos[i][2];  // z
          }
          std::copy(
            all_body_pos.begin(),
            all_body_pos.end(),
            target_buffer.begin() + frame_offset
          );
        // If body part indexes are not empty, gather only the needed bodies 
        } else {
          // Get motion's body part indexes to map desired body index to storage index
          const auto& motion_body_indexes = current_motion_->BodyPartIndexes();
          
          size_t frame_offset = offset + frame_idx * body_part_indexes.size() * 3;  // 3 coordinates per body
          std::vector<double> needed_body_pos(body_part_indexes.size() * 3);
          
          for (size_t i = 0; i < body_part_indexes.size(); i++) {
            int desired_body_index = body_part_indexes[i];
            
            // Find which storage index corresponds to this body index
            int storage_index = -1;
            for (size_t j = 0; j < motion_body_indexes.size(); j++) {
              if (motion_body_indexes[j] == desired_body_index) {
                storage_index = static_cast<int>(j);
                break;
              }
            }
            
            // Extract all x, y, z coordinates
            if (storage_index < 0) {
              std::cerr << "✗ Error: Body index " << desired_body_index 
                        << " not found in motion data. Available indices: [";
              for (size_t j = 0; j < motion_body_indexes.size(); j++) {
                std::cerr << motion_body_indexes[j];
                if (j + 1 < motion_body_indexes.size()) std::cerr << ", ";
              }
              std::cerr << "]" << std::endl;
              return false;
            }
            
            needed_body_pos[i * 3 + 0] = motion_body_pos[storage_index][0];  // x
            needed_body_pos[i * 3 + 1] = motion_body_pos[storage_index][1];  // y
            needed_body_pos[i * 3 + 2] = motion_body_pos[storage_index][2];  // z
          }
          std::copy(
            needed_body_pos.begin(),
            needed_body_pos.end(),
            target_buffer.begin() + frame_offset
          );
        }
      }
      return true;
    }

    /**
     * @brief Gather the heading-corrected anchor orientation from N future frames.
     *
     * Computes the relative rotation from the robot's current base orientation
     * to the heading-corrected reference orientation at each future frame.
     * Outputs the first two columns of the 3×3 rotation matrix (6 values per frame).
     *
     * Also handles heading reinitialisation when `reinitialize_heading_` is set.
     */
    /**
     * @brief Update heading state — must be called once per control tick BEFORE gathering observations.
     *
     * Handles heading reinitialisation (when operator triggers reset) and
     * ensures init_ref_data_root_rot_array_ is set when starting from frame 0.
     * This shared state is consumed by all orientation observation functions.
     */
    void UpdateHeadingState() {
      // Protocol v5 has no MotionSequence root quaternion. Capture the same
      // one-time session heading alignment from H-prime frame zero instead.
      if (has_sparse_human_data_) {
        if (!state_logger_) { return; }
        if (reinitialize_heading_) {
          auto hist = state_logger_->GetLatest(1, control_dt_);
          if (hist.empty()) { return; }
          const auto& base_quat = hist[0].base_quat;
          heading_state_buffer_.SetData(HeadingState(base_quat, 0.0));
          init_ref_data_root_rot_array_ = sparse_human_window_buffer_.orientations[0];
          reinitialize_heading_ = false;
          std::cout << "Reset sparse heading alignment from H-prime frame "
                    << sparse_human_window_buffer_.frame_indices[0] << std::endl;
        }
        // Do not let a paused fallback MotionSequence overwrite sparse heading.
        return;
      }

      if (!current_motion_ || current_motion_->timesteps == 0) { return; }
      if (current_motion_->GetNumBodyQuaternions() == 0) { return; }
      if (!state_logger_) { return; }

      if (reinitialize_heading_) {
        double sample_dt = control_dt_;
        auto hist = state_logger_->GetLatest(1, sample_dt);
        const auto& base_quat = hist[0].base_quat;

        heading_state_buffer_.SetData(HeadingState(base_quat, 0.0));
        reinitialize_heading_ = false;
        const auto motion_body_quat_init = current_motion_->BodyQuaternions(current_frame_);
        init_ref_data_root_rot_array_ = motion_body_quat_init[0];
        std::cout << "Reset heading state to " << base_quat[0] << ", " << base_quat[1] << ", " << base_quat[2] << ", " << base_quat[3] << std::endl;
        std::cout << "Reset delta heading to 0" << std::endl;
        std::cout << "Reset init reference data root rotation to current frame: " << init_ref_data_root_rot_array_[0] << ", " << init_ref_data_root_rot_array_[1] << ", " << init_ref_data_root_rot_array_[2] << ", " << init_ref_data_root_rot_array_[3] << std::endl;
        std::cout << "**********************************************************" << std::endl;
        std::cout << "Reference motion name: " << current_motion_->name << std::endl;
        std::cout << "**********************************************************" << std::endl;
      }

      if (current_frame_ == 0) {
        const auto motion_body_quat_init = current_motion_->BodyQuaternions(0);
        init_ref_data_root_rot_array_ = motion_body_quat_init[0];
      }
    }

    /**
     * @brief Compute the apply_delta_heading quaternion from current heading state.
     *
     * This is a pure computation with no side effects — safe to call from any
     * observation function. Reads heading_state_buffer_ and init_ref_data_root_rot_array_.
     */
    std::array<double, 4> ComputeApplyDeltaHeading() {
      auto heading_state_data = heading_state_buffer_.GetDataWithTime().data;
      HeadingState heading_state = heading_state_data ? *heading_state_data : HeadingState();

      auto init_heading = calc_heading_quat_d(heading_state.init_base_quat);
      auto data_heading_inv = calc_heading_quat_inv_d(init_ref_data_root_rot_array_);
      auto apply_delta_heading = quat_mul_d(init_heading, data_heading_inv);

      if (heading_state.delta_heading != 0.0) {
        auto delta_quat = euler_z_to_quat_d(heading_state.delta_heading);
        apply_delta_heading = quat_mul_d(delta_quat, apply_delta_heading);
      }
      return apply_delta_heading;
    }

    /**
     * @brief Gather anchor orientation from N future frames with configurable orientation mode.
     *
     * @param orientation_mode Controls which quaternion is used as the "left" side of the diff:
     *   - 0: full base quaternion (existing motion_anchor_ori_b)
     *   - 1: robot heading only (heading setting: motion_anchor_ori_heading)
     *   - 2: reference first-frame heading (refheading setting: motion_anchor_ori_refheading)
     */
    bool GatherMotionAnchorOrientationMutiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5, int orientation_mode = 0) {
      if (!current_motion_ || current_motion_->timesteps == 0) {
        return false;
      }

      if (current_motion_->GetNumBodyQuaternions() == 0) {
        std::cout << "✗ Error: No motion_body_quat data available. Stopping control system." << std::endl;
        return false;
      }
      if (!state_logger_) { return false; }

      double sample_dt = control_dt_;
      auto hist = state_logger_->GetLatest(1, sample_dt);
      const auto& base_quat = hist[0].base_quat;

      auto apply_delta_heading = ComputeApplyDeltaHeading();

      // For refheading mode (2): pre-compute the first future frame's ref heading
      // This is used as the "left" quaternion for ALL frames in the loop
      std::array<double, 4> ref_first_heading = {1.0, 0.0, 0.0, 0.0};
      if (orientation_mode == 2) {
        int first_target_frame = static_cast<int>(current_frame_);
        // first future frame is always frame_idx=0, so no step offset
        if (first_target_frame >= static_cast<int>(current_motion_->timesteps)) {
          first_target_frame = static_cast<int>(current_motion_->timesteps) - 1;
        }
        const auto first_body_quat = current_motion_->BodyQuaternions(first_target_frame);
        auto first_ref_rot = quat_mul_d(apply_delta_heading, first_body_quat[0]);
        ref_first_heading = calc_heading_quat_d(first_ref_rot);
      }

      // Gather orientations from multiple future frames with step intervals
      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate target frame: if playing, advance through frames; if not playing, hold current frame
        int target_frame = static_cast<int>(current_frame_);
        if (operator_state.play) {
          target_frame += frame_idx * step_size;
          // If beyond motion length, clamp to last frame (hold final pose)
          if (target_frame >= static_cast<int>(current_motion_->timesteps)) {
            target_frame = static_cast<int>(current_motion_->timesteps) - 1;
          }
        }

        // Get reference data root rotation at this target frame (first body part, index 0)
        const auto motion_body_quat = current_motion_->BodyQuaternions(target_frame);
        std::array<double, 4> ref_data_root_rot_array = motion_body_quat[0];

        // Calculate new reference root rotation with heading applied
        auto new_ref_root_rot = quat_mul_d(apply_delta_heading, ref_data_root_rot_array);

        // Calculate relative rotation based on orientation_mode:
        //   0: full base quaternion (motion_anchor_ori_b)
        //   1: robot heading only (motion_anchor_ori_heading)
        //   2: reference first-frame heading (motion_anchor_ori_refheading)
        std::array<double, 4> left_quat;
        if (orientation_mode == 1) {
          left_quat = calc_heading_quat_d(base_quat);
        } else if (orientation_mode == 2) {
          left_quat = ref_first_heading;
        } else {
          left_quat = base_quat;
        }
        auto base_to_ref_quat = quat_mul_d(quat_conjugate_d(left_quat), new_ref_root_rot);
        auto rotation_matrix = quat_to_rotation_matrix_d(base_to_ref_quat);

        // Extract first 2 columns of rotation matrix and flatten ROW-WISE to 1D array (6 elements)
        // Python: .as_matrix()[..., :2].reshape(1, -1) flattens row by row
        std::array<double, 6> motion_anchor_ori_b = {
            rotation_matrix[0][0], rotation_matrix[0][1], // Row 0, cols 0-1
            rotation_matrix[1][0], rotation_matrix[1][1], // Row 1, cols 0-1
            rotation_matrix[2][0], rotation_matrix[2][1] // Row 2, cols 0-1
        };

        // Copy to observation buffer at the appropriate offset for this frame
        size_t frame_offset = offset + frame_idx * 6; // 6 values per frame
        std::copy(motion_anchor_ori_b.begin(), motion_anchor_ori_b.end(), target_buffer.begin() + frame_offset);
      }

      return true;
    }

    /**
     * @brief Gather heading_diff_robot_ref: yaw diff from robot to reference first frame.
     *
     * Used by g1_dyn decoder in the refheading setting.
     * Output: 6D rotation = quat_to_6d(quat_inv(robot_heading) * ref_first_heading)
     */
    bool GatherHeadingDiffRobotRef(std::vector<double>& target_buffer, size_t offset) {
      if (!current_motion_ || current_motion_->timesteps == 0) { return false; }
      if (current_motion_->GetNumBodyQuaternions() == 0) { return false; }
      if (!state_logger_) { return false; }

      double sample_dt = control_dt_;
      auto hist = state_logger_->GetLatest(1, sample_dt);
      const auto& base_quat = hist[0].base_quat;

      auto apply_delta_heading = ComputeApplyDeltaHeading();

      // Get reference root quat at current frame (first future frame = frame_0)
      int first_frame = static_cast<int>(current_frame_);
      if (first_frame >= static_cast<int>(current_motion_->timesteps)) {
        first_frame = static_cast<int>(current_motion_->timesteps) - 1;
      }
      const auto first_body_quat = current_motion_->BodyQuaternions(first_frame);
      auto ref_root_rot = quat_mul_d(apply_delta_heading, first_body_quat[0]);

      // Compute: quat_inv(robot_heading) * ref_first_heading
      auto robot_heading = calc_heading_quat_d(base_quat);
      auto ref_first_heading = calc_heading_quat_d(ref_root_rot);
      auto diff_quat = quat_mul_d(quat_conjugate_d(robot_heading), ref_first_heading);

      auto rotation_matrix = quat_to_rotation_matrix_d(diff_quat);
      std::array<double, 6> heading_diff = {
          rotation_matrix[0][0], rotation_matrix[0][1],
          rotation_matrix[1][0], rotation_matrix[1][1],
          rotation_matrix[2][0], rotation_matrix[2][1]
      };
      std::copy(heading_diff.begin(), heading_diff.end(), target_buffer.begin() + offset);
      return true;
    }

    /// Gather joint positions from N future frames.  If joint_indexes is empty, gathers all 29.
    /// When upper-body control is active (has_upper_body_data_), replaces upper-body joints with
    /// the externally-provided targets.
    bool GatherMotionJointPositionsMultiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5, std::vector<int> joint_indexes = {}) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Check if motion has valid joint data
      const auto num_joints = current_motion_->GetNumJoints();
      if (num_joints == 0) {
        std::cerr << "✗ Error: Motion has no joints - cannot gather joint positions" << std::endl;
        return false;
      }
      // Validate requested joint indexes
      for (int idx : joint_indexes) {
        if (idx < 0 || idx >= static_cast<int>(num_joints)) {
          std::cerr << "✗ Error: joint index " << idx
                    << " is out of range [0, " << (num_joints - 1)
                    << "] in GatherMotionJointPositionsMultiFrame" << std::endl;
          return false;
        }
      }
      saved_frame_for_observation_window_ = std::max(saved_frame_for_observation_window_, (num_frames - 1) * step_size + 1);
      // Gather positions from multiple future frames with step intervals
      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate target frame: if playing, advance through frames; if not playing, hold current frame
        int target_frame = static_cast<int>(current_frame_);
        if (operator_state.play) {
          target_frame += frame_idx * step_size;
          // If beyond motion length, clamp to last frame (hold final pose)
          if (target_frame >= static_cast<int>(current_motion_->timesteps)) {
            target_frame = static_cast<int>(current_motion_->timesteps) - 1;
          }
        }

        const auto motion_joint_pos = current_motion_->JointPositions(target_frame);

        // If body part indexes are empty, gather all joints
        if (joint_indexes.empty()) {
          size_t frame_offset = offset + frame_idx * 29;  // 29 joints per frame
          std::copy(
            motion_joint_pos,
            motion_joint_pos + num_joints,
            target_buffer.begin() + frame_offset
          );
          
          // If upper body control is enabled, use upper body joint positions in buffer to replace the motion_joint_pos
          if (has_upper_body_data_) {
            std::array<double, 29> current_motion_joint_pos;
            for (size_t i = 0; i < 29; i++) {
              current_motion_joint_pos[i] = motion_joint_pos[i];
            }
            for (size_t i = 0; i < 17; i++) {
              current_motion_joint_pos[upper_body_joint_isaaclab_order_in_isaaclab_index[i]] = upper_body_joint_positions_buffer_[i];
            }
            std::copy(
              current_motion_joint_pos.begin(),
              current_motion_joint_pos.end(),
              target_buffer.begin() + frame_offset
            );
          }

        // If body part indexes are not empty, gather only the needed joints
        } else {
          size_t frame_offset = offset + frame_idx * joint_indexes.size(); 
          std::vector<double> needed_joints_pos(joint_indexes.size());
          for (size_t i = 0; i < joint_indexes.size(); i++) {
            size_t body_part_index = joint_indexes[i];
            needed_joints_pos[i] = motion_joint_pos[body_part_index];
          }
          std::copy(
            needed_joints_pos.begin(),
            needed_joints_pos.end(),
            target_buffer.begin() + frame_offset
          );
        }
      }
      
      return true;
    }
    
    /// Gather joint velocities from N future frames.  Zeroes velocities when not playing.
    bool GatherMotionJointVelocitiesMultiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5, std::vector<int> joint_indexes = {}) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Check if motion has valid joint data
      const auto num_joints = current_motion_->GetNumJoints();
      if (num_joints == 0) {
        std::cerr << "✗ Error: Motion has no joints - cannot gather joint velocities" << std::endl;
        return false;
      }
      // Validate requested joint indexes
      for (int idx : joint_indexes) {
        if (idx < 0 || idx >= static_cast<int>(num_joints)) {
          std::cerr << "✗ Error: joint index " << idx
                    << " is out of range [0, " << (num_joints - 1)
                    << "] in GatherMotionJointVelocitiesMultiFrame" << std::endl;
          return false;
        }
      }
      saved_frame_for_observation_window_ = std::max(saved_frame_for_observation_window_, (num_frames - 1) * step_size + 1);
      // Gather velocities from multiple future frames with step intervals
      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate frame index (current frame + frame_idx * step_size for future frames)
        int target_frame = static_cast<int>(current_frame_) + frame_idx * step_size;
        
        // If beyond motion length, clamp to last frame (hold final pose)
        if (target_frame >= static_cast<int>(current_motion_->timesteps)) {
          target_frame = static_cast<int>(current_motion_->timesteps) - 1;
        }
        
        const auto motion_joint_vel = current_motion_->JointVelocities(target_frame);

        // If body part indexes are empty, gather all joints
        if (joint_indexes.empty()) {
          size_t frame_offset = offset + frame_idx * 29;  // 29 joints per frame
          if (operator_state.play) {
            std::copy(
              motion_joint_vel,
              motion_joint_vel + num_joints,
              target_buffer.begin() + frame_offset
            );
            // If upper body control is enabled, use upper body joint velocities in buffer to replace the motion_joint_vel
            if (has_upper_body_data_) {
              std::array<double, 29> current_motion_joint_vel;
              for (size_t i = 0; i < 29; i++) {
                current_motion_joint_vel[i] = motion_joint_vel[i];
              }
              for (size_t i = 0; i < 17; i++) {
                current_motion_joint_vel[upper_body_joint_isaaclab_order_in_isaaclab_index[i]] = upper_body_joint_velocities_buffer_[i];
              }
              std::copy(
                current_motion_joint_vel.begin(),
                current_motion_joint_vel.end(),
                target_buffer.begin() + frame_offset
              );
            }
          } else {
            std::fill_n(
              target_buffer.begin() + frame_offset,
              num_joints,
              0.0
            );
          }
        // If body part indexes are not empty, gather only the needed joints
        } else {
          size_t frame_offset = offset + frame_idx * joint_indexes.size(); 
          if (operator_state.play) {
            std::vector<double> needed_joints_vel(joint_indexes.size());
            for (size_t i = 0; i < joint_indexes.size(); i++) {
              size_t body_part_index = joint_indexes[i];
              needed_joints_vel[i] = motion_joint_vel[body_part_index];
            }
            std::copy(
              needed_joints_vel.begin(),
              needed_joints_vel.end(),
              target_buffer.begin() + frame_offset
            );
          } else {
            std::fill_n(
              target_buffer.begin() + frame_offset,
              joint_indexes.size(),
              0.0
            );
          }
        }
      }
      
      return true;
    }
    
    /// Gather SMPL joint positions from N future frames (3 values × num_smpl_joints per frame).
    bool GatherMotionSmplJointsMultiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5, std::vector<int> smpl_indexes = {}) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Check if motion has valid SMPL joint data
      const auto num_smpl_joints = current_motion_->GetNumSmplJoints();
      if (num_smpl_joints == 0) {
        std::cerr << "✗ Error: Motion has no SMPL joints - cannot gather SMPL joint data" << std::endl;
        return false;
      }
      // Validate requested SMPL joint indexes
      for (int idx : smpl_indexes) {
        if (idx < 0 || idx >= static_cast<int>(num_smpl_joints)) {
          std::cerr << "✗ Error: SMPL joint index " << idx
                    << " is out of range [0, " << (num_smpl_joints - 1)
                    << "] in GatherMotionSmplJointsMultiFrame" << std::endl;
          return false;
        }
      }
      saved_frame_for_observation_window_ = std::max(saved_frame_for_observation_window_, (num_frames - 1) * step_size + 1);
      
      // Lower-body SMPL joints keep the original observation-window mechanism.
      // Upper-body SMPL joints use the latest-frame duplication introduced for streamed upper-body control.
      static constexpr std::array<int, 9> lower_body_smpl_joint_indexes = {0, 1, 2, 4, 5, 7, 8, 10, 11};
      const auto is_lower_body_smpl_joint = [](int smpl_idx) {
        return std::find(
          lower_body_smpl_joint_indexes.begin(),
          lower_body_smpl_joint_indexes.end(),
          smpl_idx
        ) != lower_body_smpl_joint_indexes.end();
      };
      const int latest_frame = static_cast<int>(current_motion_->timesteps) - 1;
      const auto latest_smpl_joints = current_motion_->SmplJoints(latest_frame);

      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate target frame for lower-body joints: if playing, advance through frames;
        // if not playing, hold current frame.
        int lower_body_target_frame = static_cast<int>(current_frame_);
        if (operator_state.play) {
          lower_body_target_frame += frame_idx * step_size;
          // If beyond motion length, clamp to last frame (hold final pose)
          if (lower_body_target_frame >= static_cast<int>(current_motion_->timesteps)) {
            lower_body_target_frame = static_cast<int>(current_motion_->timesteps) - 1;
          }
        }
        const auto lower_body_smpl_joints = current_motion_->SmplJoints(lower_body_target_frame);

        // If indexes are empty, gather all SMPL joints (all x, y, z coordinates)
        if (smpl_indexes.empty()) {
          size_t frame_offset = offset + frame_idx * num_smpl_joints * 3;  // 3 coordinates per joint
          
          for (size_t j = 0; j < num_smpl_joints; ++j) {
            const auto source_smpl_joints =
              is_lower_body_smpl_joint(static_cast<int>(j)) ? lower_body_smpl_joints : latest_smpl_joints;
            target_buffer[frame_offset + j * 3 + 0] = source_smpl_joints[j][0]; // x
            target_buffer[frame_offset + j * 3 + 1] = source_smpl_joints[j][1]; // y
            target_buffer[frame_offset + j * 3 + 2] = source_smpl_joints[j][2]; // z
          }
        // If indexes are not empty, gather only the needed SMPL joints
        } else {
          size_t frame_offset = offset + frame_idx * smpl_indexes.size() * 3; 
          for (size_t i = 0; i < smpl_indexes.size(); i++) {
            size_t smpl_idx = smpl_indexes[i];
            const auto source_smpl_joints =
              is_lower_body_smpl_joint(static_cast<int>(smpl_idx)) ? lower_body_smpl_joints : latest_smpl_joints;
            target_buffer[frame_offset + i * 3 + 0] = source_smpl_joints[smpl_idx][0]; // x
            target_buffer[frame_offset + i * 3 + 1] = source_smpl_joints[smpl_idx][1]; // y
            target_buffer[frame_offset + i * 3 + 2] = source_smpl_joints[smpl_idx][2]; // z
          }
        }
      }
      
      return true;
    }
    
    /// Gather SMPL pose (axis-angle) data from N future frames (3 values × num_smpl_poses per frame).
    bool GatherMotionSmplPosesMultiFrame(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 5, std::vector<int> pose_indexes = {}) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Check if motion has valid SMPL pose data
      const auto num_smpl_poses = current_motion_->GetNumSmplPoses();
      if (num_smpl_poses == 0) {
        std::cerr << "✗ Error: Motion has no SMPL poses - cannot gather SMPL pose data" << std::endl;
        return false;
      }
      // Validate requested SMPL pose indexes
      for (int idx : pose_indexes) {
        if (idx < 0 || idx >= static_cast<int>(num_smpl_poses)) {
          std::cerr << "✗ Error: SMPL pose index " << idx
                    << " is out of range [0, " << (num_smpl_poses - 1)
                    << "] in GatherMotionSmplPosesMultiFrame" << std::endl;
          return false;
        }
      }
      saved_frame_for_observation_window_ = std::max(saved_frame_for_observation_window_, (num_frames - 1) * step_size + 1);
      
      // Gather SMPL poses from multiple future frames with step intervals
      for (int frame_idx = 0; frame_idx < num_frames; frame_idx++) {
        // Calculate target frame: if playing, advance through frames; if not playing, hold current frame
        int target_frame = static_cast<int>(current_frame_);
        if (operator_state.play) {
          target_frame += frame_idx * step_size;
          // If beyond motion length, clamp to last frame (hold final pose)
          if (target_frame >= static_cast<int>(current_motion_->timesteps)) {
            target_frame = static_cast<int>(current_motion_->timesteps) - 1;
          }
        }
        
        const auto motion_smpl_poses = current_motion_->SmplPoses(target_frame);

        // If indexes are empty, gather all SMPL poses (all x, y, z coordinates)
        if (pose_indexes.empty()) {
          size_t frame_offset = offset + frame_idx * num_smpl_poses * 3;  // 3 coordinates per pose
          
          for (size_t p = 0; p < num_smpl_poses; ++p) {
            target_buffer[frame_offset + p * 3 + 0] = motion_smpl_poses[p][0]; // x
            target_buffer[frame_offset + p * 3 + 1] = motion_smpl_poses[p][1]; // y
            target_buffer[frame_offset + p * 3 + 2] = motion_smpl_poses[p][2]; // z
          }
        // If indexes are not empty, gather only the needed SMPL poses
        } else {
          size_t frame_offset = offset + frame_idx * pose_indexes.size() * 3; 
          for (size_t i = 0; i < pose_indexes.size(); i++) {
            size_t pose_idx = pose_indexes[i];
            target_buffer[frame_offset + i * 3 + 0] = motion_smpl_poses[pose_idx][0]; // x
            target_buffer[frame_offset + i * 3 + 1] = motion_smpl_poses[pose_idx][1]; // y
            target_buffer[frame_offset + i * 3 + 2] = motion_smpl_poses[pose_idx][2]; // z
          }
        }
      }
      
      return true;
    }
    
    // =========================================================================
    // VR 3/5-point observation helpers and gatherers
    //
    // VR tracking data can come from two sources:
    //   1. External input interface (ZMQ / ROS2) → use buffered values directly.
    //   2. Computed from motion body positions with per-body offsets, then
    //      normalised to the root body frame.
    //
    // The UpdateVR*PointIndices() helpers map the canonical VR body indices
    // (e.g. left wrist = body 28) to storage indices in the current
    // motion's BodyPartIndexes array (which varies between motions).
    // =========================================================================

    /// Map canonical VR 3-point body indices to current motion's storage indices.
    /// @return True if all 3 required indices were found.
    bool UpdateVR3PointIndices() {
      if (!current_motion_ || current_motion_->timesteps == 0) {
        return false;
      }
      
      auto body_part_indexes = current_motion_->BodyPartIndexes();
      
      // Reset indices
      actual_vr_3point_index = {-1, -1, -1};
      
      // Find positions of required indices
      for (size_t i = 0; i < body_part_indexes.size(); i++) {
        for (size_t j = 0; j < vr_3point_index.size(); j++) {
          if (body_part_indexes[i] == vr_3point_index[j] && actual_vr_3point_index[j] == -1) {
            actual_vr_3point_index[j] = static_cast<int>(i);
            break; // Take first occurrence, move to next body part
          }
        }
      }
      
      // Validate that all required indices were found
      for (size_t j = 0; j < actual_vr_3point_index.size(); j++) {
        if (actual_vr_3point_index[j] == -1) {
          // VR3Point index not found - will fall back to interface values
          return false;
        }
      }
      
      return true;
    }

    // Helper function to update VR3Point indices for current motion
    // Returns true if all indices found, false otherwise
    bool UpdateVR5PointIndices() {
      if (!current_motion_ || current_motion_->timesteps == 0) { return false; }

      auto body_part_indexes = current_motion_->BodyPartIndexes();

      // Reset indices
      actual_vr_5point_index = {-1, -1, -1, -1, -1};

      // Find positions of required indices
      for (size_t i = 0; i < body_part_indexes.size(); i++) {
        for (size_t j = 0; j < vr_5point_index.size(); j++) {
          if (body_part_indexes[i] == vr_5point_index[j] && actual_vr_5point_index[j] == -1) {
            actual_vr_5point_index[j] = static_cast<int>(i);
            break; // Take first occurrence, move to next body part
          }
        }
      }

      // Validate that all required indices were found
      for (size_t j = 0; j < actual_vr_5point_index.size(); j++) {
        if (actual_vr_5point_index[j] == -1) {
          // VR5Point index not found - will fall back to interface values
          return false;
        }
      }

      return true;
    }

    bool GatherVR3PointPosition(std::vector<double>& target_buffer, size_t offset) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }


      // 1. Input interface providing VR 3-point (ZMQ, ROS2) -> use buffer
      // 2. Otherwise -> compute from motion body positions with offsets
      bool use_buffered_vr3 = has_vr_3point_data_;
      
      if (use_buffered_vr3) {
        // Use VR 3-point data from input interface directly
        // The sender (ZMQ/ROS2/planner) has already applied offsets and root normalization
        std::copy(vr_3point_position_buffer_.begin(), vr_3point_position_buffer_.end(), target_buffer.begin() + offset);
        return true;
      }
      
      // No external VR 3-point data - compute from motion's body positions
      // Update VR3Point indices for current motion (different motions have different BodyPartIndexes)
      // If indices not found, fall back to buffered interface values (fallback to default values)
      if (!UpdateVR3PointIndices()) {
        std::copy(vr_3point_position_buffer_.begin(), vr_3point_position_buffer_.end(), target_buffer.begin() + offset);
        return true;
      }
      
      // read from current motion
      int frame = current_frame_ % current_motion_->timesteps;
      const auto& motion_body_pos = current_motion_->BodyPositions(frame);
      const auto& motion_body_quat = current_motion_->BodyQuaternions(frame);

      // VR 3-point offsets in body's local frame (matching ros2_input_handler.hpp and visualize_motion.py)
      // Order: left_wrist (index 0), right_wrist (index 1), head/torso (index 2)
      // NOTE: Y-axis is mirrored for right wrist (symmetric robot)
      constexpr std::array<std::array<double, 3>, 3> VR_3POINT_OFFSETS = {{
        {0.18, -0.025, 0.0},   // left wrist offset
        {0.18, +0.025, 0.0},   // right wrist offset (Y mirrored for symmetry)
        {0.0, 0.0, 0.35}       // head offset (applied to torso body)
      }};

      // Apply offsets to body positions to get VR 3-point positions
      std::array<double, 9> vr_3point_position;
      for (int i = 0; i < 3; ++i) {
        // Get body position and orientation
        const auto& body_pos = motion_body_pos[actual_vr_3point_index[i]];
        const auto& body_quat = motion_body_quat[actual_vr_3point_index[i]];
        
        // Rotate offset by body orientation to get offset in world frame
        auto offset_world = quat_rotate_d(body_quat, VR_3POINT_OFFSETS[i]);
        
        // Add rotated offset to body position to get VR point position
        vr_3point_position[i * 3 + 0] = body_pos[0] + offset_world[0];
        vr_3point_position[i * 3 + 1] = body_pos[1] + offset_world[1];
        vr_3point_position[i * 3 + 2] = body_pos[2] + offset_world[2];
      }

      // normalize positions to the root by - root_pos rotate and normalize the root_quat
      auto root_pos = current_motion_->BodyPositions(frame)[0];
      auto root_quat = current_motion_->BodyQuaternions(frame)[0];
      
      // Normalize each VR 3-point position relative to root
      // Apply inverse transformation: subtract root position, then rotate by inverse root quaternion
      auto root_quat_inv = quat_conjugate_d(root_quat); // Get inverse quaternion
      
      for (int i = 0; i < 3; ++i) {
        // Extract position for this VR point
        std::array<double, 3> point_pos = {
          vr_3point_position[i * 3 + 0],
          vr_3point_position[i * 3 + 1], 
          vr_3point_position[i * 3 + 2]
        };
        
        // Make position relative to root (subtract root position)
        std::array<double, 3> relative_pos = {
          point_pos[0] - root_pos[0],
          point_pos[1] - root_pos[1],
          point_pos[2] - root_pos[2]
        };
        
        // Rotate relative position by inverse root quaternion
        auto normalized_pos = quat_rotate_d(root_quat_inv, relative_pos);
        
        // Store normalized position back to the array
        vr_3point_position[i * 3 + 0] = normalized_pos[0];
        vr_3point_position[i * 3 + 1] = normalized_pos[1];
        vr_3point_position[i * 3 + 2] = normalized_pos[2];
      }
      
      std::copy(
        vr_3point_position.begin(),
        vr_3point_position.end(),
        target_buffer.begin() + offset
      );
      
      // Update buffer with the computed value from dataset 
      vr_3point_position_buffer_ = vr_3point_position;
      
      return true;
    }

    bool GatherVR3PointOrientation(std::vector<double>& target_buffer, size_t offset) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      
      bool use_buffered_vr3 = has_vr_3point_data_;

      if (use_buffered_vr3) {
        std::copy(vr_3point_orientation_buffer_.begin(), vr_3point_orientation_buffer_.end(), target_buffer.begin() + offset);
        return true;
      }
      
      // No external VR 3-point data - compute from motion's body positions
      // Update VR3Point indices for current motion (different motions have different BodyPartIndexes)
      // If indices not found, fall back to buffered interface values (fallback to default values)
      if (!UpdateVR3PointIndices()) {
        std::copy(vr_3point_orientation_buffer_.begin(), vr_3point_orientation_buffer_.end(), target_buffer.begin() + offset);
        return true;
      }

      // read from current motion
      int frame = current_frame_ % current_motion_->timesteps;
      const auto& motion_body_quat = current_motion_->BodyQuaternions(frame);

      // Copy quaternions to observation buffer (flatten 3x4D quaternions to 12 values)
      std::array<double, 12> vr_3point_orientation = {
        motion_body_quat[actual_vr_3point_index[0]][0], motion_body_quat[actual_vr_3point_index[0]][1], motion_body_quat[actual_vr_3point_index[0]][2], motion_body_quat[actual_vr_3point_index[0]][3], // Quat 0: w,x,y,z
        motion_body_quat[actual_vr_3point_index[1]][0], motion_body_quat[actual_vr_3point_index[1]][1], motion_body_quat[actual_vr_3point_index[1]][2], motion_body_quat[actual_vr_3point_index[1]][3], // Quat 1: w,x,y,z
        motion_body_quat[actual_vr_3point_index[2]][0], motion_body_quat[actual_vr_3point_index[2]][1], motion_body_quat[actual_vr_3point_index[2]][2], motion_body_quat[actual_vr_3point_index[2]][3]  // Quat 2: w,x,y,z
      };

      // Normalize quaternions relative to root quaternion: quat_mul(quat_inv(root_quat), vr_quat)
      auto root_quat = current_motion_->BodyQuaternions(frame)[0];
      auto root_quat_inv = quat_conjugate_d(root_quat); // Get inverse quaternion
      
      for (int i = 0; i < 3; ++i) {
        // Extract quaternion for this VR point
        std::array<double, 4> point_quat = {
          vr_3point_orientation[i * 4 + 0], // w
          vr_3point_orientation[i * 4 + 1], // x
          vr_3point_orientation[i * 4 + 2], // y
          vr_3point_orientation[i * 4 + 3]  // z
        };
        
        // Apply quaternion normalization: quat_mul(quat_inv(root_quat), vr_quat)
        auto normalized_quat = quat_mul_d(root_quat_inv, point_quat);
        
        // Store normalized quaternion back to the array
        vr_3point_orientation[i * 4 + 0] = normalized_quat[0]; // w
        vr_3point_orientation[i * 4 + 1] = normalized_quat[1]; // x
        vr_3point_orientation[i * 4 + 2] = normalized_quat[2]; // y
        vr_3point_orientation[i * 4 + 3] = normalized_quat[3]; // z
      }
      
      std::copy(
        vr_3point_orientation.begin(),
        vr_3point_orientation.end(),
        target_buffer.begin() + offset
      );
      
      // Update buffer with the computed value from dataset
      vr_3point_orientation_buffer_ = vr_3point_orientation;
      
      return true;
    }


    bool GatherVR5PointPosition(std::vector<double>& target_buffer, size_t offset) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }

      if (current_motion_ && current_motion_ == planner_motion_){
        // if planner motion, read from buffered interface data
        std::copy(vr_5point_position_buffer_.begin(), vr_5point_position_buffer_.end(), target_buffer.begin() + offset);
        return true;
      } else {
        // Update VR3Point indices for current motion (different motions have different BodyPartIndexes)
        // If indices not found, fall back to buffered interface values
        if (!UpdateVR5PointIndices()) {
          std::copy(vr_5point_position_buffer_.begin(), vr_5point_position_buffer_.end(), target_buffer.begin() + offset);
          return true;
        }
        
        // read from current motion
        int frame = current_frame_ % current_motion_->timesteps;
        const auto& motion_body_pos = current_motion_->BodyPositions(frame);
        const auto& motion_body_quat = current_motion_->BodyQuaternions(frame);

        // VR 3-point offsets in body's local frame (matching ros2_input_handler.hpp and visualize_motion.py)
        // Order: left_wrist (index 0), right_wrist (index 1), head/torso (index 2)
        // NOTE: Y-axis is mirrored for right wrist (symmetric robot)
        constexpr std::array<std::array<double, 3>, 5> VR_5POINT_OFFSETS = {
          std::array<double, 3>{0.0, 0.0, 0.0},   // left wrist offset
          std::array<double, 3>{0.0, 0.0, 0.0},   // right wrist offset (Y mirrored for symmetry)
          std::array<double, 3>{0.0, 0.0, 0.0},   // head offset (applied to torso body)
          std::array<double, 3>{0.0, 0.0, 0.0},   // left ankle offset
          std::array<double, 3>{0.0, 0.0, 0.0}    // right ankle offset
        };

        // Apply offsets to body positions to get VR 3-point positions
        std::array<double, 15> vr_5point_position;
        for (int i = 0; i < 5; ++i) {
          // Get body position and orientation
          const auto& body_pos = motion_body_pos[actual_vr_5point_index[i]];
          const auto& body_quat = motion_body_quat[actual_vr_5point_index[i]];
          
          // Rotate offset by body orientation to get offset in world frame
          auto offset_world = quat_rotate_d(body_quat, VR_5POINT_OFFSETS[i]);
          
          // Add rotated offset to body position to get VR point position
          vr_5point_position[i * 3 + 0] = body_pos[0] + offset_world[0];
          vr_5point_position[i * 3 + 1] = body_pos[1] + offset_world[1];
          vr_5point_position[i * 3 + 2] = body_pos[2] + offset_world[2];
        }

        // normalize positions to the root by - root_pos rotate and normalize the root_quat
        auto root_pos = current_motion_->BodyPositions(frame)[0];
        auto root_quat = current_motion_->BodyQuaternions(frame)[0];
        
        // Normalize each VR 3-point position relative to root
        // Apply inverse transformation: subtract root position, then rotate by inverse root quaternion
        auto root_quat_inv = quat_conjugate_d(root_quat); // Get inverse quaternion
        
        for (int i = 0; i < 5; ++i) {
          // Extract position for this VR point
          std::array<double, 3> point_pos = {
            vr_5point_position[i * 3 + 0],
            vr_5point_position[i * 3 + 1], 
            vr_5point_position[i * 3 + 2]
          };
          
          // Make position relative to root (subtract root position)
          std::array<double, 3> relative_pos = {
            point_pos[0] - root_pos[0],
            point_pos[1] - root_pos[1],
            point_pos[2] - root_pos[2]
          };
          
          // Rotate relative position by inverse root quaternion
          auto normalized_pos = quat_rotate_d(root_quat_inv, relative_pos);
          
          // Store normalized position back to the array
          vr_5point_position[i * 3 + 0] = normalized_pos[0];
          vr_5point_position[i * 3 + 1] = normalized_pos[1];
          vr_5point_position[i * 3 + 2] = normalized_pos[2];
        }
        
        std::copy(
          vr_5point_position.begin(),
          vr_5point_position.end(),
          target_buffer.begin() + offset
        );
        
        // Update buffer with the computed value from dataset 
        vr_5point_position_buffer_ = vr_5point_position;
        
        return true;
      }
      return false;
    }

    bool GatherVR5PointOrientation(std::vector<double>& target_buffer, size_t offset) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      
      if (current_motion_ && current_motion_ == planner_motion_){
        std::copy(vr_5point_orientation_buffer_.begin(), vr_5point_orientation_buffer_.end(), target_buffer.begin() + offset);
        return true;
      } else {
        // Update VR3Point indices for current motion (different motions have different BodyPartIndexes)
        // If indices not found, fall back to buffered interface values
        if (!UpdateVR5PointIndices()) {
          std::copy(vr_5point_orientation_buffer_.begin(), vr_5point_orientation_buffer_.end(), target_buffer.begin() + offset);
          return true;
        }
        
        // read from current motion
        int frame = current_frame_ % current_motion_->timesteps;
        const auto& motion_body_quat = current_motion_->BodyQuaternions(frame);

        // Copy quaternions to observation buffer (flatten 3x4D quaternions to 12 values)
        std::array<double, 20> vr_5point_orientation = {
          motion_body_quat[actual_vr_5point_index[0]][0], motion_body_quat[actual_vr_5point_index[0]][1], motion_body_quat[actual_vr_5point_index[0]][2], motion_body_quat[actual_vr_5point_index[0]][3], // Quat 0: w,x,y,z
          motion_body_quat[actual_vr_5point_index[1]][0], motion_body_quat[actual_vr_5point_index[1]][1], motion_body_quat[actual_vr_5point_index[1]][2], motion_body_quat[actual_vr_5point_index[1]][3], // Quat 1: w,x,y,z
          motion_body_quat[actual_vr_5point_index[2]][0], motion_body_quat[actual_vr_5point_index[2]][1], motion_body_quat[actual_vr_5point_index[2]][2], motion_body_quat[actual_vr_5point_index[2]][3], // Quat 2: w,x,y,z
          motion_body_quat[actual_vr_5point_index[3]][0], motion_body_quat[actual_vr_5point_index[3]][1], motion_body_quat[actual_vr_5point_index[3]][2], motion_body_quat[actual_vr_5point_index[3]][3], // Quat 3: w,x,y,z
          motion_body_quat[actual_vr_5point_index[4]][0], motion_body_quat[actual_vr_5point_index[4]][1], motion_body_quat[actual_vr_5point_index[4]][2], motion_body_quat[actual_vr_5point_index[4]][3]  // Quat 4: w,x,y,z
        };

        // Normalize quaternions relative to root quaternion: quat_mul(quat_inv(root_quat), vr_quat)
        auto root_quat = current_motion_->BodyQuaternions(frame)[0];
        auto root_quat_inv = quat_conjugate_d(root_quat); // Get inverse quaternion
        
        for (int i = 0; i < 5; ++i) {
          // Extract quaternion for this VR point
          std::array<double, 4> point_quat = {
            vr_5point_orientation[i * 4 + 0], // w
            vr_5point_orientation[i * 4 + 1], // x
            vr_5point_orientation[i * 4 + 2], // y
            vr_5point_orientation[i * 4 + 3]  // z
          };
          
          // Apply quaternion normalization: quat_mul(quat_inv(root_quat), vr_quat)
          auto normalized_quat = quat_mul_d(root_quat_inv, point_quat);
          
          // Store normalized quaternion back to the array
          vr_5point_orientation[i * 4 + 0] = normalized_quat[0]; // w
          vr_5point_orientation[i * 4 + 1] = normalized_quat[1]; // x
          vr_5point_orientation[i * 4 + 2] = normalized_quat[2]; // y
          vr_5point_orientation[i * 4 + 3] = normalized_quat[3]; // z
        }
        
        std::copy(
          vr_5point_orientation.begin(),
          vr_5point_orientation.end(),
          target_buffer.begin() + offset
        );
        
        // Update buffer with the computed value from dataset
        vr_5point_orientation_buffer_ = vr_5point_orientation;
        
        return true;
      }
      return false;
    }

    bool GatherVR3PointCompliance(std::vector<double>& target_buffer, size_t offset) {
      if (!current_motion_ || current_motion_->timesteps == 0) { 
        return false; 
      }
      // Compliance always comes from interface (not from motion dataset)
      std::copy(vr_3point_compliance_buffer_.begin(), vr_3point_compliance_buffer_.end(), target_buffer.begin() + offset);
      return true;
    }

    // =========================================================================
    // History-based observation gatherers (from StateLogger)
    //
    // These functions read past robot state from the StateLogger ring buffer
    // to provide temporal context to the policy.  They support multi-frame
    // history with configurable step size (e.g., 4 frames at 1× dt = last
    // 4 ticks; 10 frames at 2× dt = last 20 ticks sampled every other one).
    //
    // Each returns false if the required historical data is unavailable.
    // =========================================================================

    /// Gather historical body joint positions (num_frames × joints_per_frame).
    bool GatherHisBodyJointPositions(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 1, std::vector<int> body_part_indexes = {}, bool newest_first = false) {
      if (!state_logger_) { return false; }
      // step_size here means: sample every step_size * dt (e.g., step_size=2 means 0, 2*dt, 4*dt, ...)
      double sample_dt = control_dt_ * step_size;
      auto hist = state_logger_->GetLatest(static_cast<size_t>(num_frames), sample_dt, newest_first);
      
      // Check if we have valid historical data
      if (hist.empty() || hist[0].body_q.empty()) {
        std::cerr << "✗ Error: No historical joint position data available" << std::endl;
        return false;
      }
      const auto joints = static_cast<int>(hist[0].body_q.size());
      // Validate requested joint indexes
      for (int idx : body_part_indexes) {
        if (idx < 0 || idx >= joints) {
          std::cerr << "✗ Error: body joint index " << idx
                    << " is out of range [0, " << (joints - 1)
                    << "] in GatherHisBodyJointPositions" << std::endl;
          return false;
        }
      }

      for (int f = 0; f < num_frames; ++f) {
        const auto &entry = hist[static_cast<size_t>(f)];
        if (body_part_indexes.empty()) {
          // All joints
          size_t frame_offset = offset + static_cast<size_t>(f) * joints;
          if (!entry.body_q.empty()) {
            std::copy(entry.body_q.begin(), entry.body_q.begin() + joints, target_buffer.begin() + frame_offset);
          } else {
            std::fill_n(target_buffer.begin() + frame_offset, joints, 0.0);
          }
        } else {
          // Specific joints
          size_t frame_offset = offset + static_cast<size_t>(f) * body_part_indexes.size();
          if (!entry.body_q.empty()) {
            for (size_t i = 0; i < body_part_indexes.size(); ++i) {
              int idx = body_part_indexes[i];
              target_buffer[frame_offset + i] = (idx >= 0 && static_cast<size_t>(idx) < entry.body_q.size()) ? entry.body_q[static_cast<size_t>(idx)] : 0.0;
            }
          } else {
            std::fill_n(target_buffer.begin() + frame_offset, body_part_indexes.size(), 0.0);
          }
        }
      }
      return true;
    }

    bool GatherHisBodyJointVelocities(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 1, std::vector<int> body_part_indexes = {}, bool newest_first = false) {
      if (!state_logger_) { return false; }
      double sample_dt = control_dt_ * step_size;
      auto hist = state_logger_->GetLatest(static_cast<size_t>(num_frames), sample_dt, newest_first);
      
      // Check if we have valid historical data
      if (hist.empty() || hist[0].body_dq.empty()) {
        std::cerr << "✗ Error: No historical joint velocity data available" << std::endl;
        return false;
      }
      const auto joints = static_cast<int>(hist[0].body_dq.size());
      // Validate requested joint indexes
      for (int idx : body_part_indexes) {
        if (idx < 0 || idx >= joints) {
          std::cerr << "✗ Error: body joint index " << idx
                    << " is out of range [0, " << (joints - 1)
                    << "] in GatherHisBodyJointVelocities" << std::endl;
          return false;
        }
      }

      for (int f = 0; f < num_frames; ++f) {
        const auto &entry = hist[static_cast<size_t>(f)];
        if (body_part_indexes.empty()) {
          size_t frame_offset = offset + static_cast<size_t>(f) * joints;
          if (!entry.body_dq.empty()) {
            std::copy(entry.body_dq.begin(), entry.body_dq.begin() + joints, target_buffer.begin() + frame_offset);
          } else {
            std::fill_n(target_buffer.begin() + frame_offset, joints, 0.0);
          }
        } else {
          size_t frame_offset = offset + static_cast<size_t>(f) * body_part_indexes.size();
          if (!entry.body_dq.empty()) {
            for (size_t i = 0; i < body_part_indexes.size(); ++i) {
              int idx = body_part_indexes[i];
              target_buffer[frame_offset + i] = (idx >= 0 && static_cast<size_t>(idx) < entry.body_dq.size()) ? entry.body_dq[static_cast<size_t>(idx)] : 0.0;
            }
          } else {
            std::fill_n(target_buffer.begin() + frame_offset, body_part_indexes.size(), 0.0);
          }
        }
      }
      return true;
    }

    bool GatherHisLastActions(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 1, std::vector<int> body_part_indexes = {}, bool newest_first = false) {
      if (!state_logger_) { return false; }
      double sample_dt = control_dt_ * step_size;
      auto hist = state_logger_->GetLatest(static_cast<size_t>(num_frames), sample_dt, newest_first);
      
      // Check if we have valid historical data
      if (hist.empty() || hist[0].last_action.empty()) {
        std::cerr << "✗ Error: No historical last action data available" << std::endl;
        return false;
      }
      const auto joints = static_cast<int>(hist[0].last_action.size());
      // Validate requested joint indexes
      for (int idx : body_part_indexes) {
        if (idx < 0 || idx >= joints) {
          std::cerr << "✗ Error: body joint index " << idx
                    << " is out of range [0, " << (joints - 1)
                    << "] in GatherHisLastActions" << std::endl;
          return false;
        }
      }

      for (int f = 0; f < num_frames; ++f) {
        const auto &entry = hist[static_cast<size_t>(f)];
        if (body_part_indexes.empty()) {
          size_t frame_offset = offset + static_cast<size_t>(f) * joints;
          if (!entry.last_action.empty()) {
            std::copy(entry.last_action.begin(), entry.last_action.begin() + joints, target_buffer.begin() + frame_offset);
          } else {
            std::fill_n(target_buffer.begin() + frame_offset, joints, 0.0);
          }
        } else {
          size_t frame_offset = offset + static_cast<size_t>(f) * body_part_indexes.size();
          if (!entry.last_action.empty()) {
            for (size_t i = 0; i < body_part_indexes.size(); ++i) {
              int idx = body_part_indexes[i];
              target_buffer[frame_offset + i] = (idx >= 0 && static_cast<size_t>(idx) < entry.last_action.size()) ? entry.last_action[static_cast<size_t>(idx)] : 0.0;
            }
          } else {
            std::fill_n(target_buffer.begin() + frame_offset, body_part_indexes.size(), 0.0);
          }
        }
      }
      return true;
    }

    bool GatherHisBaseAngularVelocity(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 1, bool newest_first = false) {
      if (!state_logger_) { return false; }
      double sample_dt = control_dt_ * step_size;
      auto hist = state_logger_->GetLatest(static_cast<size_t>(num_frames), sample_dt, newest_first);
      
      // Check if we have valid historical data
      if (hist.empty()) {
        std::cerr << "✗ Error: No historical base angular velocity data available" << std::endl;
        return false;
      }
      
      for (int f = 0; f < num_frames; ++f) {
        const auto &entry = hist[static_cast<size_t>(f)];
        size_t frame_offset = offset + static_cast<size_t>(f) * 3;
        target_buffer[frame_offset + 0] = entry.base_ang_vel[0];
        target_buffer[frame_offset + 1] = entry.base_ang_vel[1];
        target_buffer[frame_offset + 2] = entry.base_ang_vel[2];
      }
      return true;
    }

    bool GatherHisGravityDir(std::vector<double>& target_buffer, size_t offset, int num_frames = 5, int step_size = 1, bool newest_first = false) {
      if (!state_logger_) { return false; }
      double sample_dt = control_dt_ * step_size;
      auto hist = state_logger_->GetLatest(static_cast<size_t>(num_frames), sample_dt, newest_first);
      
      // Check if we have valid historical data
      if (hist.empty()) {
        std::cerr << "✗ Error: No historical gravity direction data available" << std::endl;
        return false;
      }
      
      for (int f = 0; f < num_frames; ++f) {
        const auto &entry = hist[static_cast<size_t>(f)];
        auto gravity_dir_inv = quat_conjugate_d(entry.base_quat);
        std::array<double, 3> gravity_dir = quat_rotate_d(gravity_dir_inv, {0.0, 0.0, -1.0});
        size_t frame_offset = offset + static_cast<size_t>(f) * 3;
        target_buffer[frame_offset + 0] = gravity_dir[0];
        target_buffer[frame_offset + 1] = gravity_dir[1];
        target_buffer[frame_offset + 2] = gravity_dir[2];
      }
      return true;
    }

    // =========================================================================
    // Token / encoder observation gatherers
    //
    // The token state can be produced in two ways:
    //   1. Local encoder: GatherEncoderObservations() fills the encoder's
    //      input buffer, Encode() runs TensorRT inference, and the output
    //      tokens are copied into token_state_data_.
    //   2. External source: token_state_data_ was already populated in
    //      GatherInputInterfaceData() from ZMQ / ROS2.
    // =========================================================================

    /// Ease the token across a change of token source, then mirror the result
    /// into the observation buffer.
    ///
    /// Called at the tail of GatherTokenState() with token_state_data_ already
    /// holding this tick's raw token (external or encoder). token_state_data_ is
    /// rewritten in place so the blended value is what the policy consumes, what
    /// is published on the state port, and what a dataset records as
    /// action.motion_token — the recorded action always matches what the robot
    /// actually did.
    void BlendTokenAcrossSourceChange(std::vector<double>& target_buffer, size_t offset) {
      const bool was_active = token_blender_.active();
      token_blender_.Update(token_state_data_, is_using_encoder_);

      if (token_blender_.just_started()) {
        std::cout << "[TokenBlend] Token source -> "
                  << (is_using_encoder_ ? "local encoder (teleop)" : "external (VLA)")
                  << ", easing over " << token_blender_.blend_total() << " frames ("
                  << kTokenBlendSecs << "s)" << std::endl;
      } else if (was_active && !token_blender_.active()) {
        std::cout << "[TokenBlend] transition complete" << std::endl;
      }

      if (token_blender_.active() || was_active) {
        std::copy(token_state_data_.begin(), token_state_data_.end(),
                  target_buffer.begin() + offset);
      }
    }

    /// Populate the token_state observation (either from local encoder or external data).
    bool GatherTokenState(std::vector<double>& target_buffer, size_t offset) {
      VLOG(2) << "[GatherTokenState] Called - is_using_encoder: " << is_using_encoder_;

      if (!is_using_encoder_) {
        if (!GuardFeedbackFP32("external_token64", token_state_data_)) return false;
        // No encoder configured; use token_state_data_ (can be set externally via ROS2/ZMQ)
        VLOG(2) << "[GatherTokenState] Using external token data, size: " << token_state_data_.size();
        std::copy(token_state_data_.begin(), token_state_data_.end(), target_buffer.begin() + offset);
        VLOG(3) << "[GatherTokenState] External tokens copied to offset " << offset
                << ", first 3: [" << target_buffer[offset] << ", "
                << target_buffer[offset + 1] << ", " << target_buffer[offset + 2] << "]";
        BlendTokenAcrossSourceChange(target_buffer, offset);
        return true;
      }

      if (!encoder_engine_) {
        LOG(ERROR) << "[GatherTokenState] Encoder engine not initialized!";
        std::cerr << "✗ Error: Encoder engine not initialized!" << std::endl;
        return false;
      }

      VLOG(2) << "[GatherTokenState] Using local encoder, gathering encoder observations";

      // Gather encoder observations (populate encoder's internal input buffer)
      if (!GatherEncoderObservations()) {
        LOG(ERROR) << "[GatherTokenState] Failed to gather encoder observations";
        std::cerr << "✗ Error: Failed to gather encoder observations!" << std::endl;
        return false;
      }

      VLOG(2) << "[GatherTokenState] Running encoder inference";

      // Run encoder inference (handles CPU→GPU transfer, inference, GPU→CPU transfer)
      const auto encoder_started = std::chrono::steady_clock::now();
      if (!encoder_engine_->Encode()) {
        LOG(ERROR) << "[GatherTokenState] Encoder inference failed";
        std::cerr << "✗ Error: Encoder inference failed" << std::endl;
        return false;
      }
      encoder_inference_us_ = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - encoder_started).count();
      ReportFeedbackGraphRuntimeState();

      // Access encoded tokens from encoder's internal buffer (already populated by Encode)
      auto& token_buffer = encoder_engine_->GetTokenBuffer();
      const size_t token_dim = encoder_engine_->GetTokenDimension();
      if (!GuardFeedbackFP32("encoder_token64", token_buffer)) return false;

      VLOG(2) << "[GatherTokenState] Encoder inference complete, token_dim: " << token_dim;

      // Validate token dimension matches expected size
      if (token_dim != token_state_data_.size()) {
        LOG(ERROR) << "[GatherTokenState] Dimension mismatch - encoder output: " << token_dim
                  << ", expected: " << token_state_data_.size();
        std::cerr << "✗ Error: Encoder output dimension (" << token_dim
                  << ") doesn't match token state buffer size (" << token_state_data_.size() << ")!" << std::endl;
        return false;
      }

      for (size_t i = 0; i < token_dim; ++i) {
        const double v = static_cast<double>(token_buffer[i]);
        token_state_data_[i] = v;
        target_buffer[offset + i] = v;
      }

      VLOG(3) << "[GatherTokenState] Local encoder tokens copied, first 3: ["
              << token_state_data_[0] << ", " << token_state_data_[1] << ", " << token_state_data_[2] << "]";

      BlendTokenAcrossSourceChange(target_buffer, offset);
      return true;
    }

    bool GatherEncoderMode(std::vector<double>& target_buffer, size_t offset, int fill_zeros_num = 0) {
      target_buffer[offset] = static_cast<float>(current_motion_->GetEncodeMode());
      for (int i = 1; i <= fill_zeros_num; ++i) {
        target_buffer[offset + i] = 0;
      }
      return true;
    }

    bool GetFreshSparseRootPosition(
        std::array<double, 3>& position_w, double* age_ms = nullptr,
        std::uint64_t* generation = nullptr) const {
      if (sparse_reference_frame_ != SparseReferenceFrame::kGlobal) {
        position_w = {0.0, 0.0, 0.0};
        if (age_ms != nullptr) { *age_ms = 0.0; }
        if (generation != nullptr) { *generation = 0; }
        return true;
      }
      if (generation != nullptr) {
        *generation = sparse_root_generation_.load(std::memory_order_relaxed);
      }
      const auto root_data = sparse_root_localization_buffer_.GetDataWithTime();
      if (!root_data.data) {
        if (age_ms != nullptr) { *age_ms = -1.0; }
        return false;
      }
      const double sample_age_ms = root_data.GetAgeMs();
      if (age_ms != nullptr) { *age_ms = sample_age_ms; }
      if (sample_age_ms > static_cast<double>(SPARSE_ROOT_LATE_THRESHOLD.count())) {
        return false;
      }
      const auto& source = root_data.data->position();
      if (!std::isfinite(source[0]) || !std::isfinite(source[1]) ||
          !std::isfinite(source[2])) {
        return false;
      }
      position_w = {source[0], source[1], source[2]};
      return true;
    }

    void ClearSparseGlobalInputHold() {
      sparse_root_recovery_gate_.Reset();
      managed_root_reset_pending_ = false;
      sparse_global_hold_window_.reset();
      sparse_global_hold_session_initialized_ = false;
    }

    void RevokeManagedStart() {
      const bool was_permitted = operator_state.start_permitted.exchange(false);
      const bool had_start = operator_state.start.exchange(false);
      if (was_permitted || had_start) {
        input_interface_->TriggerSafetyReset();
        managed_root_reset_pending_ = true;
      }
    }

    bool EnterSparseGlobalInputHold(double root_age_ms) {
      if (sparse_reference_frame_ != SparseReferenceFrame::kGlobal ||
          sparse_root_recovery_gate_.IsHolding() ||
          !sparse_last_valid_root_position_w_.has_value()) {
        return false;
      }
      sparse_global_hold_root_position_w_ = *sparse_last_valid_root_position_w_;
      sparse_global_hold_window_ = sparse_last_effective_window_;
      sparse_global_hold_heading_alignment_wxyz_ =
          sparse_last_heading_alignment_wxyz_;
      sparse_global_hold_session_initialized_ = sparse_global_session_initialized_;
      sparse_global_hold_human_session_origin_w_ = sparse_human_session_origin_w_;
      sparse_global_hold_robot_session_origin_w_ = sparse_robot_session_origin_w_;
      sparse_root_recovery_gate_.Enter(
          sparse_root_generation_.load(std::memory_order_relaxed));
      if (managed_control_) {
        // The Input owner cancels the request and closes streaming. Locally
        // select canonical FK immediately, before its next 100 Hz callback.
        RevokeManagedStart();
        managed_root_reset_pending_ = true;
        sparse_exit_hold_pending_ = true;
        sparse_exit_hold_active_ = false;
      }
      std::cout << "[Sparse Human Global] Root localization missing/stale (age="
                << root_age_ms << "ms, limit="
                << SPARSE_ROOT_LATE_THRESHOLD.count()
                << (managed_control_
                    ? "ms); cancelling managed input and returning to canonical standing at the last root"
                    : "ms); freezing the last root and H-prime window while policy remains active")
                << std::endl;
      return true;
    }

    void ResetSparseGlobalSession() {
      if (sparse_reference_frame_ != SparseReferenceFrame::kGlobal) { return; }
      sparse_global_session_initialized_ = false;
      sparse_human_session_origin_w_ = {0.0, 0.0, 0.0};
      sparse_robot_session_origin_w_ = {0.0, 0.0, 0.0};
      sparse_startup_hold_.Reset();
    }

    void LogSparseGlobalDiagnostics(double root_age_ms) {
      if (sparse_reference_frame_ != SparseReferenceFrame::kGlobal) { return; }
      const auto& robot = sparse_diagnostics_.robot_root_position_w;
      const auto& human = sparse_diagnostics_.current_target_hips_position_w;
      const std::array<double, 3> error = {
          human[0] - robot[0], human[1] - robot[1], human[2] - robot[2]};
      const double norm = std::sqrt(
          error[0] * error[0] + error[1] * error[1] + error[2] * error[2]);
      if (logging_counter_ % 50 == 0) {
        std::cout << "[Sparse Human Global] root_age=" << root_age_ms
                  << "ms generation="
                  << sparse_root_generation_.load(std::memory_order_relaxed)
                  << " input_hold=" << sparse_root_recovery_gate_.IsHolding()
                  << " robot_root=[" << robot[0] << ", " << robot[1] << ", "
                  << robot[2] << "] target_hips=[" << human[0] << ", "
                  << human[1] << ", " << human[2] << "] error=[" << error[0]
                  << ", " << error[1] << ", " << error[2] << "] norm=" << norm
                  << std::endl;
      }
      if (sparse_root_tracking_file_ && *sparse_root_tracking_file_) {
        *sparse_root_tracking_file_
            << logging_counter_ << ",global," << root_age_ms << ','
            << sparse_root_generation_.load(std::memory_order_relaxed) << ','
            << sparse_root_recovery_gate_.IsHolding();
        for (double value : robot) { *sparse_root_tracking_file_ << ',' << value; }
        for (double value : human) { *sparse_root_tracking_file_ << ',' << value; }
        for (double value : error) { *sparse_root_tracking_file_ << ',' << value; }
        *sparse_root_tracking_file_ << ',' << norm << '\n';
      }
    }

    /** Lazily build the sparse FK model and resolve its five link indices.
     *
     * Shared by the v1 and v6 gatherers so the two cannot end up with different
     * link tables. Note the relative model path: the binary must run with
     * deploy as its working directory.
     */
    bool EnsureSparseRobotFk() {
      if (sparse_robot_fk_) {
        return true;
      }
      try {
        const auto fk_path = !feedback_reference_fk_model_.empty()
            ? feedback_reference_fk_model_ : std::string("g1/g1_29dof.xml");
        sparse_robot_fk_ = std::make_unique<RobotFK>(fk_path);
        if (sparse_robot_fk_->NumJoints() != 30) {
          throw std::runtime_error("Feedback reference_fk_model must contain pelvis and exactly29 articulatedjoint bodies, without fixed hand subtrees");
        }
        const std::array<std::string, 5> link_names = {
            "pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
            "left_ankle_roll_link", "right_ankle_roll_link"};
        for (std::size_t i = 0; i < link_names.size(); ++i) {
          sparse_robot_link_indices_[i] = sparse_robot_fk_->FindNodeIndex(link_names[i]);
          if (sparse_robot_link_indices_[i] < 0) {
            throw std::runtime_error("Sparse FK link not found: " + link_names[i]);
          }
        }
        LOG(INFO) << "Initialized sparse encoder robot FK";
      } catch (const std::exception& error) {
        LOG(ERROR) << "Failed to initialize sparse encoder FK: " << error.what();
        sparse_robot_fk_.reset();
        return false;
      }
      return true;
    }

    /**
     * Encoder input from a protocol-v6 body-frame target.
     *
     * The sender has already placed the target, so this only supplies the two
     * forward-kinematics error terms. No heading alignment, no reference-frame
     * config, no session state.
     *
     * With no live v6 packet it falls through to the v1 gatherer, which owns
     * the startup and exit hold machinery. That is deliberate rather than
     * lazy: a hold target has to stay frozen in the world frame so that robot
     * motion shows up as tracking error. Freezing the v6 numbers instead would
     * pin the target to the base and let it rotate with the robot -- no
     * restoring force, and positive feedback on base attitude.
     */
    bool GatherSparseObservationV6(std::vector<double>& target_buffer, size_t offset) {
      if (!has_sparse_direct_data_ || !sparse_direct_window_buffer_.IsComplete()) {
        return GatherSparseObservationV1(target_buffer, offset);
      }
      if (!state_logger_) {
        return false;
      }

      auto history = state_logger_->GetLatest(1, control_dt_);
      if (history.empty() || history[0].body_q.size() < 29) {
        return false;
      }
      if (!EnsureSparseRobotFk()) {
        return false;
      }

      // StateLogger body_q uses the same joint slots as reference joint_pos but
      // stores offsets from the hardware default pose. Reconstruct actual angles.
      std::array<double, 29> actual_joint_positions{};
      for (std::size_t i = 0; i < actual_joint_positions.size(); ++i) {
        actual_joint_positions[i] = history[0].body_q[i] + default_angles[mujoco_to_isaaclab[i]];
      }

      std::vector<double> sparse_observation;
      sparse_diagnostics_.collect_visualization = publish_sparse_diagnostics_;
      if (!BuildSparseObservationV6(
              *sparse_robot_fk_, sparse_direct_window_buffer_, history[0].base_quat,
              actual_joint_positions, sparse_robot_link_indices_, sparse_observation,
              &sparse_diagnostics_)) {
        LOG(ERROR) << "Failed to build the protocol-v6 sparse observation";
        return false;
      }
      sparse_diagnostics_.has_live_sparse_window = true;
      // Remember where this target sits in the world, for the handback. Doing
      // it here rather than at the Enter press is not an optimisation: the base
      // attitude that makes the conversion meaningful is this tick's.
      {
        SparseHumanWindow world_window;
        if (SparseDirectWindowToWorld(sparse_direct_window_buffer_,
                                      history[0].base_quat, world_window)) {
          sparse_last_v6_world_window_ = std::move(world_window);
        }
      }
      if (offset + sparse_observation.size() > target_buffer.size()) {
        return false;
      }
      std::copy(sparse_observation.begin(), sparse_observation.end(),
                target_buffer.begin() + offset);
      // Published only after the vector has landed in the encoder input buffer,
      // so a recorded tick is never a value the network did not receive.
      if (publish_sparse_diagnostics_) {
        sparse_diagnostics_.has_encoder_observation =
            sparse_observation.size() ==
            SparseObservationV1Diagnostics::kObservationDimension;
        if (sparse_diagnostics_.has_encoder_observation) {
          std::copy(sparse_observation.begin(), sparse_observation.end(),
                    sparse_diagnostics_.encoder_observation.begin());
        }
        sparse_diagnostics_buffer_.SetData(sparse_diagnostics_);
      }
      return true;
    }

    bool GatherSparseObservationV1(std::vector<double>& target_buffer, size_t offset) {
      if (!state_logger_) {
        return false;
      }

      auto history = state_logger_->GetLatest(1, control_dt_);
      if (history.empty() || history[0].body_q.size() < 29) {
        return false;
      }

      if (!EnsureSparseRobotFk()) {
        return false;
      }

      // StateLogger body_q uses the same joint slots as reference joint_pos but
      // stores offsets from the hardware default pose. Reconstruct actual angles.
      std::array<double, 29> actual_joint_positions{};
      for (std::size_t i = 0; i < actual_joint_positions.size(); ++i) {
        actual_joint_positions[i] = history[0].body_q[i] + default_angles[mujoco_to_isaaclab[i]];
      }

      const SparseHumanWindow* sparse_window = &sparse_human_window_buffer_;
      std::array<double, 4> heading_alignment = ComputeApplyDeltaHeading();
      std::array<double, 3> robot_root_position_w = {0.0, 0.0, 0.0};
      double root_age_ms = 0.0;
      const bool use_global_hold =
          sparse_reference_frame_ == SparseReferenceFrame::kGlobal &&
          sparse_root_recovery_gate_.IsHolding();
      const bool use_saved_global_window = use_global_hold &&
          sparse_global_hold_window_.has_value() && !sparse_timing_hold_active_ &&
          !(managed_control_ && (sparse_exit_hold_pending_ || sparse_exit_hold_active_));
      if (use_global_hold) {
        robot_root_position_w = sparse_global_hold_root_position_w_;
        const auto root_data = sparse_root_localization_buffer_.GetDataWithTime();
        root_age_ms = root_data.GetAgeMs();
        if (use_saved_global_window) {
          sparse_window = &*sparse_global_hold_window_;
          heading_alignment = sparse_global_hold_heading_alignment_wxyz_;
        }
      } else if (!GetFreshSparseRootPosition(robot_root_position_w, &root_age_ms)) {
        return false;
      }
      SparseObservationV1Config sparse_config;
      sparse_config.reference_frame = sparse_reference_frame_;
      sparse_config.robot_root_position_w = robot_root_position_w;
      const bool live_sparse_window =
          has_sparse_human_data_ && sparse_human_window_buffer_.HasMinimumFrames();
      const bool use_sparse_planner = !sparse_timing_hold_active_ &&
          !(managed_control_ && sparse_exit_hold_pending_) &&
          !live_sparse_window && planner_ &&
          planner_->planner_state_.enabled && planner_->planner_state_.initialized &&
          current_motion_ == planner_motion_ && current_motion_->timesteps > 0;
      // GatherObservations holds current_motion_mutex_: sample the same blended
      // trajectory and cursor used by the control loop, never the raw TRT output.
      if (!use_global_hold && use_sparse_planner != sparse_planner_active_) {
        planner_stand_measurement_.Reset();
        planner_idle_hold_.Reset();
        planner_heading_lead_.Reset();
        if (const auto command = movement_state_buffer_.GetDataWithTime().data)
          planner_idle_previous_facing_ = command->facing_direction;
        const bool leaving_planner = sparse_planner_active_;
        sparse_planner_active_ = use_sparse_planner;
        ResetSparseGlobalSession();
        if (use_sparse_planner) {
          sparse_exit_hold_pending_ = false;
          sparse_exit_hold_active_ = false;
          std::cout << "[Sparse Planner] Using G1 motion FK five-point targets" << std::endl;
        } else if (leaving_planner && !live_sparse_window) {
          sparse_exit_hold_pending_ = true;
          std::cout << "[Sparse Planner] Disabled; capturing standing hold" << std::endl;
        }
      }
      if (use_saved_global_window) {
        // The root and complete temporal target are deliberately held constant;
        // current robot FK/proprioception below still update every control tick.
      } else if (use_sparse_planner) {
        if (!BuildSparseMotionWindow(
                *sparse_robot_fk_, *current_motion_, current_frame_, operator_state.play,
                sparse_robot_link_indices_, sparse_planner_window_)) {
          LOG(ERROR) << "Failed to build sparse planner FK window";
          return false;
        }
        sparse_window = &sparse_planner_window_;
        if (planner_tuning_.heading_lead_bleed)
          heading_alignment=planner_heading_lead_.Apply(heading_alignment,
              sparse_planner_window_.orientations[5], history[0].base_quat, control_dt_);
        if (planner_tuning_.idle_stand_hold) {
          if (!planner_canonical_stand_.HasMinimumFrames()) {
            std::array<double,29> standing{};
            for (int i=0;i<29;++i) standing[i]=default_angles[mujoco_to_isaaclab[i]];
            // Use the public policy's standing pose for the idle reference.
            if (!BuildSparseRobotHoldWindow(*sparse_robot_fk_,{0.,0.,0.},{1.,0.,0.,0.},
                    standing,sparse_robot_link_indices_,planner_canonical_stand_)) return false;
          }
          if (!planner_stand_measurement_.Update(*sparse_robot_fk_,sparse_robot_link_indices_,
                  history[0].base_quat,actual_joint_positions,control_dt_)) return false;
          bool idle=false;
          if (const auto command=movement_state_buffer_.GetDataWithTime().data) {
            idle=command->locomotion_mode==0 &&
                std::hypot(command->movement_direction[0],command->movement_direction[1])<1e-6 &&
                command->facing_direction==planner_idle_previous_facing_;
            planner_idle_previous_facing_=command->facing_direction;
          }
          const std::string previous_phase=planner_idle_hold_.Name();
          if (!planner_idle_hold_.Apply(sparse_planner_window_,heading_alignment,
                  planner_stand_measurement_.window,planner_canonical_stand_,idle,
                  planner_stand_measurement_.speed,planner_stand_measurement_.tilt)) return false;
          // Apply() resolves the complete window into the relocate frame once.
          heading_alignment={1.,0.,0.,0.};
          if (previous_phase!=planner_idle_hold_.Name())
            std::cout << "[Planner idle hold] " << planner_idle_hold_.Name()
                      << " speed=" << planner_stand_measurement_.speed
                      << " tilt_deg=" << planner_stand_measurement_.tilt*180./M_PI << std::endl;
        }
        // Use the normal motion heading alignment captured by UpdateHeadingState;
        // do not re-align to the robot's changing yaw on every tick.
        if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal &&
            !sparse_global_session_initialized_) {
          const auto& hips = sparse_window->positions[0];
          sparse_human_session_origin_w_ = {hips[0], hips[1], 0.0};
          sparse_robot_session_origin_w_ = {
              robot_root_position_w[0], robot_root_position_w[1], 0.0};
          sparse_global_session_initialized_ = true;
        }
      } else if (!live_sparse_window) {
        if (sparse_exit_hold_pending_) {
          // Enter has just disabled a live v5 session.  Keep policy inference
          // active, but replace the old startup target with canonical standing
          // at the robot's current heading. Capture the global position once;
          // GetFreshSparseRootPosition returns the virtual origin for relocate.
          std::array<double, 29> standing_joint_positions{};
          for (std::size_t i = 0; i < standing_joint_positions.size(); ++i) {
            standing_joint_positions[i] =
                default_angles[mujoco_to_isaaclab[i]];
          }
          SparseHumanWindow exit_hold_window;
          if (!BuildSparseRobotHoldWindow(
                  *sparse_robot_fk_, robot_root_position_w,
                  calc_heading_quat_d(history[0].base_quat),
                  standing_joint_positions, sparse_robot_link_indices_,
                  exit_hold_window)) {
            LOG(ERROR) << "Failed to capture Sparse Human exit hold target";
            return false;
          }
          sparse_exit_hold_window_ = std::move(exit_hold_window);
          sparse_exit_hold_pending_ = false;
          sparse_exit_hold_active_ = true;
          // Preserve the legacy v6 transition. Managed input and source timeout
          // below instead capture the live robot FK in the canonical frame.
          sparse_exit_hold_blend_idx_ = -1;
          sparse_exit_hold_blend_from_.reset();
          if (kPauseSettleSecs > 0.0 && sparse_last_v6_world_window_.has_value() &&
              sparse_last_v6_world_window_->NumFrames() ==
                  sparse_exit_hold_window_->NumFrames()) {
            sparse_exit_hold_blend_from_ = sparse_last_v6_world_window_;
            sparse_exit_hold_blend_total_ = std::max(
                1, static_cast<int>(kPauseSettleSecs / control_dt_ + 0.5));
            sparse_exit_hold_blend_idx_ = 0;
          }
          if (sparse_timing_hold_active_ || managed_control_) {
            // Capture live FK in exactly the hold target's world/frame. Blending
            // H-prime coordinates directly into robot FK would mix coordinate systems.
            SparseHumanWindow actual_hold;
            if (!BuildSparseRobotHoldWindow(*sparse_robot_fk_, robot_root_position_w,
                    history[0].base_quat, actual_joint_positions,
                    sparse_robot_link_indices_, actual_hold)) return false;
            sparse_exit_hold_blend_from_ = std::move(actual_hold);
            sparse_exit_hold_blend_total_ = std::max(1, static_cast<int>(0.200/control_dt_ + .5));
            sparse_exit_hold_blend_idx_ = 0;
          }
          LOG(INFO) << "Captured yaw-aligned canonical Sparse Human exit hold target"
                    << ((sparse_timing_hold_active_ || managed_control_) ? ", easing from live FK over 200 ms"
                        : sparse_exit_hold_blend_idx_ >= 0 ? ", easing into it over kPauseSettleSecs" : "");
        }

        if (sparse_exit_hold_active_ &&
            sparse_exit_hold_window_.has_value()) {
          sparse_window = &sparse_exit_hold_window_.value();
          if (sparse_exit_hold_blend_idx_ >= 0 &&
              sparse_exit_hold_blend_idx_ < sparse_exit_hold_blend_total_ &&
              sparse_exit_hold_blend_from_.has_value()) {
            // alpha runs 1/N .. 1, so the last tick lands exactly on the hold
            // and the ease cannot leave a residual offset behind.
            ++sparse_exit_hold_blend_idx_;
            const double alpha =
                static_cast<double>(sparse_exit_hold_blend_idx_) /
                static_cast<double>(sparse_exit_hold_blend_total_);
            if (InterpolateSparseHumanWindow(*sparse_exit_hold_blend_from_,
                                             *sparse_exit_hold_window_, alpha,
                                             sparse_exit_hold_blend_window_)) {
              sparse_window = &sparse_exit_hold_blend_window_;
            }
            if (sparse_exit_hold_blend_idx_ >= sparse_exit_hold_blend_total_) {
              sparse_exit_hold_blend_from_.reset();
              sparse_exit_hold_blend_idx_ = -1;
            }
          }
        } else {
          // Ease from measured FK to upright default standing over 200 ms.
          // Freeze both endpoints once: entry pitch/roll must not become a
          // permanent target, and live tracking error must not move that target.
          if (!sparse_startup_hold_.IsInitialized()) {
            std::array<double, 29> standing_joint_positions{};
            for (std::size_t i = 0; i < standing_joint_positions.size(); ++i) {
              standing_joint_positions[i] = default_angles[mujoco_to_isaaclab[i]];
            }
            if (!sparse_startup_hold_.Initialize(
                    *sparse_robot_fk_, robot_root_position_w,
                    history[0].base_quat, actual_joint_positions,
                    standing_joint_positions, sparse_robot_link_indices_,
                    std::max(1, static_cast<int>(0.200 / control_dt_ + 0.5)))) {
              LOG(ERROR) << "Failed to capture Sparse Human startup hold target";
              return false;
            }
            LOG(INFO) << "Captured yaw-aligned canonical Sparse Human startup hold target, "
                         "easing from live FK over 200 ms";
          }
          sparse_window = sparse_startup_hold_.Advance();
          if (!sparse_window) return false;
        }
        // Both hold windows come from BuildSparseRobotHoldWindow — the robot's
        // own FK in its own frame — so the H-prime->robot half of the alignment
        // must not be applied a second time. Keep the operator's q/e yaw offset
        // though: relocate puts the window's frame-zero hips on the pelvis, so
        // rotating the target by it is exactly a turn-in-place command, and no
        // sparse observation other than this one reads delta_heading (the dense
        // configs get it via motion_anchor_orientation). Global rotates about
        // its session origin, not the pelvis, and that origin is not locked
        // while holding, so it keeps the previous identity behaviour.
        heading_alignment = {1.0, 0.0, 0.0, 0.0};
        if (sparse_reference_frame_ == SparseReferenceFrame::kRelocate) {
          const auto heading_state_data =
              heading_state_buffer_.GetDataWithTime().data;
          if (heading_state_data && heading_state_data->delta_heading != 0.0) {
            heading_alignment =
                euler_z_to_quat_d(heading_state_data->delta_heading);
          }
        }
      } else if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal &&
                 !sparse_global_session_initialized_) {
        const auto& human_hips = sparse_human_window_buffer_.positions[0];
        sparse_human_session_origin_w_ = {human_hips[0], human_hips[1], 0.0};
        sparse_robot_session_origin_w_ = {
            robot_root_position_w[0], robot_root_position_w[1], 0.0};
        sparse_global_session_initialized_ = true;
        std::cout << "[Sparse Human Global] Locked session alignment: human_xy=["
                  << human_hips[0] << ", " << human_hips[1] << "] robot_xy=["
                  << robot_root_position_w[0] << ", " << robot_root_position_w[1]
                  << "] (z preserved)" << std::endl;
      }

      if (sparse_timing_hold_active_ || (managed_control_ && sparse_exit_hold_active_)) {
        // These are robot FK targets, already in the held/live robot world.
        heading_alignment = {1.0, 0.0, 0.0, 0.0};
        sparse_config.human_session_origin_w = {0.0, 0.0, 0.0};
        sparse_config.robot_session_origin_w = {0.0, 0.0, 0.0};
      } else if (use_global_hold && sparse_global_hold_session_initialized_) {
        sparse_config.human_session_origin_w =
            sparse_global_hold_human_session_origin_w_;
        sparse_config.robot_session_origin_w =
            sparse_global_hold_robot_session_origin_w_;
      } else if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal &&
                 sparse_global_session_initialized_) {
        sparse_config.human_session_origin_w = sparse_human_session_origin_w_;
        sparse_config.robot_session_origin_w = sparse_robot_session_origin_w_;
      }

      std::vector<double> sparse_observation;
      sparse_diagnostics_.collect_visualization =
          publish_sparse_diagnostics_ || debug_snapshot_enabled_ || hybrid_input_;
      sparse_diagnostics_.has_encoder_observation = false;
      if (!BuildSparseObservationV1(
              *sparse_robot_fk_, *sparse_window, heading_alignment,
              history[0].base_quat, actual_joint_positions, sparse_robot_link_indices_,
              sparse_config, sparse_observation, &sparse_diagnostics_)) {
        return false;
      }
      if (hybrid_input_) {
        if (!live_sparse_window) { hybrid_pose_accepted_ = false; hybrid_pose_blocked_ = false; }
        if (live_sparse_window && !hybrid_pose_accepted_) {
          double max_position = 0., max_angle = 0.;
          for (std::size_t i=0;i<SparseHumanWindow::kNumPoints;++i) {
            double d2=0., dot=0.;
            for(int j=0;j<3;++j) {
              const double d=sparse_diagnostics_.current_target_positions_w[i][j]-sparse_diagnostics_.current_robot_positions_w[i][j];
              d2+=d*d;
            }
            for(int j=0;j<4;++j) dot+=sparse_diagnostics_.current_target_orientations_wxyz[i][j]*sparse_diagnostics_.current_robot_orientations_wxyz[i][j];
            max_position=std::max(max_position,std::sqrt(d2));
            max_angle=std::max(max_angle,2.*std::acos(std::clamp(std::abs(dot),0.,1.)));
          }
          if (hybrid_pose_blocked_ || max_position>.25 || max_angle>M_PI/3.) {
            hybrid_pose_blocked_=true;
            LOG(WARNING)<<"[Hybrid] Pose entry rejected: position="<<max_position<<" m, angle="<<max_angle<<" rad; align pose and explicitly retry";
            input_interface_->TriggerSafetyReset();
            // This tick must not feed the rejected target into the policy.
            SparseHumanWindow actual_hold;
            if(!BuildSparseRobotHoldWindow(*sparse_robot_fk_, robot_root_position_w,
                history[0].base_quat,actual_joint_positions,sparse_robot_link_indices_,actual_hold)) return false;
            auto hold_config=sparse_config;
            hold_config.human_session_origin_w={0.,0.,0.}; hold_config.robot_session_origin_w={0.,0.,0.};
            if(!BuildSparseObservationV1(*sparse_robot_fk_,actual_hold,{1.,0.,0.,0.},history[0].base_quat,
                actual_joint_positions,sparse_robot_link_indices_,hold_config,sparse_observation,&sparse_diagnostics_)) return false;
          } else hybrid_pose_accepted_=true;
        }
      }
      sparse_diagnostics_.has_live_sparse_window =
          has_sparse_human_data_ && sparse_human_window_buffer_.HasMinimumFrames();
      if (offset + sparse_observation.size() > target_buffer.size()) {
        return false;
      }
      std::copy(sparse_observation.begin(), sparse_observation.end(), target_buffer.begin() + offset);
      // Published only after the vector has actually landed in the encoder
      // input buffer, so a recorded tick is never a value the network did not
      // receive. target_buffer is encoder_obs_buffer_, which is cast to float
      // straight into the ONNX input, so this copy is that input bit for bit.
      if (publish_sparse_diagnostics_ || debug_snapshot_enabled_) {
        sparse_diagnostics_.has_encoder_observation =
            sparse_observation.size() ==
            SparseObservationV1Diagnostics::kObservationDimension;
        if (sparse_diagnostics_.has_encoder_observation) {
          std::copy(sparse_observation.begin(), sparse_observation.end(),
                    sparse_diagnostics_.encoder_observation.begin());
        }
        if (publish_sparse_diagnostics_) {
          sparse_diagnostics_buffer_.SetData(sparse_diagnostics_);
        }
      }
      if (!use_global_hold) {
        sparse_last_valid_root_position_w_ = robot_root_position_w;
        sparse_last_effective_window_ = *sparse_window;
        sparse_last_heading_alignment_wxyz_ = heading_alignment;
      } else if (!sparse_global_hold_window_.has_value()) {
        // Covers the rare case where root input expires before the first policy
        // observation; freeze the startup-hold window constructed above.
        sparse_global_hold_window_ = *sparse_window;
        sparse_global_hold_heading_alignment_wxyz_ = heading_alignment;
      }
      if (use_global_hold && !sparse_global_hold_session_initialized_ &&
          sparse_global_session_initialized_) {
        sparse_global_hold_session_initialized_ = true;
        sparse_global_hold_human_session_origin_w_ = sparse_human_session_origin_w_;
        sparse_global_hold_robot_session_origin_w_ = sparse_robot_session_origin_w_;
      }
      LogSparseGlobalDiagnostics(root_age_ms);
      return true;
    }

    template <class Values>
    bool GuardFeedbackFP32(const char* phase, const Values& values) {
      if (!feedback_deployment_ || anchor::feedback::AllFiniteFP32(values)) return true;
      LOG(ERROR) << "[FeedbackValidation] nonfinite FP32 values phase=" << phase;
      std::cerr << "[FeedbackValidation] phase=" << phase
                << " rejected before action publication; error_source="
                << anchor::feedback::ErrorSourceName(feedback_error_source_) << std::endl;
      if (debug_snapshot_enabled_) {
        std::ofstream failure(debug_snapshot_dir_ / "validation_failure.txt");
        failure << "phase=" << phase << '\n' << "error_source="
                << anchor::feedback::ErrorSourceName(feedback_error_source_) << '\n';
      }
      return false;
    }

    bool GatherFeedbackSparseObservation(std::vector<double>& target, std::size_t offset) {
      if (!feedback_deployment_) return false;
      return feedback_sparse_cache_.CopyTo(target, offset, [this](std::vector<double>& values) {
        const bool has_reference =
            has_sparse_human_data_ && sparse_human_window_buffer_.HasMinimumFrames();
        const auto input_action = anchor::feedback::SelectSparseInputAction(
            feedback_error_source_, is_using_encoder_, has_reference);
        if (input_action != anchor::feedback::SparseInputAction::kGatherReferenceOrExplicitHold) {
          // Pure external tokens have no matching input-side target. Never
          // substitute an unrelated standing window for reference feedback.
          if (input_action == anchor::feedback::SparseInputAction::kRejectMissingReference) {
            LOG(ERROR) << "[Feedback] reference requires a matching complete five-point target";
            return false;
          }
          const auto neutral = anchor::feedback::NeutralSparseObservation();
          values.assign(neutral.begin(), neutral.end());
          return true;
        }
        // Local encoder retains the explicit startup/exit/timing hold policy.
        // It shares exactly the same selected target with decoder this tick.
        return GatherSparseObservationV1(values, 0);
      });
    }

    bool GatherFeedbackErrorSource(std::vector<double>& target, std::size_t offset) {
      if (!feedback_deployment_ || offset >= target.size()) return false;
      target[offset] = anchor::feedback::SourceBit(feedback_error_source_);
      return true;
    }

    // =========================================================================
    // Observation registry
    //
    // Single source of truth mapping observation names (as they appear in
    // observation_config.yaml) to their dimension and gatherer lambda.
    // Both the policy and encoder observation systems use this registry.
    // =========================================================================

    /// Build the complete observation registry (name, dimension, gatherer function).
    std::vector<ObservationRegistry> GetObservationRegistry() {
      // Use token dimension from encoder config (defaults to 64 if not configured)
      size_t token_dim = (encoder_config_.dimension > 0) ? encoder_config_.dimension : 64;
      return {{"token_state", token_dim, [this](std::vector<double>& buf, size_t offset) { return GatherTokenState(buf, offset); }},
              {"encoder_mode", 3, [this](std::vector<double>& buf, size_t offset) { return GatherEncoderMode(buf, offset, 2); }},
              {"encoder_mode_4", 4, [this](std::vector<double>& buf, size_t offset) { return GatherEncoderMode(buf, offset, 3); }},
              {anchor::feedback::kSparseObservation, 324, [this](std::vector<double>& buf, size_t offset) { return GatherFeedbackSparseObservation(buf, offset); }},
              {anchor::feedback::kSourceObservation, 1, [this](std::vector<double>& buf, size_t offset) { return GatherFeedbackErrorSource(buf, offset); }},
              {"sparse_observation_v1", 324, [this](std::vector<double>& buf, size_t offset) { return GatherSparseObservationV1(buf, offset); }},
              // v6 changes where 180 of these numbers come from, not how many
              // there are, so the encoder and its config are unchanged.
              {"sparse_observation_v6", 324, [this](std::vector<double>& buf, size_t offset) { return GatherSparseObservationV6(buf, offset); }},
              {"motion_joint_positions", 29, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 1, 1); }},
              {"motion_joint_velocities", 29, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 1, 1); }},
              {"motion_anchor_orientation", 6, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 1, 1); }},
              {"motion_root_z_position", 1, [this](std::vector<double>& buf, size_t offset) { return GatherMotionRootZPositionMultiFrame(buf, offset, 1, 1); }},
              {"motion_root_z_position_10frame_step5", 10, [this](std::vector<double>& buf, size_t offset) { return GatherMotionRootZPositionMultiFrame(buf, offset, 10, 5); }},
              {"motion_root_z_position_10frame_step1", 10, [this](std::vector<double>& buf, size_t offset) { return GatherMotionRootZPositionMultiFrame(buf, offset, 10, 1); }},
              {"motion_root_z_position_3frame_step1", 3, [this](std::vector<double>& buf, size_t offset) { return GatherMotionRootZPositionMultiFrame(buf, offset, 3, 1); }},
              {"motion_anchor_orientation_10frame_step5", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 5); }},
              {"motion_anchor_orientation_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 1); }},
              // Heading-only variants (mode=1): use robot yaw-only quaternion
              // Matches Python heading setting: quat_mul(quat_inv(get_heading_q(robot_pelvis_quat)), ref_quat)
              {"motion_anchor_orientation_heading", 6, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 1, 1, 1); }},
              {"motion_anchor_orientation_heading_10frame_step5", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 5, 1); }},
              {"motion_anchor_orientation_heading_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 1, 1); }},
              // Refheading variants (mode=2): use reference first-frame yaw-only quaternion (no robot state)
              // Matches Python refheading setting: quat_mul(quat_inv(get_heading_q(ref_first_frame)), ref_quat)
              {"motion_anchor_orientation_refheading", 6, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 1, 1, 2); }},
              {"motion_anchor_orientation_refheading_10frame_step5", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 5, 2); }},
              {"motion_anchor_orientation_refheading_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 1, 2); }},
              {"motion_joint_positions_10frame_step5", 290, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 10, 5); }},
              {"motion_joint_velocities_10frame_step5", 290, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 10, 5); }},
              {"motion_joint_positions_10frame_step1", 290, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 10, 1); }},
              {"motion_joint_velocities_10frame_step1", 290, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 10, 1); }},
              {"motion_joint_positions_3frame_step1", 87, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 3, 1); }},
              {"motion_joint_velocities_3frame_step1", 87, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 3, 1); }},
              {"motion_joint_positions_lowerbody_10frame_step5", 120, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 10, 5, lower_body_joint_mujoco_order_in_isaaclab_index); }},
              {"motion_joint_velocities_lowerbody_10frame_step5", 120, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 10, 5, lower_body_joint_mujoco_order_in_isaaclab_index); }},
              {"motion_joint_positions_lowerbody_10frame_step1", 120, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 10, 1, lower_body_joint_mujoco_order_in_isaaclab_index); }},
              {"motion_joint_velocities_lowerbody_10frame_step1", 120, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 10, 1, lower_body_joint_mujoco_order_in_isaaclab_index); }},
              {"motion_joint_positions_wrists_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 10, 1, wrist_joint_isaaclab_order_in_isaaclab_index); }},
              {"motion_joint_positions_wrists_2frame_step1", 12, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 2, 1, wrist_joint_isaaclab_order_in_isaaclab_index); }},
              {"motion_joint_positions_wrists_4frame_step1", 24, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 4, 1, wrist_joint_isaaclab_order_in_isaaclab_index); }},  // low-latency SONIC (smpl 4-frame)
              {"motion_joint_velocities_wrists_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 10, 1, wrist_joint_isaaclab_order_in_isaaclab_index); }},
              {"motion_joint_positions_5frame_step5", 145, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointPositionsMultiFrame(buf, offset, 5, 5); }},
              {"motion_joint_velocities_5frame_step5", 145, [this](std::vector<double>& buf, size_t offset) { return GatherMotionJointVelocitiesMultiFrame(buf, offset, 5, 5); }},
              // SMPL data gathering (dimensions assume 24 joints, 21 poses - adjust based on actual data)
              {"smpl_joints", 72, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplJointsMultiFrame(buf, offset, 1, 1); }},  // 24*3
              {"smpl_joints_5frame_step5", 360, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplJointsMultiFrame(buf, offset, 5, 5); }},  // 24*3*5
              {"smpl_joints_10frame_step5", 720, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplJointsMultiFrame(buf, offset, 10, 5); }},  // 24*3*10
              {"smpl_joints_10frame_step1", 720, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplJointsMultiFrame(buf, offset, 10, 1); }},  // 24*3*10
              {"smpl_joints_lower_10frame_step1", 270, [this](std::vector<double>& buf, size_t offset) {return GatherMotionSmplJointsMultiFrame(buf, offset, 10, 1, {0,1,2,4,5,7,8,10,11}); }},  // 9*3*10 lower body joints
              {"smpl_joints_2frame_step1", 144, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplJointsMultiFrame(buf, offset, 2, 1); }},  // 24*3*2
              {"smpl_joints_4frame_step1", 288, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplJointsMultiFrame(buf, offset, 4, 1); }},  // 24*3*4, low-latency SONIC
              {"smpl_pose", 63, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplPosesMultiFrame(buf, offset, 1, 1); }},  // 21*3
              {"smpl_pose_5frame_step5", 315, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplPosesMultiFrame(buf, offset, 5, 5); }},  // 21*3*5
              {"smpl_pose_10frame_step5", 630, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplPosesMultiFrame(buf, offset, 10, 5); }},  // 21*3*10
              {"smpl_pose_10frame_step1", 630, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplPosesMultiFrame(buf, offset, 10, 1); }},  // 21*3*10
              {"smpl_elbow_wrist_poses_10frame_step1", 120, [this](std::vector<double>& buf, size_t offset) { return GatherMotionSmplPosesMultiFrame(buf, offset, 10, 1, {17, 18, 19, 20}); }},  // 4*3*10
              {"smpl_root_z_10frame_step1", 10, [this](std::vector<double>& buf, size_t offset) { return GatherMotionRootZPositionMultiFrame(buf, offset, 10, 1); }},
              {"smpl_anchor_orientation_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 1); }},
              {"smpl_anchor_orientation_2frame_step1", 12, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 2, 1); }},
              {"smpl_anchor_orientation_4frame_step1", 24, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 4, 1); }},  // low-latency SONIC (smpl 4-frame)
              // SMPL heading-only variants (mode=1, matches Python smpl_root_ori_heading_multi_future)
              {"smpl_anchor_orientation_heading_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 1, 1); }},
              {"smpl_anchor_orientation_heading_2frame_step1", 12, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 2, 1, 1); }},
              // SMPL refheading variants (mode=2, matches Python smpl_root_ori_refheading_multi_future)
              {"smpl_anchor_orientation_refheading_10frame_step1", 60, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 10, 1, 2); }},
              {"smpl_anchor_orientation_refheading_2frame_step1", 12, [this](std::vector<double>& buf, size_t offset) { return GatherMotionAnchorOrientationMutiFrame(buf, offset, 2, 1, 2); }},
              // Heading diff: yaw from robot to reference first frame (refheading decoder input)
              {"heading_diff_robot_ref", 6, [this](std::vector<double>& buf, size_t offset) { return GatherHeadingDiffRobotRef(buf, offset); }},
              // VR 3-point data gathering
              {"vr_3point_local_target", 9, [this](std::vector<double>& buf, size_t offset) { return GatherVR3PointPosition(buf, offset); }},
              // NOTE: In the TELEOP time, the vr_3point_local_target == vr_3point_local_target_compliant
              {"vr_3point_local_target_compliant", 9, [this](std::vector<double>& buf, size_t offset) { return GatherVR3PointPosition(buf, offset); }},
              {"vr_3point_local_orn_target", 12, [this](std::vector<double>& buf, size_t offset) { return GatherVR3PointOrientation(buf, offset); }},
              {"vr_3point_compliance", 3, [this](std::vector<double>& buf, size_t offset) { return GatherVR3PointCompliance(buf, offset); }},
              // VR 5-point data gathering
              {"vr_5point_local_target", 15, [this](std::vector<double>& buf, size_t offset) { return GatherVR5PointPosition(buf, offset); }},
              {"vr_5point_local_orn_target", 20, [this](std::vector<double>& buf, size_t offset) { return GatherVR5PointOrientation(buf, offset); }},
              // History robot state gathering
              {"base_angular_velocity", 3, [this](std::vector<double>& buf, size_t offset) { return GatherHisBaseAngularVelocity(buf, offset, 1, 1); }},
              {"body_joint_positions", 29, [this](std::vector<double>& buf, size_t offset) { return GatherHisBodyJointPositions(buf, offset, 1, 1); }},
              {"body_joint_velocities", 29, [this](std::vector<double>& buf, size_t offset) { return GatherHisBodyJointVelocities(buf, offset, 1, 1); }},
              {"last_actions", 29, [this](std::vector<double>& buf, size_t offset) { return GatherHisLastActions(buf, offset, 1, 1); }},
              {"gravity_dir", 3, [this](std::vector<double>& buf, size_t offset) { return GatherHisGravityDir(buf, offset, 1, 1); }},
              {"his_body_joint_positions_4frame_step1", 116, [this](std::vector<double>& buf, size_t offset) { return GatherHisBodyJointPositions(buf, offset, 4, 1); }},
              {"his_body_joint_velocities_4frame_step1", 116, [this](std::vector<double>& buf, size_t offset) { return GatherHisBodyJointVelocities(buf, offset, 4, 1); }},
              {"his_last_actions_4frame_step1", 116, [this](std::vector<double>& buf, size_t offset) { return GatherHisLastActions(buf, offset, 4, 1); }},
              {"his_base_angular_velocity_4frame_step1", 12, [this](std::vector<double>& buf, size_t offset) { return GatherHisBaseAngularVelocity(buf, offset, 4, 1); }},
              {"his_gravity_dir_4frame_step1", 12, [this](std::vector<double>& buf, size_t offset) { return GatherHisGravityDir(buf, offset, 4, 1); }},
              {"his_body_joint_positions_10frame_step1", 290, [this](std::vector<double>& buf, size_t offset) { return GatherHisBodyJointPositions(buf, offset, 10, 1); }},
              {"his_body_joint_velocities_10frame_step1", 290, [this](std::vector<double>& buf, size_t offset) { return GatherHisBodyJointVelocities(buf, offset, 10, 1); }},
              {"his_last_actions_10frame_step1", 290, [this](std::vector<double>& buf, size_t offset) { return GatherHisLastActions(buf, offset, 10, 1); }},
              {"his_base_angular_velocity_10frame_step1", 30, [this](std::vector<double>& buf, size_t offset) { return GatherHisBaseAngularVelocity(buf, offset, 10, 1); }},
              {"his_gravity_dir_10frame_step1", 30, [this](std::vector<double>& buf, size_t offset) { return GatherHisGravityDir(buf, offset, 10, 1); }}};
    }
    
    // Initialize observation functions
    void InitializeObservationFunctions() {
      // Get all available observations from registry (single source of truth!)
      auto registry = GetObservationRegistry();
      
      // =========================================================================
      // Initialize policy observations
      // =========================================================================
      active_obs_functions_.clear();
      size_t current_offset = 0;
      
      for (const auto& config : obs_config_) {
        if (!config.enabled) continue;
        
        // Find observation in registry
        auto registry_it = std::find_if(registry.begin(), registry.end(),
          [&config](const ObservationRegistry& obs) {
            return obs.name == config.name;
          });
        
        if (registry_it == registry.end()) {
          std::cerr << "✗ Error: Unknown observation function '" << config.name << "' in configuration!" << std::endl;
          throw std::runtime_error("Invalid observation configuration: unknown function '" + config.name + "'");
        }
        
        // Get dimension directly from registry entry
        size_t dimension = registry_it->dimension;
        if (dimension == 0) {
          std::cerr << "✗ Error: Observation function '" << config.name << "' has invalid dimension!" << std::endl;
          throw std::runtime_error("Invalid observation configuration: zero dimension for '" + config.name + "'");
        }
        
        // Add to active functions (get function directly from registry)
        active_obs_functions_.emplace_back(config.name, registry_it->function, current_offset, dimension);
        current_offset += dimension;
      }
      
      // Validate total dimension matches model input
      size_t model_input_dim = policy_engine_->GetInputDimension();
      if (current_offset != model_input_dim) {
        std::cerr << "✗ Error: Total observation dimension (" << current_offset 
                  << ") doesn't match model input dimension (" << model_input_dim << ")!" << std::endl;
        throw std::runtime_error("Observation dimension mismatch");
      }
      
      // =========================================================================
      // Initialize encoder observations (only if encoder is actually loaded)
      // =========================================================================
      active_encoder_obs_functions_.clear();
      if (encoder_engine_ && encoder_engine_->IsInitialized() && encoder_config_.dimension > 0 && !encoder_config_.encoder_observations.empty()) {
        std::cout << "Initializing encoder observations..." << std::endl;
        size_t encoder_offset = 0;
        size_t encoder_input_size = encoder_engine_->GetInputDimension();
        
        for (const auto& config : encoder_config_.encoder_observations) {
          if (!config.enabled) continue;
          
          // Find observation in registry
          auto registry_it = std::find_if(registry.begin(), registry.end(),
            [&config](const ObservationRegistry& obs) {
              return obs.name == config.name;
            });
          
          if (registry_it == registry.end()) {
            std::cerr << "✗ Error: Unknown encoder observation function '" << config.name << "'!" << std::endl;
            throw std::runtime_error("Invalid encoder observation: unknown function '" + config.name + "'");
          }
          
          size_t dimension = registry_it->dimension;
          if (dimension == 0) {
            std::cerr << "✗ Error: Encoder observation '" << config.name << "' has invalid dimension!" << std::endl;
            throw std::runtime_error("Invalid encoder observation: zero dimension for '" + config.name + "'");
          }
          
          // Add to active encoder functions
          active_encoder_obs_functions_.emplace_back(config.name, registry_it->function, encoder_offset, dimension);
          encoder_offset += dimension;
        }
        
        // Validate encoder input dimension matches expected
        if (encoder_offset != encoder_input_size) {
          std::ostringstream oss;
          oss << "Encoder observation dimension mismatch: got " << encoder_offset
              << ", expected " << encoder_input_size;
          throw std::runtime_error(oss.str());
        }
        
        std::cout << "✓ Initialized " << active_encoder_obs_functions_.size() 
                  << " encoder observations (total dim: " << encoder_offset << ")" << std::endl;
      }
      
      // =========================================================================
      // Check if vr_3point_compliance observation is enabled (in main or encoder obs)
      // This affects whether keyboard compliance controls (g/h/b/v) have any effect
      // =========================================================================
      has_vr_3point_compliance_obs_ = false;
      
      // Check main observations
      for (const auto& obs : active_obs_functions_) {
        if (obs.name == "vr_3point_compliance") {
          has_vr_3point_compliance_obs_ = true;
          break;
        }
      }
      
      // Check encoder observations if not found in main
      if (!has_vr_3point_compliance_obs_) {
        for (const auto& obs : active_encoder_obs_functions_) {
          if (obs.name == "vr_3point_compliance") {
            has_vr_3point_compliance_obs_ = true;
            break;
          }
        }
      }

    }
    
    // Log observation configuration
    void LogObservationConfiguration() {
      std::cout << "\n=== Observation Configuration ===" << std::endl;
      std::cout << "Active policy observations (runtime order):" << std::endl;
      
      size_t total_enabled_dim = 0;
      
      // Show only active observations (clean and focused)
      for (size_t i = 0; i < active_obs_functions_.size(); i++) {
        const auto& active_obs = active_obs_functions_[i];
        
        std::cout << "  " << (i + 1) << ". " 
                  << active_obs.name << " (" << active_obs.dimension << "D)"
                  << " [offset: " << active_obs.offset << "]" << std::endl;
        
        total_enabled_dim += active_obs.dimension;
      }
      
      std::cout << "\nPolicy Summary:" << std::endl;
      std::cout << "  Total dimension: " << total_enabled_dim << std::endl;
      size_t model_input_dim = policy_engine_->GetInputDimension();
      std::cout << "  Model dimension: " << model_input_dim << std::endl;
      
      if (total_enabled_dim == model_input_dim) {
        std::cout << "  ✓ Dimension match: Configuration is valid!" << std::endl;
      } else {
        std::ostringstream oss;
        oss << "Policy observation dimension mismatch: total_enabled_dim=" << total_enabled_dim
            << ", model_input_dim=" << model_input_dim
            << ", difference=" << (int64_t)model_input_dim - (int64_t)total_enabled_dim;
        throw std::runtime_error(oss.str());
      }
      
      // Show encoder observations if enabled
      if (!active_encoder_obs_functions_.empty()) {
        std::cout << "\n--- Encoder Observations ---" << std::endl;
        size_t total_encoder_dim = 0;
        
        for (size_t i = 0; i < active_encoder_obs_functions_.size(); i++) {
          const auto& active_obs = active_encoder_obs_functions_[i];
          
          std::cout << "  " << (i + 1) << ". " 
                    << active_obs.name << " (" << active_obs.dimension << "D)"
                    << " [offset: " << active_obs.offset << "]" << std::endl;
          
          total_encoder_dim += active_obs.dimension;
        }
        
        std::cout << "\nEncoder Summary:" << std::endl;
        std::cout << "  Total dimension: " << total_encoder_dim << std::endl;
        if (encoder_engine_ && encoder_engine_->IsInitialized()) {
          size_t encoder_input_size = encoder_engine_->GetInputDimension();
          std::cout << "  Model dimension: " << encoder_input_size << std::endl;
          
          if (total_encoder_dim == encoder_input_size) {
            std::cout << "  ✓ Dimension match: Encoder configuration is valid!" << std::endl;
          } else {
            std::ostringstream oss;
            oss << "Encoder configuration dimension mismatch: total_encoder_dim=" << total_encoder_dim
                << ", encoder_model_input_dim=" << encoder_input_size;
            throw std::runtime_error(oss.str());
          }
        }
      }
      
      std::cout << "================================\n" << std::endl;
    }
    
    // Gather observations (simplified - functions read from internal state)
    bool GatherObservations() {
      VLOG(2) << "[GatherObservations] Starting observation collection, buffer size: " << obs_buffer_.size();

      // One cache epoch encloses local encoder inference and decoder gathering.
      if (feedback_deployment_) feedback_sparse_cache_.BeginTick();
      // Clear observation buffer
      std::fill(obs_buffer_.begin(), obs_buffer_.end(), 0.0);

      // Process observations using pre-built active functions (no map lookup needed!)
      for (const auto& active_obs : active_obs_functions_) {
        VLOG(3) << "[GatherObservations] Gathering '" << active_obs.name
                << "' (dim=" << active_obs.dimension << ", offset=" << active_obs.offset << ")";

        bool success = active_obs.function(obs_buffer_, active_obs.offset);

        if (!success) {
          LOG(ERROR) << "[GatherObservations] Failed to gather observation: " << active_obs.name;
          std::cout << "Error: Failed to gather observation: " << active_obs.name << std::endl;
          return false;
        }
      }

      VLOG(2) << "[GatherObservations] Complete - collected " << active_obs_functions_.size() << " observations";

      return true;
    }

    // Gather encoder observations (populate encoder input buffer)
    // Observation functions read from internal state (state_logger_, current_motion_, etc.)
    // Mode-specific optimization: Only compute observations required for current encoder mode
    bool GatherEncoderObservations() {
      if (!is_using_encoder_ || active_encoder_obs_functions_.empty()) {
        return true;  // Nothing to do
      }

      // Get reference to encoder's internal input buffer
      auto& encoder_input_buffer = encoder_engine_->GetInputBuffer();
      
      // Clear encoder observation buffer (safe default for unused observations)
      std::fill(encoder_obs_buffer_.begin(), encoder_obs_buffer_.end(), 0.0);
      
      // Store the intended encoder mode for warning purposes
      int intended_encoder_mode = current_motion_->GetEncodeMode();
      
      // Build list of modes to try (start with current mode, then all others as fallback)
      std::vector<int> modes_to_try;
      
      if (!encoder_config_.encoder_modes.empty()) {
        // Start with intended mode if valid
        if (current_motion_->GetEncodeMode() >= 0) {
          modes_to_try.push_back(current_motion_->GetEncodeMode());
        }
        
        // Add all other modes as fallbacks
        for (const auto& mode_config : encoder_config_.encoder_modes) {
          if (mode_config.mode_id != current_motion_->GetEncodeMode()) {
            modes_to_try.push_back(mode_config.mode_id);
          }
        }
      }
      
      // If no modes configured, try without mode filter
      if (modes_to_try.empty()) {
        modes_to_try.push_back(-1);  // -1 means no mode filter (all observations required)
      }
      
      // Try each mode until one succeeds
      for (size_t attempt = 0; attempt < modes_to_try.size(); ++attempt) {
        int mode_to_try = modes_to_try[attempt];
        current_motion_->SetEncodeMode(mode_to_try);
        
        // Determine which observations to gather based on encoder mode
        std::vector<std::string> required_observations;
        bool use_mode_filter = false;
        std::string mode_name;
        
        // Check if mode-specific filtering is configured
        if (!encoder_config_.encoder_modes.empty() && current_motion_->GetEncodeMode() >= 0) {
          // Find the current mode configuration
          for (const auto& mode_config : encoder_config_.encoder_modes) {
            if (mode_config.mode_id == current_motion_->GetEncodeMode()) {
              required_observations = mode_config.required_observations;
              use_mode_filter = true;
              mode_name = mode_config.name;
              
              // Only log when mode changes to avoid spam
              if (current_motion_->GetEncodeMode() != last_logged_encoder_mode_) {
                std::cout << "[Mode Filter] Switched to mode '" << mode_config.name << "' (ID=" << current_motion_->GetEncodeMode() 
                          << ") with " << required_observations.size() << " required observations" << std::endl;
                last_logged_encoder_mode_ = current_motion_->GetEncodeMode();
              }
              break;
            }
          }
        }
        
        // Process encoder observations using pre-built active functions
        bool all_success = true;
        for (const auto& active_obs : active_encoder_obs_functions_) {
          // Check if this observation is required for current mode
          bool is_required = !use_mode_filter;  // If no mode filter, all are required
          
          if (use_mode_filter) {
            // Check if observation is in required list
            is_required = std::find(required_observations.begin(), required_observations.end(), 
                                    active_obs.name) != required_observations.end();
          }
          
          if (is_required) {
            // Compute the observation
            bool success = active_obs.function(encoder_obs_buffer_, active_obs.offset);
            
            if (!success) {
              std::cerr << "✗ Error: Failed to gather encoder observation: " << active_obs.name 
                        << " for mode " << current_motion_->GetEncodeMode() 
                        << (!mode_name.empty() ? " ('" + mode_name + "')" : "") << std::endl;
              all_success = false;
              break;
            }
          }
          // else: Not required for this mode - leave as zero (already initialized)
          //       This saves computation time for expensive observations
        }
        
        // Check if this mode succeeded
        if (all_success) {
          // Success! Copy encoder observations to encoder input buffer (double -> float)
          for (size_t i = 0; i < encoder_input_buffer.size() && i < encoder_obs_buffer_.size(); ++i) {
            encoder_input_buffer[i] = static_cast<float>(encoder_obs_buffer_[i]);
          }
          
          if (!GuardFeedbackFP32("encoder_input327", encoder_input_buffer)) return false;

          // Warn if we had to switch from intended mode
          if (current_motion_->GetEncodeMode() != intended_encoder_mode && attempt > 0) {
            std::cerr << "⚠ Warning: Intended encoder mode " << intended_encoder_mode 
                      << " failed, successfully switched to fallback mode " << current_motion_->GetEncodeMode() 
                      << (!mode_name.empty() ? " ('" + mode_name + "')" : "") << std::endl;
          }
          
          return true;
        } else {
          // This mode failed - warn if it was the intended mode
          if (current_motion_->GetEncodeMode() == intended_encoder_mode && attempt == 0) {
            std::cerr << "⚠ Warning: Intended encoder mode " << intended_encoder_mode 
                      << (!mode_name.empty() ? " ('" + mode_name + "')" : "")
                      << " failed, trying fallback modes..." << std::endl;
          }
          
          // Clear buffer and try next mode
          std::fill(encoder_obs_buffer_.begin(), encoder_obs_buffer_.end(), 0.0);
        }
      }
      
      // All modes failed
      std::cerr << "✗ Error: All available encoder modes failed to gather observations" << std::endl;
      return false;
    }



  public:
    OperatorState operator_state;

    G1Deploy(
      std::string networkInterface,
      std::string model_file_path,
      std::string motion_data_path,
      bool disable_crc_check = false,
      std::string obs_config_path = "",
      std::string encoder_file_path = "",
      std::string planner_file_path = "",
      std::string target_motion_file_path = "",
      std::string planner_motion_file_path = "",
      std::string policy_input_file_path = "",
      std::string input_type = "keyboard",
      std::string output_type = "zmq",
      std::string record_input_file_path = "",
      std::string playback_input_file_path = "",
      bool planner_fp16 = false,
      bool policy_fp16 = false,
      std::string logs_dir = "",
      bool enable_csv_logs = false,
      std::string zmq_host = "localhost",
      int zmq_port = 5556,
      std::string zmq_topic = "pose",
      bool zmq_conflate = false,
      bool zmq_verbose = false,
      int zmq_out_port = 5557,
      std::string zmq_out_topic = "g1_debug",
      bool enable_motion_recording = false,
      std::array<double, 3> initial_compliance = {0.05, 0.05, 0.0},
      double initial_max_close_ratio = 1.0,
      int zmq_max_gap_frames = 200,  // teleop latency cap (frames); matches StreamedMotionMerger::DEFAULT_MAX_GAP_FRAMES
      bool zmq_allow_protocol_switch = false,  // permit v4 token <-> v3 pose swaps mid-session (DAgger)
      SparseReferenceFrame sparse_reference_frame = SparseReferenceFrame::kRelocate,
      std::string sparse_root_topic = "rt/sparse_root_localization",
      bool publish_sparse_diagnostics = false,
      std::string debug_snapshot_dir = "",
      std::size_t debug_snapshot_ticks = 20,
      bool simulation = false,
      bool allow_non_realtime = false,
      SparseTimingOptions sparse_timing = {},
      std::string error_source_override = "",
      bool prebuild_only = false,
      std::string feedback_encoder_backend_override = "",
      std::string feedback_decoder_recipe_override = "",
      bool managed_control = false,
      std::string control_bind = "tcp://127.0.0.1:5559",
      std::string simulation_backend = "",
      std::string controller_mode = "teleop",
      std::string planner_backend = "motionbricks-tensorrt")
      : time_(0.0),
        publish_dt_(0.002),
        control_dt_(0.02),
        planner_dt_(0.1),
        input_dt_(0.01),
        duration_(3.0),
        counter_(0),
        mode_pr_(Mode::PR),
        mode_machine_(0),
        managed_control_(managed_control),
        disable_crc_check_(disable_crc_check),
        simulation_(simulation),
        simulation_backend_(std::move(simulation_backend)),
        allow_non_realtime_(allow_non_realtime),
        program_state_(ProgramState::INIT),
        last_action {0.0},
        last_left_hand_action {0.0},
        last_right_hand_action {0.0},
        debug_snapshot_dir_(debug_snapshot_dir),
        debug_snapshot_tick_limit_(debug_snapshot_ticks),
        debug_snapshot_enabled_(!debug_snapshot_dir.empty()),
        enable_motion_recording_(enable_motion_recording),
        initial_vr_3point_compliance_(initial_compliance),
        initial_max_close_ratio_(initial_max_close_ratio),
        sparse_reference_frame_(sparse_reference_frame),
        sparse_root_topic_(std::move(sparse_root_topic)),
        publish_sparse_diagnostics_(publish_sparse_diagnostics),
        //env(ORT_LOGGING_LEVEL_WARNING, "G1Deploy"),
        model_path(model_file_path),
        planner_path(planner_file_path) {
      auto startup_time = std::chrono::steady_clock::now();
      std::string startup_phase = "Model contract and FK preflight";
      std::cerr << "[Deployment startup] START " << startup_phase << std::endl;
      const auto next_startup_phase = [&](const std::string& next) {
        const auto now = std::chrono::steady_clock::now();
        std::cerr << "[Deployment startup] DONE " << startup_phase << " in "
                  << std::chrono::duration<double>(now - startup_time).count() << "s" << std::endl;
        startup_time = now;
        startup_phase = next;
        std::cerr << "[Deployment startup] START " << next << std::endl;
      };
      const auto runtime_error = deployment_runtime::ValidateOptions(
          simulation_, allow_non_realtime_,
          deployment_runtime::IsLoopbackInterface(networkInterface), debug_snapshot_enabled_);
      if (!runtime_error.empty()) {
        throw std::invalid_argument(runtime_error);
      }
      if (!simulation_backend_.empty() && (!simulation_ ||
          (simulation_backend_ != "mujoco" && simulation_backend_ != "isaacsim"))) {
        throw std::invalid_argument("--simulation-backend requires --simulation and mujoco or isaacsim");
      }
      if (simulation_backend_.empty()) simulation_backend_ = "mujoco";
      // Validate the new inference contract before creating DDS publishers.
      // Existing YAMLs select the old path and never gain an implicit switch.
      FullObservationConfig preflight_obs_config;
      if (!obs_config_path.empty()) {
        preflight_obs_config = ObservationConfigParser::ParseFullConfig(obs_config_path);
      }
      feedback_error_source_ = anchor::feedback::ResolveErrorSource(
          preflight_obs_config.deployment_contract,
          preflight_obs_config.error_source, error_source_override);
      feedback_deployment_contract_ = preflight_obs_config.deployment_contract;
      feedback_deployment_ = !feedback_deployment_contract_.empty();
      if (!feedback_deployment_ && !feedback_decoder_recipe_override.empty()) {
        throw std::invalid_argument("--feedback-decoder-recipe is unsupported for legacy models");
      }
      feedback_encoder_backend_ = anchor::feedback::ResolveEncoderBackend(
          preflight_obs_config.deployment_contract,
          preflight_obs_config.feedback_encoder_backend, feedback_encoder_backend_override);
      if (feedback_deployment_) {
        std::vector<std::string> decoder_names, encoder_names;
        for (const auto& obs : preflight_obs_config.observations)
          if (obs.enabled) decoder_names.push_back(obs.name);
        for (const auto& obs : preflight_obs_config.encoder.encoder_observations)
          if (obs.enabled) encoder_names.push_back(obs.name);
        anchor::feedback::ValidateObservationLayout(
            decoder_names, encoder_names, preflight_obs_config.encoder.dimension, feedback_deployment_contract_);
        if (policy_fp16 || preflight_obs_config.encoder.use_fp16) {
          throw std::invalid_argument("Feedback deployment v1 requires FP32 encoder and decoder");
        }
        // Only canonical comparison loads an explicit cuBLASLt dependency.
        // Standard TensorRT keeps the same feedback contract and FP32 guards.
        const bool canonical_encoder = anchor::feedback::NeedsCanonicalEncoder(
            !encoder_file_path.empty(), feedback_encoder_backend_);
        anchor::feedback::ValidateEncoderLibraryConfig(canonical_encoder,
            preflight_obs_config.feedback_encoder_cublaslt_library,
            preflight_obs_config.feedback_encoder_cublaslt_sha256,
            preflight_obs_config.feedback_encoder_cublaslt_version);
        if (canonical_encoder) {
          feedback_encoder_runtime_ = anchor::trt::ResolveCanonicalEncoderRuntime(
              preflight_obs_config.feedback_encoder_cublaslt_library,
              preflight_obs_config.feedback_encoder_cublaslt_sha256,
              preflight_obs_config.feedback_encoder_cublaslt_version, obs_config_path);
          // Host-only SHA/dladdr/version validation, with no CUDA handle.
          feedback_encoder_dependency_ = anchor::trt::HoldCanonicalEncoderDependency(feedback_encoder_runtime_);
        }
        feedback_manifest_path_ = preflight_obs_config.deployment_manifest;
        if (feedback_manifest_path_.empty()) {
          throw std::invalid_argument("Feedback deployment requires deployment_manifest pointing to feedback_contract.json");
        }
        if (std::filesystem::path(feedback_manifest_path_).is_relative()) {
          feedback_manifest_path_ = (std::filesystem::path(obs_config_path).parent_path() /
              feedback_manifest_path_).string();
        }
        feedback_action_clip_value_ = ValidateFeedbackModelContract(
            model_file_path, encoder_file_path, feedback_manifest_path_, feedback_deployment_contract_,
            feedback_decoder_onnx_sha256_, feedback_encoder_onnx_sha256_, feedback_checkpoint_sha256_);
        SelectFeedbackDecoderCompatibility(model_file_path, feedback_decoder_recipe_override);
        feedback_reference_fk_model_ = anchor::feedback::ResolveReferenceFKModel(
            true, preflight_obs_config.reference_fk_model, obs_config_path);
        feedback_reference_fk_model_sha256_ = preflight_obs_config.reference_fk_model_sha256;
        std::ifstream reference_fk_file(feedback_reference_fk_model_, std::ios::binary);
        if (!reference_fk_file) {
          throw std::invalid_argument("Cannot read feedback reference_fk_model: " + feedback_reference_fk_model_);
        }
        const auto reference_fk_sha = picosha2::hash256_hex_string(
            std::istreambuf_iterator<char>(reference_fk_file), std::istreambuf_iterator<char>());
        anchor::feedback::ValidateReferenceFKFingerprint(feedback_reference_fk_model_sha256_, reference_fk_sha);
        // Parse the canonical 29-joint tree before any DDS publisher is created.
        if (!EnsureSparseRobotFk()) {
          throw std::invalid_argument("Invalid feedback reference_fk_model canonical tree");
        }

        std::cout << "[Feedback] contract=" << feedback_deployment_contract_
                  << " encoder_backend=" << anchor::trt::FeedbackEncoderBackendName(feedback_encoder_backend_)
                  << " error_source=" << anchor::feedback::ErrorSourceName(feedback_error_source_)
                  << " (reference=1, reconstructed=0; same decoder graph)" << std::endl;
      }

      // A release legacy model may explicitly bind the same FK as the simulator.
      // Absent fields retain the upstream legacy geometry and inference contract.
      if (!feedback_deployment_ && !preflight_obs_config.reference_fk_model.empty()) {
        feedback_reference_fk_model_ = anchor::feedback::ResolveReferenceFKModel(
            true, preflight_obs_config.reference_fk_model, obs_config_path);
        feedback_reference_fk_model_sha256_ = preflight_obs_config.reference_fk_model_sha256;
        std::ifstream reference_fk_file(feedback_reference_fk_model_, std::ios::binary);
        if (!reference_fk_file) throw std::invalid_argument("Cannot read configured sparse FK model");
        const auto digest = picosha2::hash256_hex_string(
            std::istreambuf_iterator<char>(reference_fk_file), std::istreambuf_iterator<char>());
        anchor::feedback::ValidateReferenceFKFingerprint(feedback_reference_fk_model_sha256_, digest);
        if (!EnsureSparseRobotFk()) throw std::invalid_argument("Invalid configured sparse FK tree");
      }

      if (controller_mode != "teleop" && controller_mode != "planner" && controller_mode != "offline" && controller_mode != "hybrid")
        throw std::invalid_argument("controller mode must be teleop, planner, offline or hybrid");
      if (controller_mode != "teleop" && !managed_control_)
        throw std::invalid_argument("Planner/offline modes require managed control");
      if ((controller_mode == "planner" || controller_mode == "hybrid") && planner_file_path.empty())
        throw std::invalid_argument("Planner mode requires --planner-file");
      if (managed_control_) {
        if (input_type != "zmq" || (controller_mode != "planner" && controller_mode != "hybrid" && !planner_file_path.empty()) || encoder_file_path.empty() ||
            (feedback_deployment_ && feedback_deployment_contract_ != anchor::feedback::kContract))
          throw std::invalid_argument("--managed-control requires a local legacy/feedback sparse encoder and --input-type zmq; use --controller-mode planner for planner input");
        if (!feedback_deployment_) {
          std::vector<std::string> decoder_names, encoder_names;
          for (const auto& obs : preflight_obs_config.observations)
            if (obs.enabled) decoder_names.push_back(obs.name);
          for (const auto& obs : preflight_obs_config.encoder.encoder_observations)
            if (obs.enabled) encoder_names.push_back(obs.name);
          anchor::feedback::ValidateLegacyObservationLayout(decoder_names, encoder_names, preflight_obs_config.encoder.dimension);
          if (policy_fp16 || preflight_obs_config.encoder.use_fp16 || feedback_reference_fk_model_.empty())
            throw std::invalid_argument("Managed legacy deployment requires FP32 and an explicit validated reference FK model");
        }
        const auto& encoder = preflight_obs_config.encoder;
        if (encoder.encoder_modes.size() != 1 || encoder.encoder_modes[0].mode_id != 0)
          throw std::invalid_argument("--managed-control requires exactly one sparse encoder mode (0)");
      }
      if (managed_control_ && !playback_input_file_path.empty()) {
        throw std::invalid_argument(
            "--managed-control is incompatible with --playback-input-file: recorded flags may override live STOP");
      }

      if (prebuild_only) {
        if (!feedback_deployment_) {
          throw std::invalid_argument("--prebuild-only is supported only for feedback-v1 models");
        }
        // Build/cache engines without DDS, robot initialization, motion
        // loading, input interfaces, or any control/writer threads.
        policy_engine_ = std::make_unique<PolicyEngine>();
        if (!policy_engine_->Initialize(model_path, false, true, feedback_legacy_decoder_v2_, feedback_decoder_recipe_) ||
            policy_engine_->GetInputDimension() != anchor::feedback::DecoderDimension(feedback_deployment_contract_) || policy_engine_->GetActionDimension() != 29) {
          throw std::runtime_error("Feedback decoder engine prebuild failed");
        }
        if (!encoder_file_path.empty()) {
          encoder_engine_ = std::make_unique<EncoderEngine>();
          if (!encoder_engine_->Initialize(encoder_file_path, false, true, feedback_encoder_runtime_, feedback_encoder_backend_) ||
              encoder_engine_->GetInputDimension() != 327 || encoder_engine_->GetTokenDimension() != 64) {
            throw std::runtime_error("Feedback encoder engine prebuild failed");
          }
        }
        // Bind prebuild receipts to the actual deserialized caches, using the
        // same metadata fields as CONTROL captures rather than candidate SHAs.
        std::cout << "schema=anchor_feedback_prebuild_v1\n";
        WriteFeedbackRuntimeMetadata(std::cout);
        if (debug_snapshot_enabled_) {
          std::filesystem::create_directories(debug_snapshot_dir_);
          std::ofstream metadata(debug_snapshot_dir_ / "prebuild_metadata.txt");
          if (!metadata) throw std::runtime_error("Cannot create feedback prebuild metadata");
          metadata << "schema=anchor_feedback_prebuild_v1\n";
          WriteFeedbackRuntimeMetadata(metadata);
          if (!metadata) throw std::runtime_error("Cannot write feedback prebuild metadata");
        }
        std::cout << "[Feedback Prebuild] Complete; no DDS or control threads started" << std::endl;
        return;
      }

      // Initialize ChannelFactory only after the runtime safety checks.
      next_startup_phase("DDS, hands and transport initialization");
      ChannelFactory::Instance()->Init(0, networkInterface);

      // Initialize Dex3 hands (ChannelFactory already initialized above)
      // Public managed entry points do not initialize or publish hand commands.
      hands_enabled_ = !managed_control_;
      hybrid_input_ = controller_mode == "hybrid";
      if (hands_enabled_) dex3_hands_.initialize("");

      audio_thread_ = std::make_unique<AudioThread>();

      if(!target_motion_file_path.empty())
      {
        // clear existing file:
        std::ofstream f(target_motion_file_path);
        f.close();

        // open file in append mode:
        target_motion_file_ = std::make_unique<std::ofstream>(target_motion_file_path, std::ios::app);
      }

      if(!planner_motion_file_path.empty())
      {
        // clear existing file:
        std::ofstream f(planner_motion_file_path);
        f.close();

        // open file in append mode:
        planner_motion_file_ = std::make_unique<std::ofstream>(planner_motion_file_path, std::ios::app);
      }

      if(!policy_input_file_path.empty())
      {
        // clear existing file:
        std::ofstream f(policy_input_file_path);
        f.close();

        // open file in append mode:
        policy_input_file_ = std::make_unique<std::ofstream>(policy_input_file_path, std::ios::app);
      }

      if(!record_input_file_path.empty())
      {
        // clear existing file:
        std::ofstream f(record_input_file_path);
        f.close();

        // open file in append mode:
        record_input_file_ = std::make_unique<std::ofstream>(record_input_file_path, std::ios::app);
        std::cout << "Initialized record input file: " << record_input_file_path << std::endl;
      }

      if(!playback_input_file_path.empty())
      {
        // open file in append mode:
        playback_input_file_ = std::make_unique<std::ifstream>(playback_input_file_path);
        std::cout << "Initialized playback input file: " << playback_input_file_path << std::endl;
      }

      movement_state_buffer_.SetData(MovementState());

      // Initialize planner motion state as shared_ptr
      planner_motion_ = std::make_shared<MotionSequence>();
      planner_motion_->ReserveCapacity(1500, 29, 1, 1, 0, 0);
      planner_motion_->timesteps = 0;
      planner_motion_->name = "planner_motion";
      // create publisher
      lowcmd_publisher_.reset(new ChannelPublisher<LowCmd_>(HG_CMD_TOPIC));
      lowcmd_publisher_->InitChannel();
      // create subscriber
      lowstate_subscriber_.reset(new ChannelSubscriber<LowState_>(HG_STATE_TOPIC));
      lowstate_subscriber_->InitChannel(std::bind(&G1Deploy::LowStateHandler, this, std::placeholders::_1), 1);
      bmsstate_subscriber_.reset(new ChannelSubscriber<BmsState_>(HG_BMS_STATE_TOPIC));
      bmsstate_subscriber_->InitChannel(std::bind(&G1Deploy::BmsStateHandler, this, std::placeholders::_1), 1);
      std::cout << "[BMS] Subscribed to " << HG_BMS_STATE_TOPIC << std::endl;
      imutorso_subscriber_.reset(new ChannelSubscriber<IMUState_>(HG_IMU_TORSO));
      imutorso_subscriber_->InitChannel(std::bind(&G1Deploy::imuTorsoHandler, this, std::placeholders::_1), 1);
      if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal) {
        sparse_root_localization_subscriber_.reset(
            new ChannelSubscriber<SparseRootLocalizationState>(sparse_root_topic_));
        sparse_root_localization_subscriber_->InitChannel(
            std::bind(&G1Deploy::SparseRootLocalizationHandler, this, std::placeholders::_1), 1);
        std::cout << "[Sparse Human] Global root localization topic: "
                  << sparse_root_topic_ << std::endl;
      }
      // Load motion data
      next_startup_phase("Reference motion loading");
      if (motion_reader_.ReadFromCSV(motion_data_path)) {
        if (!motion_reader_.motions.empty()) {
          std::cout << "✓ Motion data loaded successfully!" << std::endl;
          // motion_reader_.PrintSummary();
          motion_reader_.current_motion_index_ = 0;
          std::string motion_name;
          {
            std::lock_guard<std::mutex> lock(current_motion_mutex_);
            current_motion_ = motion_reader_.GetMotionShared(motion_reader_.current_motion_index_);
            current_frame_ = 0;
            motion_name = current_motion_->name;
          }
          operator_state.play = false;
          std::cout << "Started with motion: " << motion_name << " (paused at frame 0)" << std::endl;
        } else {
          std::cout << "✗ Error: Motion directory found but no valid motions loaded from " << motion_data_path
                    << std::endl;
          std::cout << "Check that motion folders contain valid CSV files." << std::endl;
          std::cout << "Control system cannot function without motion data!" << std::endl;
          std::cout << "Exiting..." << std::endl;
          throw std::runtime_error("No valid motions found in motion data directory");
        }
      } else {
        std::cout << "✗ Error: Could not access motion data from " << motion_data_path << std::endl;
        std::cout << "Make sure the path exists and contains motion folders." << std::endl;
        std::cout << "Control system cannot function without motion data!" << std::endl;
        std::cout << "Exiting..." << std::endl;
        throw std::runtime_error("Failed to load motion data");
      }
      
      // Initialize control policy
      next_startup_phase("Decoder engine, CUDA graph and observation setup");
      policy_engine_ = std::make_unique<PolicyEngine>();
      
      if (!policy_engine_->Initialize(model_path, policy_fp16, feedback_deployment_, feedback_legacy_decoder_v2_, feedback_decoder_recipe_)) {
        throw std::runtime_error("Failed to initialize control policy from: " + model_path);
      }
      
      // Initialize observation buffer with correct size (zero-initialized)
      size_t obs_dim = policy_engine_->GetInputDimension();
      if (managed_control_ && !feedback_deployment_ &&
          (obs_dim != 994 || policy_engine_->GetActionDimension() != 29))
        throw std::runtime_error("Managed legacy decoder requires input994 and action29");
      if (feedback_deployment_ &&
          (obs_dim != anchor::feedback::DecoderDimension(feedback_deployment_contract_) || policy_engine_->GetActionDimension() != 29)) {
        throw std::runtime_error("Feedback decoder dimension must match its versioned contract and action29");
      }
      if (!feedback_deployment_ && obs_dim == anchor::feedback::kDecoderDimension) {
        throw std::runtime_error("Feedback decoder requires deployment_contract and explicit error_source");
      }
      obs_buffer_.resize(obs_dim, 0.0);
      
      // Capture CUDA graph for optimized execution
      if ((!feedback_deployment_ || !feedback_legacy_decoder_v2_) && !policy_engine_->CaptureGraph()) {
        if (!feedback_deployment_ || policy_engine_->GetGraphStatus() != "fallback") {
          throw std::runtime_error("Failed to capture control policy CUDA graph or recover ordinary inference");
        }
        std::cout << "[Feedback] Decoder Graph unavailable; using the same accepted engine with ordinary inference: "
                  << policy_engine_->GetGraphFallbackReason() << std::endl;
      }
      std::cout << "✓ Policy model loaded successfully!" << std::endl;

      // Load observation configuration FIRST (before encoder/planner initialization)
      std::cout << "Loading observation configuration..." << std::endl;
      FullObservationConfig full_obs_config;
      if (!obs_config_path.empty()) {
        std::cout << "Using observation config file: " << obs_config_path << std::endl;
        full_obs_config = preflight_obs_config;
      } else {
        std::cout << "Using default observation configuration" << std::endl;
        full_obs_config.observations = ObservationConfigParser::ParseConfig();
      }
      
      // Check if config parsing failed (empty observations returned)
      if (full_obs_config.observations.empty()) {
        throw std::runtime_error("Failed to parse observation configuration - check config file for errors");
      }
      
      obs_config_ = full_obs_config.observations;
      encoder_config_ = full_obs_config.encoder;
      const bool sparse_observation_enabled = std::any_of(
          encoder_config_.encoder_observations.begin(),
          encoder_config_.encoder_observations.end(),
          [](const ObservationConfig& config) {
            return config.enabled &&
                (config.name == "sparse_observation_v1" ||
                 config.name == anchor::feedback::kSparseObservation);
          });
      if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal && !sparse_observation_enabled) {
        throw std::runtime_error(
            "--sparse-reference-frame global requires enabled encoder observation "
            "'sparse_observation_v1' or 'anchor_feedback_sparse_v1'");
      }
      const bool sparse_direct_enabled = std::any_of(
          encoder_config_.encoder_observations.begin(),
          encoder_config_.encoder_observations.end(),
          [](const ObservationConfig& config) {
            return config.enabled && config.name == "sparse_observation_v6";
          });
      // A v6 target is expressed relative to the robot's own root and carries no
      // world anchor, so there is nothing for the global reference frame to
      // place. Refuse at startup rather than silently pinning the target hips to
      // a session origin that was locked to (0, 0, 0).
      if (sparse_direct_enabled &&
          sparse_reference_frame_ == SparseReferenceFrame::kGlobal) {
        throw std::runtime_error(
            "'sparse_observation_v6' is relocate-only: a body-frame target has no "
            "world anchor for --sparse-reference-frame global to place");
      }
      
      // Initialize token buffer size from encoder config
      if (encoder_config_.dimension > 0) {
        token_state_data_.resize(encoder_config_.dimension, 0.0);
        std::cout << "✓ Token state buffer initialized (size: " << encoder_config_.dimension << ")" << std::endl;
      }
      
      // =========================================================================
      // Initialize encoder engine
      // =========================================================================
      // Note: Parser already validates that if token_state is enabled, encoder_config has dimension > 0
      // So if dimension <= 0 here, it means token_state is disabled - just ignore encoder_file_path
      if (!encoder_file_path.empty() && encoder_config_.dimension > 0) {
        next_startup_phase("Encoder engine and CUDA graph initialization");
        std::cout << "Initializing encoder..." << std::endl;
        encoder_engine_ = std::make_unique<EncoderEngine>();
        
        const bool encoder_initialized = feedback_deployment_
            ? encoder_engine_->Initialize(encoder_file_path, false, true, feedback_encoder_runtime_, feedback_encoder_backend_)
            : encoder_engine_->Initialize(encoder_file_path, encoder_config_.use_fp16, false);
        if (!encoder_initialized) {
          throw std::runtime_error("Failed to initialize encoder engine from: " + encoder_file_path);
        }
        
        // Validate encoder output dimension matches config
        if (encoder_engine_->GetTokenDimension() != static_cast<size_t>(encoder_config_.dimension)) {
          std::cerr << "⚠ Warning: Encoder model output dimension (" << encoder_engine_->GetTokenDimension() 
                    << ") doesn't match config dimension (" << encoder_config_.dimension << ")" << std::endl;
        }
        
        // Initialize encoder observation buffer with correct size
        size_t encoder_input_size = encoder_engine_->GetInputDimension();
        if ((feedback_deployment_ || managed_control_) && (encoder_input_size != 327 || encoder_engine_->GetTokenDimension() != 64)) {
          throw std::runtime_error("Feedback encoder must have input327 and token64");
        }
        encoder_obs_buffer_.resize(encoder_input_size, 0.0);

        // Capture CUDA graph for optimized execution
        if ((!feedback_deployment_ || !feedback_legacy_decoder_v2_) && !encoder_engine_->CaptureGraph()) {
          if (!feedback_deployment_ || encoder_engine_->GetGraphStatus() != "fallback") {
            throw std::runtime_error("Failed to capture encoder CUDA graph or recover ordinary inference");
          }
          std::cout << "[Feedback] Encoder Graph unavailable; using the same accepted engine with ordinary inference: "
                    << encoder_engine_->GetGraphFallbackReason() << std::endl;
        }
        
        std::cout << "✓ Encoder model loaded successfully!" << std::endl;
        is_using_encoder_ = true;
        initial_encoder_mode_ = 0;  // Encoder available, default to mode 0.
      } else {
        if (encoder_config_.dimension > 0) {
          std::cout << "Encoder config found but no encoder file provided - tokens can be set externally" << std::endl;
          initial_encoder_mode_ = -1;
        } else {
          std::cout << "No encoder configured" << std::endl;
          initial_encoder_mode_ = -2;
        }
        is_using_encoder_ = false;
      }
      
      // =========================================================================
      // Initialize encode_mode for all loaded reference motions and planner motion
      // =========================================================================
      ReportFeedbackGraphRuntimeState();
      next_startup_phase("Input/output interfaces and control threads");
      // Set the encode_mode for all loaded reference motions based on encoder availability
      std::cout << "Setting encode_mode for " << motion_reader_.motions.size() << " loaded reference motions..." << std::endl;
      for (auto& motion : motion_reader_.motions) {
        motion->SetEncodeMode(initial_encoder_mode_);
        std::cout << "  Motion '" << motion->name << "' encode_mode set to: " << initial_encoder_mode_ << std::endl;
      }
      
      // Set encode_mode for planner motion
      planner_motion_->SetEncodeMode(initial_encoder_mode_);
      std::cout << "Planner motion encode_mode set to: " << initial_encoder_mode_ << std::endl;

      // Initialize planner
      if (!planner_path.empty()) {
        PlannerConfig planner_config;
        planner_config.model_path = planner_path;
        if (controller_mode == "planner" || controller_mode == "hybrid") {
          if (planner_backend != "motionbricks-tensorrt" && planner_backend != "motionbricks-onnxruntime")
            throw std::invalid_argument("Unsupported MotionBricks backend: " + planner_backend);
          planner_tuning_ = PlannerTuning::Load(planner_path + ".tuning.json");
          if ((planner_tuning_.idle_stand_hold || planner_tuning_.heading_lead_bleed) &&
              (!feedback_deployment_ || sparse_reference_frame_!=SparseReferenceFrame::kRelocate ||
               feedback_error_source_!=anchor::feedback::ErrorSource::kReference))
            throw std::invalid_argument("Planner idle stand/heading bleed requires feedback reference + relocate");
          if (planner_tuning_.interpolation != "linear")
            throw std::runtime_error("V52 planner requires linear resampling");
          planner_config.tuning = planner_tuning_;
          planner_config.motion_look_ahead_steps = planner_tuning_.look_ahead_frames;
          replan_interval_ = planner_tuning_.replan_interval_s;
          std::cout << "[Planner tuning] " << planner_tuning_.Json().dump() << std::endl;
          planner_config.version = 0;
          if (planner_fp16) throw std::invalid_argument("MotionBricks requires FP32");
          planner_ort_env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "motionbricks");
          planner_ort_allocator_ = std::make_unique<Ort::AllocatorWithDefaultOptions>();
          planner_ = std::make_unique<LocomotionPlannerMotionBricks>(*planner_ort_env_, *planner_ort_allocator_,
              planner_config, planner_backend == "motionbricks-tensorrt");
          std::cout << "[Planner] backend=" << planner_backend << std::endl;
        } else {
        if (planner_path.find("V0") != std::string::npos)
        {
          planner_config.version = 0;
        }
        else if (planner_path.find("V1") != std::string::npos)
        {
          planner_config.version = 1;
        }
        else if (planner_path.find("V2") != std::string::npos)
        {
          planner_config.version = 2;
        }
        else
        {
          std::cout << "Unsupported planner version: " << planner_path << std::endl;
          throw std::runtime_error("Unsupported planner version: " + planner_path);
        }
        planner_ = std::make_unique<LocomotionPlannerTensorRT>(planner_fp16, 0, planner_config);
        }
      }
      
      // Initialize observation function map
      InitializeObservationFunctions();
      
      // Log observation configuration details
      LogObservationConfiguration();

      // Prepare robot configuration for data collection (after all initialization is complete)
      std::map<std::string, std::variant<std::string, int, double, bool>> robot_config;
      robot_config["model_path"] = model_path;
      robot_config["reference_motion_path"] = motion_data_path;
      robot_config["controller_mode"] = controller_mode;
      robot_config["planner_backend"] = planner_backend;
      robot_config["planner_path"] = planner_path.empty() ? "none" : planner_path;
      robot_config["obs_config_path"] = obs_config_path.empty() ? "none" : obs_config_path;
      robot_config["encoder_file"] = encoder_file_path.empty() ? "none" : encoder_file_path;
      robot_config["control_frequency"] = 1.0 / control_dt_;
      robot_config["producer_kind"] = std::string(simulation_ ? "mujoco_dds_bridge" : "unitree_dds");
      robot_config["policy_state_acceleration_semantics"] = std::string(simulation_
          ? "legacy MuJoCo DDS bridge: base acceleration is world-frame qacc linear acceleration (not local proper acceleration; gravity excluded); torso acceleration is unavailable and zero-filled"
          : "Unitree DDS IMU accelerometers: each sensor's local-frame proper acceleration, including gravity");
      if (simulation_ && simulation_backend_ == "isaacsim") {
        robot_config["producer_kind"] = std::string("isaacsim_dds_bridge");
        robot_config["policy_state_acceleration_semantics"] = std::string(
            "Isaac Sim PhysX: base and torso link-origin world linear velocities are finite-differenced at 200 Hz; each link's local proper acceleration is R^T * (a_world - gravity_world); no IMU sensor noise is simulated");
        robot_config["policy_state_effort_semantics"] = std::string(
            "Isaac Sim explicit PD torque command from the previous physics substep, hardware joint order; not a measured effort sensor");
        robot_config["policy_state_motor_error_semantics"] = std::string(
            "Hardware motor faults are not simulated; motor_error is zero and does not establish hardware health");
      }
      robot_config["policy_state_schema"] = std::string("anchor_policy_state_v1");
      robot_config["policy_state_schema_version"] = 1;
      robot_config["policy_state_same_tick_available"] = publish_sparse_diagnostics_ && policy_engine_->HasFeedbackDiagnostics();
      robot_config["policy_state_clock_id"] = std::to_string(SparseMonotonicClockId());
      std::array<std::string,29> action_joint_names;
      for(std::size_t i=0;i<29;++i)action_joint_names[i]=g1_joint_names_hardware[mujoco_to_isaaclab[i]];
      robot_config["policy_state_joint_metadata_json"] = nlohmann::json{
          {"joint_order","hardware_mujoco"},{"joint_names",g1_joint_names_hardware},
          {"action_joint_order","isaaclab"},{"action_joint_names",action_joint_names},
          {"default_angles",default_angles},{"mujoco_to_isaaclab",mujoco_to_isaaclab},
          {"isaaclab_to_mujoco",isaaclab_to_mujoco},{"action_scale",g1_action_scale},
          {"kp",kps},{"kd",kds},
          {"mapping_semantics",{{"mujoco_to_isaaclab","isaac[i] = hardware[mujoco_to_isaaclab[i]]"},
                                {"isaaclab_to_mujoco","hardware[i] = isaac[isaaclab_to_mujoco[i]]"}}},
          {"timestamp_unit","nanoseconds"},
          {"clock_semantics","monotonic clocks comparable only for the same boot/time-namespace clock_id; unix clock may step"},
          {"sensor_sampling","base IMU, q, dq, torque and error use one LowState snapshot; torso IMU uses a separately received DDS snapshot in the same policy tick; not hardware-synchronized"}
      }.dump();
      robot_config["planner_frequency"] = 1.0 / planner_dt_;
      robot_config["is_using_encoder"] = is_using_encoder_;
      robot_config["policy_fp16"] = policy_fp16;
      robot_config["planner_fp16"] = planner_fp16;
      robot_config["sparse_reference_frame"] =
          sparse_reference_frame_ == SparseReferenceFrame::kGlobal ? "global" : "relocate";
      robot_config["sparse_root_topic"] = sparse_root_topic_;
      if (feedback_deployment_) {
        robot_config["deployment_contract"] = feedback_deployment_contract_;
        robot_config["error_source"] = std::string(anchor::feedback::ErrorSourceName(feedback_error_source_));
        robot_config["feedback_encoder_backend"] = std::string(anchor::trt::FeedbackEncoderBackendName(feedback_encoder_backend_));
        robot_config["deployment_manifest"] = feedback_manifest_path_;
        robot_config["reference_fk_model"] = feedback_reference_fk_model_;
        robot_config["reference_fk_model_sha256"] = feedback_reference_fk_model_sha256_;
        robot_config["action_clip_value"] = feedback_action_clip_value_;
        robot_config["feedback_diagnostics_available"] = policy_engine_->HasFeedbackDiagnostics();
        robot_config["feedback_decoder_compile_recipe"] = FeedbackDecoderRecipe();
        if (policy_engine_->HasFeedbackDiagnostics()) {
          // Logger and transport config values are scalar; retain the full profile as JSON text.
          robot_config["feedback_decoder_optimization_profiles"] =
              nlohmann::json::parse(policy_engine_->GetOptimizationProfilesJSON()).dump();
        }
        robot_config["feedback_deployment_session_id"] = feedback_deployment_session_id_;
        robot_config["feedback_decoder_onnx_sha256"] = feedback_decoder_onnx_sha256_;
        robot_config["feedback_encoder_onnx_sha256"] = feedback_encoder_onnx_sha256_;
        const auto file_sha=[](const std::string& path) {
          std::ifstream bytes(path,std::ios::binary);
          if(!bytes)throw std::runtime_error("Cannot fingerprint feedback recording identity: "+path);
          return picosha2::hash256_hex_string(std::istreambuf_iterator<char>(bytes),std::istreambuf_iterator<char>());
        };
        robot_config["feedback_contract_sha256"] = file_sha(feedback_manifest_path_);
        robot_config["feedback_observation_config_sha256"] = file_sha(obs_config_path);
        if(policy_engine_->HasFeedbackDiagnostics()) {
          robot_config["feedback_diagnostics_schema_version"] = 1;
          robot_config["feedback_diagnostics_schema"] = std::string(anchor::feedback::kDiagnosticsSchema);
          robot_config["feedback_diagnostics_outputs"] = std::string("feedback_reconstructed_near:180,feedback_selected_near:180,feedback_error:144");
        }
        if (anchor::feedback::NeedsCanonicalEncoder(bool(encoder_engine_), feedback_encoder_backend_)) {
          robot_config["feedback_encoder_cublaslt_library"] = feedback_encoder_runtime_.library_path;
          robot_config["feedback_encoder_cublaslt_sha256"] = feedback_encoder_runtime_.library_sha256;
          robot_config["feedback_encoder_cublaslt_version"] = feedback_encoder_runtime_.library_version;
        }
        // Startup snapshot; live Graph changes use the structured runtime report.
        robot_config["trt_execution"] = policy_engine_->GetGraphStatus();
      }

      // Initialize state logger with complete robot configuration
      try {
        std::string resolved_logs_dir = logs_dir;
        // dt is control_dt_; pass complete robot_config to constructor
        state_logger_ = std::make_unique<StateLogger>(resolved_logs_dir, 10000, G1_NUM_MOTOR, G1_NUM_MOTOR, 
                                                       control_dt_, enable_csv_logs, robot_config);
      } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to initialize state logger: " << e.what() << std::endl;
        std::cerr << "State logger is required for operation. Exiting..." << std::endl;
        throw;  // Re-throw to stop program initialization
      }

      if (enable_csv_logs && sparse_reference_frame_ == SparseReferenceFrame::kGlobal) {
        const std::filesystem::path sparse_log_dir = logs_dir.empty() ? "logs" : logs_dir;
        std::filesystem::create_directories(sparse_log_dir);
        const auto sparse_log_path = sparse_log_dir / "sparse_root_tracking.csv";
        sparse_root_tracking_file_ = std::make_unique<std::ofstream>(
            sparse_log_path, std::ios::out | std::ios::trunc);
        if (*sparse_root_tracking_file_) {
          *sparse_root_tracking_file_
              << "control_tick,reference_frame,root_age_ms,root_generation,input_hold,"
                 "robot_root_x,robot_root_y,robot_root_z,"
                 "target_hips_x,target_hips_y,target_hips_z,error_x,error_y,error_z,error_norm\n";
          std::cout << "[Sparse Human] Global diagnostics CSV: " << sparse_log_path << std::endl;
        } else {
          LOG(WARNING) << "Failed to open Sparse Human global diagnostics CSV: "
                       << sparse_log_path;
          sparse_root_tracking_file_.reset();
        }
      }

      InitializeDebugSnapshotFiles(
          model_file_path, encoder_file_path, obs_config_path);

      // Initialize input interface based on type
      if (input_type == "gamepad") {
        input_interface_ = std::make_unique<unitree::common::Gamepad>();
        std::cout << "Initialized gamepad input interface" << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      } 
      else if (input_type == "gamepad_manager") {
        input_interface_ = std::make_unique<GamepadManager>(zmq_host, zmq_port, zmq_topic, zmq_conflate, zmq_verbose);
        std::cout << "Initialized demo gamepad manager input interface" << std::endl;
        std::cout << "  Host: " << zmq_host << ":" << zmq_port << std::endl;
        std::cout << "  Topic: " << zmq_topic << std::endl;
        std::cout << "  Conflate: " << (zmq_conflate ? "enabled" : "disabled") << std::endl;
        std::cout << "  Verbose: " << (zmq_verbose ? "enabled" : "disabled") << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      }
      else if (input_type == "manager") {
        input_interface_ = std::make_unique<InterfaceManager>(
          zmq_host, zmq_port, zmq_topic, zmq_conflate, zmq_verbose
        );
        std::cout << "Initialized interface manager (Shift+1/2/3/4 [! @ # $] to switch: keyboard, gamepad, zmq"
#if HAS_ROS2
                  " , ros2"
#endif
                  ")" << std::endl;
        std::cout << "  Host: " << zmq_host << ":" << zmq_port << std::endl;
        std::cout << "  Topic: " << zmq_topic << std::endl;
        std::cout << "  Conflate: " << (zmq_conflate ? "enabled" : "disabled") << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      }
      else if (input_type == "zmq" && controller_mode == "planner") {
        input_interface_ = std::make_unique<ManagedPlannerInput>(control_bind, planner_tuning_);
      }
      else if (input_type == "zmq") {
        input_interface_ = std::make_unique<ZMQEndpointInterface>(
          zmq_host, zmq_port, zmq_topic, zmq_conflate, zmq_verbose, zmq_max_gap_frames,
          zmq_allow_protocol_switch
        );
        if (managed_control_) {
          static_cast<ZMQEndpointInterface*>(input_interface_.get())->EnableManagedControl(control_bind, controller_mode == "offline");
          if (controller_mode == "hybrid")
            static_cast<ZMQEndpointInterface*>(input_interface_.get())->EnableHybrid(planner_tuning_);
        }
        std::cout << "Initialized ZMQ endpoint interface" << std::endl;
        std::cout << "  Host: " << zmq_host << ":" << zmq_port << std::endl;
        std::cout << "  Topic: " << zmq_topic << std::endl;
        std::cout << "  Conflate: " << (zmq_conflate ? "enabled" : "disabled") << std::endl;
        std::cout << "  Max gap frames: " << zmq_max_gap_frames
                  << " (~" << (zmq_max_gap_frames * 20) << " ms latency cap @ 50 Hz)" << std::endl;
        std::cout << "  Protocol switch: " << (zmq_allow_protocol_switch ? "allowed" : "disallowed")
                  << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      }
      else if (input_type == "zmq_manager") {
        input_interface_ = std::make_unique<ZMQManager>(
          zmq_host, zmq_port, zmq_topic, "command", "planner", zmq_conflate, zmq_verbose
        );
        std::cout << "Initialized ZMQ manager" << std::endl;
        std::cout << "  Host: " << zmq_host << ":" << zmq_port << std::endl;
        std::cout << "  Pose topic: " << zmq_topic << std::endl;
        std::cout << "  Command topic: command" << std::endl;
        std::cout << "  Planner topic: planner" << std::endl;
        std::cout << "  Conflate: " << (zmq_conflate ? "enabled" : "disabled") << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      }
#if HAS_ROS2
      else if (input_type == "ros2") {
        // ROS2 input interface will be initialized without encoder mode parameter
        input_interface_ = std::make_unique<ROS2InputHandler>(true, "g1_deploy_ros2_handler");
        std::cout << "Initialized ROS2 input interface" << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      }
#endif
      else {
        input_interface_ = std::make_unique<SimpleKeyboard>();
        std::cout << "Initialized keyboard input interface (default)" << std::endl;
        std::cout << "  Initial encoder mode: " << initial_encoder_mode_ << std::endl;
      }

      // Set initial VR 3-point compliance values for all input interfaces
      // These are keyboard-controlled: g/h for left hand, b/v for right hand
      if (input_interface_) {
        input_interface_->ConfigureSparseTiming(sparse_timing);
        input_interface_->SetVR3PointCompliance(initial_vr_3point_compliance_);
        // Set initial max close ratio for hands (keyboard-controlled: X/C keys)
        input_interface_->SetMaxCloseRatio(initial_max_close_ratio_);
        dex3_hands_.SetMaxCloseRatio(initial_max_close_ratio_);
        std::cout << "[INFO] Initial VR 3-point compliance: ["
                  << initial_vr_3point_compliance_[0] << ", "
                  << initial_vr_3point_compliance_[1] << ", "
                  << initial_vr_3point_compliance_[2] << "]" << std::endl;
        std::cout << "[INFO] Initial hand max close ratio: " << initial_max_close_ratio_ 
                  << " (1.0 = full closure allowed, 0.2 = limited)" << std::endl;
        std::cout << "[INFO] Keyboard controls: g/h = left hand +/- 0.1, b/v = right hand +/- 0.1 (range: 0.01-0.5)" << std::endl;
        std::cout << "[INFO] Keyboard controls: x/c = hand max close ratio +/- 0.1 (range: 0.2-1.0)" << std::endl;
        
        // Info message about compliance observation status
        if (!has_vr_3point_compliance_obs_) {
          std::cout << "\n┌─────────────────────────────────────────────────────────────────────────────┐" << std::endl;
          std::cout << "│  Compliance control: DISABLED                                               │" << std::endl;
          std::cout << "│  Policy does not observe 'vr_3point_compliance'.                            │" << std::endl;
          std::cout << "│  Keyboard controls (g/h/b/v) will be ignored for this policy.               │" << std::endl;
          std::cout << "│  To enable, use a compliance-aware policy that observes it natively.        │" << std::endl;
          std::cout << "└─────────────────────────────────────────────────────────────────────────────┘\n" << std::endl;
        } else {
          std::cout << "\n┌─────────────────────────────────────────────────────────────────────────────┐" << std::endl;
          std::cout << "│  Compliance control: ENABLED                                                │" << std::endl;
          std::cout << "│  Policy observes 'vr_3point_compliance'. Keyboard controls (g/h/b/v) work.  │" << std::endl;
          std::cout << "└─────────────────────────────────────────────────────────────────────────────┘\n" << std::endl;
        }
      }

      // Initialize output interfaces based on type (now that state_logger_ is ready)
      // Supports multiple simultaneous outputs with --output-type all
      bool create_zmq = (output_type == "zmq" || output_type == "all");
      bool create_ros2 = false;
#if HAS_ROS2
      create_ros2 = (output_type == "ros2" || output_type == "all");
#endif

      if (create_zmq) {
        auto zmq_handler = std::make_unique<ZMQOutputHandler>(
            *state_logger_, zmq_out_port, zmq_out_topic,
            publish_sparse_diagnostics_ ? &sparse_diagnostics_buffer_ : nullptr,
            publish_sparse_diagnostics_ ? &feedback_diagnostics_buffer_ : nullptr);
        std::cout << "Initialized ZMQ output interface" << std::endl;
        // Publish robot config so subscribers can receive it before control loop starts
        zmq_handler->publish_config();
        output_interfaces_.push_back(std::move(zmq_handler));
      }

#if HAS_ROS2
      if (create_ros2) {
        auto ros2_handler = std::make_unique<ROS2OutputHandler>(*state_logger_, "g1_output_handler");
        std::cout << "Initialized ROS2 output interface" << std::endl;
        // Publish robot config so subscribers can receive it before control loop starts
        ros2_handler->publish_config();
        output_interfaces_.push_back(std::move(ros2_handler));
      }
#endif

      if (output_interfaces_.empty() && output_type != "all") {
        std::cout << "Unknown output type '" << output_type << "' - no output will be published" << std::endl;
      } else {
        std::cout << "Total output interfaces initialized: " << output_interfaces_.size() << std::endl;
      }

      // Initialize local workers and realtime scheduling before requesting the
      // robot's mode release. Writer and Control remain gated until confirmed.
      if (managed_control_ && sparse_reference_frame_ == SparseReferenceFrame::kGlobal)
        operator_state.start_permitted = false;
      try {
      input_thread_ptr_ = CreateRecurrentThreadEx("Input", UT_CPU_ID_NONE, input_dt_ * 1e6, &G1Deploy::Input, this);
      command_writer_ptr_ = CreateRecurrentThreadEx("command_writer", UT_CPU_ID_NONE, publish_dt_ * 1e6,
                                                    &G1Deploy::LowCommandWriter, this);
      // CPU0 services Jetson host1x interrupts used by NVDEC/VIC/NVENC.  A
      // SCHED_FIFO/99 policy loop on CPU0 can starve those IRQ threads and
      // stall every hardware camera pipeline at once.  Keep the policy loop
      // at the required highest priority, but isolate it on CPU6 instead.
      constexpr int32_t kPolicyCpuId = 6;
      control_thread_ptr_ =
          CreateRecurrentThreadEx("control", kPolicyCpuId, control_dt_ * 1e6, &G1Deploy::Control, this);
      if (!allow_non_realtime_) {
        // Keep the real-robot control loop strict: deployment hosts must grant
        // CAP_SYS_NICE (or an equivalent realtime scheduling limit).
        control_thread_ptr_->SetPriority(sched_get_priority_max(SCHED_FIFO));
      } else {
        // Only explicitly requested, verified-loopback simulation may use
        // normal scheduling. --disable-crc-check has no effect here.
        std::cout << "[SIM] Realtime SCHED_FIFO priority disabled" << std::endl;
      }
      
      if (planner_) {
        planner_thread_ptr_ =
          CreateRecurrentThreadEx("planner", UT_CPU_ID_NONE, planner_dt_ * 1e6, &G1Deploy::Planner, this);
      }

      const auto cancelled = [this] {
        return operator_state.stop.load() || motor_safety::ShutdownRequested();
      };
      next_startup_phase("Fresh LowState and SDK ownership confirmation");
      const auto state_deadline = motor_safety::Clock::now() + std::chrono::seconds(5);
      while (!cancelled()) {
        const auto state = low_state_buffer_.GetDataWithTime();
        if (motor_safety::Fresh(static_cast<bool>(state.data),
                motor_safety::Clock::now() - state.timestamp, LOW_STATE_ABSENT_THRESHOLD)) break;
        if (motor_safety::Clock::now() >= state_deadline)
          throw std::runtime_error("No fresh LowState within 5 seconds; ownership was not requested");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      if (cancelled()) throw std::runtime_error("Startup cancelled before takeover");

      if (!simulation_) {
        msc_ = std::make_unique<unitree::robot::b2::MotionSwitcherClient>();
        msc_->SetTimeout(5.0f);
        msc_->Init();
        const auto result = motor_safety::ConfirmTakeover(
            [this](std::string& form, std::string& name) { return msc_->CheckMode(form, name); },
            [this] { return msc_->ReleaseMode(); }, cancelled,
            [&cancelled] {
              for (int i = 0; i < 20 && !cancelled(); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            });
        if (!result.confirmed)
          throw std::runtime_error(std::string("SDK takeover not confirmed: ") + result.error +
                                   " (RPC=" + std::to_string(result.rpc_code) + ")");
      } else {
        std::cout << "[SIM] Explicit loopback simulation: MotionSwitcher RPC is not used" << std::endl;
      }

      // Seed the exact INIT formula at time=0 before enabling the writer. This
      // does not advance the ramp or alter its default angles / PD gains.
      // If seeding fails after confirmation, expose ownership only with stop
      // already latched so the independent writer starts directly in damping.
      try {
        if (cancelled() || !InitControl(false))
          throw std::runtime_error("LowState became unavailable during takeover");
      } catch (...) {
        operator_state.stop = true;
        takeover_confirmed_ = true;
        throw;
      }
      takeover_confirmed_ = true;
      const auto startup_done = std::chrono::steady_clock::now();
      std::cerr << "[Deployment startup] DONE " << startup_phase << " in "
                << std::chrono::duration<double>(startup_done - startup_time).count()
                << "s; controller initialized" << std::endl;
      std::cout << "[Safety] Writer enabled; command TTL=100ms, LowState TTL=2000ms; "
                   "these limits require target-hardware acceptance" << std::endl;
      } catch (...) {
        Stop();
        throw;
      }
    }

    ~G1Deploy()
    {
      Stop();
    }

    /// DDS callback: receives a 500 Hz LowState message from the robot SDK.
    /// Validates CRC (unless disabled for MuJoCo sim) and stores the result
    /// in the thread-safe low_state_buffer_.
    void LowStateHandler(const void* message) {
      LowState_ low_state = *(const LowState_*)message;

      // Only perform CRC check if not disabled (for MuJoCo simulation compatibility)
      if (!disable_crc_check_) {
        uint32_t received_crc = low_state.crc();
        uint32_t calculated_crc = Crc32Core((uint32_t*)&low_state, (sizeof(LowState_) >> 2) - 1);

        if (received_crc != calculated_crc) {
          static int crc_error_count = 0;
          crc_error_count++;
          std::cout << "[ERROR] CRC Error #" << crc_error_count << " - Received: 0x" << std::hex << received_crc
                    << ", Calculated: 0x" << calculated_crc << ", Size: " << sizeof(LowState_) << " bytes" << std::dec
                    << std::endl;
          return;
        }
      }

      // Check motor error states (prints only on transitions)
      {
        std::array<uint32_t, G1_NUM_MOTOR> motorstates;
        for (int i = 0; i < G1_NUM_MOTOR; ++i) {
          motorstates[i] = low_state.motor_state()[i].motorstate();
        }
        error_monitor_.update(motorstates);
      }

      low_state_buffer_.SetData(low_state);

      // update mode machine
      if (mode_machine_ != low_state.mode_machine()) {
        if (mode_machine_ == 0) std::cout << "G1 type: " << unsigned(low_state.mode_machine()) << std::endl;
        mode_machine_ = low_state.mode_machine();
      }
    }

    /** Receive robot pelvis/root XYZ for the opt-in sparse global mode. */
    void SparseRootLocalizationHandler(const void* message) {
      const auto root_state = *(const SparseRootLocalizationState*)message;
      const auto& position = root_state.position();
      if (!std::isfinite(position[0]) || !std::isfinite(position[1]) ||
          !std::isfinite(position[2])) {
        LOG(WARNING) << "Ignoring non-finite Sparse Human root localization sample";
        return;
      }
      sparse_root_localization_buffer_.SetData(root_state);
      sparse_root_generation_.fetch_add(1, std::memory_order_relaxed);
    }

    /// DDS callback: receives battery management state from the robot SDK.
    void BmsStateHandler(const void* message) {
      BmsState_ bms_state = *(const BmsState_*)message;
      bms_state_buffer_.SetData(bms_state);
      static bool printed_first_bms = false;
      if (!printed_first_bms) {
        std::cout << "[BMS] Received SOC: " << static_cast<int>(bms_state.soc()) << "%" << std::endl;
        printed_first_bms = true;
      }
    }

    /// DDS callback: receives secondary (torso) IMU data.
    void imuTorsoHandler(const void* message) {
      IMUState_ imu_torso = *(const IMUState_*)message;
      imu_torso_buffer_.SetData(imu_torso);
    }

    /**
     * @brief Command-writer thread body (500 Hz).
     *
     * Reads the latest MotorCommand from motor_command_buffer_, packs it
     * into a LowCmd_ DDS message with CRC, and publishes via DDS.
     * Also publishes Dex3 hand commands at the same cadence.
     */
    void LowCommandWriter() {
      const auto command = motor_command_buffer_.GetDataWithTime();
      const auto state = low_state_buffer_.GetDataWithTime();
      const auto now = motor_safety::Clock::now();
      const auto decision = writer_watchdog_.Evaluate(
          takeover_confirmed_.load(), operator_state.stop.load() || motor_safety::ShutdownRequested(),
          command.data.get(), now - command.timestamp, static_cast<bool>(state.data), now - state.timestamp);
      if (decision.decision == motor_safety::Decision::Silent) return;

      const MotorCommand damping = motor_safety::DampingCommand();
      const bool damp = decision.decision == motor_safety::Decision::Damp;
      if (damp) {
        const char* empty = nullptr;
        writer_fault_reason_.compare_exchange_strong(empty, decision.reason);
        operator_state.stop = true;
        operator_state.control_phase = 3;
      }
      const MotorCommand& selected = damp ? damping : *command.data;
      LowCmd_ dds_low_command{};
      dds_low_command.mode_pr() = static_cast<uint8_t>(mode_pr_);
      dds_low_command.mode_machine() = mode_machine_.load();
      for (size_t i = 0; i < G1_NUM_MOTOR; ++i) {
        auto& motor = dds_low_command.motor_cmd().at(i);
        motor.mode() = 1;
        motor.tau() = selected.tau_ff[i];
        motor.q() = selected.q_target[i];
        motor.dq() = selected.dq_target[i];
        motor.kp() = selected.kp[i];
        motor.kd() = selected.kd[i];
      }
      dds_low_command.crc() = Crc32Core((uint32_t*)&dds_low_command, (sizeof(dds_low_command) >> 2) - 1);
      if (!lowcmd_publisher_->Write(dds_low_command)) {
        const char* empty = nullptr;
        writer_fault_reason_.compare_exchange_strong(empty, "dds_write_failed");
        operator_state.stop = true;
        operator_state.control_phase = 3;
        // Subsequent writer ticks keep attempting damping; DDS success is not
        // evidence that a physical robot received or executed the command.
      }
      if (hands_enabled_ && !damp && !operator_state.stop.load()) dex3_hands_.writeOnce();
    }

    /// Keep the independent writer damping while all other workers finish.
    void Stop() {
      if (!motor_safety::BeginStop(operator_state, stop_started_)) return;
      if (const char* reason = writer_fault_reason_.load())
        LOG(ERROR) << "[Safety] Writer fault latched: " << reason << "; continuous damping";
      const auto join = [](ThreadPtr& worker) {
        if (worker) { worker->Wait(); worker.reset(); }
      };
      join(input_thread_ptr_);
      join(control_thread_ptr_);
      join(planner_thread_ptr_);
      if (takeover_confirmed_.load()) {
        const auto until = motor_safety::Clock::now() + motor_safety::kShutdownDamping;
        do {
          // Handles partial startup with no recurrent writer as well.
          if (!command_writer_ptr_) LowCommandWriter();
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } while (motor_safety::Clock::now() < until);
      }
      join(command_writer_ptr_); // Last: Control may block, but cannot prevent damping.
    }

    /**
     * @brief INIT state handler: ramp the robot from its current pose to the
     *        default standing angles over `duration_` seconds (linear interpolation).
     *
     * Called at 50 Hz until the ramp completes, at which point the state machine
     * transitions to WAIT_FOR_CONTROL and the Dex3 hands open.
     * @return True once LowState data is available; false if not yet ready.
     */
    void PublishControlPhase(int phase) {
      int previous = operator_state.control_phase.load();
      while (previous != 3 && !operator_state.control_phase.compare_exchange_weak(previous, phase)) {}
    }

    bool InitControl(bool advance_time = true) {
      auto low_state_data = low_state_buffer_.GetDataWithTime();
      const std::shared_ptr<const LowState_> ls = low_state_data.data;
      if (!motor_safety::Fresh(static_cast<bool>(ls),
              motor_safety::Clock::now() - low_state_data.timestamp, LOW_STATE_ABSENT_THRESHOLD)) {
        if (takeover_confirmed_.load()) operator_state.stop = true;
        return false;
      }
      MotorCommand motor_command_tmp;
      for (int i = 0; i < G1_NUM_MOTOR; ++i) {
        motor_command_tmp.tau_ff.at(i) = 0.0;
        motor_command_tmp.q_target.at(i) = static_cast<float>(default_angles[i]);
        motor_command_tmp.dq_target.at(i) = 0.0;
        motor_command_tmp.kp.at(i) = kps[i];
        motor_command_tmp.kd.at(i) = kds[i];
      }
      if (advance_time) time_ += control_dt_;
      if (time_ < duration_) {
        for (int i = 0; i < G1_NUM_MOTOR; i++) {
          double ratio = std::clamp(time_ / duration_, 0.0, 1.0);
          double current_pos = ls->motor_state()[i].q();
          motor_command_tmp.q_target.at(i) =
              static_cast<float>(current_pos * (1.0 - ratio) + default_angles[i] * ratio);
        }
        if (hands_enabled_) dex3_hands_.close(true);
        if (hands_enabled_) dex3_hands_.close(false);
      } else {
        program_state_ = ProgramState::WAIT_FOR_CONTROL;
        if (hands_enabled_) dex3_hands_.open(true);
        if (hands_enabled_) dex3_hands_.open(false);
        std::cout << "Init Done" << std::endl;
      }
      if (!motor_safety::Finite(motor_command_tmp)) {
        operator_state.stop = true;
        return false;
      }
      motor_command_buffer_.SetData(motor_command_tmp);
      return true;
    }

    /// Check for valid LowState data and recent updates; if invalid, transition to ERROR state.
    bool CheckSafety() {
      auto low_state_data = low_state_buffer_.GetDataWithTime();
      const std::shared_ptr<const LowState_> ls = low_state_data.data;
      if (!ls) {
        std::cout << "[ERROR] LowState data is not available in the middle of the control loop!" << std::endl;
        return false;
      }

      auto now = std::chrono::steady_clock::now();
      auto age = now - low_state_data.timestamp;
      if (!motor_safety::Fresh(true, age, LOW_STATE_ABSENT_THRESHOLD)) {
        auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(age).count();
        std::cout << "[ERROR] Lost LowState data connection from robot! (age=" << age_ms << "ms)" << std::endl;
        return false;
      }

      return true;
    }

    /// Get current ROS 2 timestamp (seconds) from the first ROS2 output interface, or 0.0 if none.
    double GetRosTimestamp() {
      // Get ROS timestamp from the first ROS2 output interface (0.0 if none available)
      double ros_timestamp = 0.0;
#if HAS_ROS2
      for (auto& output_interface : output_interfaces_) {
        if (output_interface && output_interface->GetType() == OutputInterface::OutputType::ROS2) {
          auto* ros2_handler = dynamic_cast<ROS2OutputHandler*>(output_interface.get());
          if (ros2_handler) {
            ros_timestamp = ros2_handler->GetROSTimestamp();
            break;  // Use timestamp from first ROS2 interface found
          }
        }
      }
#endif
      return ros_timestamp;
    }

    /**
     * @brief Read the latest robot state (IMU + joints + hands) and log it.
     *
     * Reads LowState and torso IMU from their DataBuffers, remaps joint positions
     * from hardware order to IsaacLab order (subtracting default_angles), and
     * calls StateLogger::LogFullState() with the complete snapshot.
     *
     * @return False if LowState or IMU data is missing or a joint velocity
     *         exceeds the safety threshold (35 rad/s).
     */
    bool GatherRobotStateToLogger() {
      auto low_state_data = low_state_buffer_.GetDataWithTime();
      auto imu_data = imu_torso_buffer_.GetDataWithTime();
      auto bms_data = bms_state_buffer_.GetDataWithTime();
      const std::shared_ptr<const LowState_> ls = low_state_data.data;
      const std::shared_ptr<const IMUState_> imu_torso = imu_data.data;
      if (!ls || !imu_torso) {
        std::cout << "✗ Error: LowState or IMUState is not available in the middle of the control loop!" << std::endl;
        return false;
      }
      used_low_state_data_ = (low_state_data);
      used_imu_torso_data_ = (imu_data);
      // robot state data
      std::array<double, G1_NUM_MOTOR> body_q = {0.0};
      std::array<double, G1_NUM_MOTOR> body_dq = {0.0};
      double battery_soc = bms_data.data ? static_cast<double>(bms_data.data->soc()) : -1.0;

      auto unitree_joint_state = ls->motor_state();
      std::array<double, G1_NUM_MOTOR * 2> motor_temperature = {0.0};
      std::array<double, G1_NUM_MOTOR> motor_error = {0.0};
      std::array<double, G1_NUM_MOTOR> motor_torque = {0.0};
      for (int i = 0; i < G1_NUM_MOTOR; i++) {
        body_q[i] =
            unitree_joint_state[mujoco_to_isaaclab[i]].q() - default_angles[mujoco_to_isaaclab[i]]; // URDF order
        body_dq[i] = unitree_joint_state[mujoco_to_isaaclab[i]].dq(); // URDF order
        if (std::abs(body_dq[i]) > 35 && !simulation_) {
          std::cout << "✗ Error: |body_dq[" << i << "]| = " << std::abs(body_dq[i]) << " > 35."
                    << std::endl;
          return false;
        }
        // Extract motor temperature (2 values per motor: winding, driver) in hardware order
        motor_temperature[i * 2]     = static_cast<double>(unitree_joint_state[i].temperature()[0]);
        motor_temperature[i * 2 + 1] = static_cast<double>(unitree_joint_state[i].temperature()[1]);
        // Extract motor error code in hardware order
        motor_error[i] = static_cast<double>(unitree_joint_state[i].motorstate());
        // Extract estimated torque in hardware order
        motor_torque[i] = static_cast<double>(unitree_joint_state[i].tau_est());

        // High temperature hysteresis check (enter >= 90, exit < 85)
        int16_t max_temp = std::max(unitree_joint_state[i].temperature()[0],
                                    unitree_joint_state[i].temperature()[1]);
        if (motor_high_temp_[i]) {
          if (max_temp < HIGH_TEMP_EXIT) { motor_high_temp_[i] = false; }
        } else {
          if (max_temp >= HIGH_TEMP_ENTER) { motor_high_temp_[i] = true; }
        }
      }

      // Build high temperature warning message for audio
      {
        static const char* joint_names_hw[] = {
          "Left Hip Pitch", "Left Hip Roll", "Left Hip Yaw", "Left Knee",
          "Left Ankle Pitch", "Left Ankle Roll", "Right Hip Pitch", "Right Hip Roll",
          "Right Hip Yaw", "Right Knee", "Right Ankle Pitch", "Right Ankle Roll",
          "Waist Yaw", "Waist Roll", "Waist Pitch",
          "Left Shoulder Pitch", "Left Shoulder Roll", "Left Shoulder Yaw", "Left Elbow",
          "Left Wrist Roll", "Left Wrist Pitch", "Left Wrist Yaw",
          "Right Shoulder Pitch", "Right Shoulder Roll", "Right Shoulder Yaw", "Right Elbow",
          "Right Wrist Roll", "Right Wrist Pitch", "Right Wrist Yaw",
        };
        bool any_high = false;
        std::string high_temp_msg = "Warning! High temperature at ";
        std::string high_temp_print_msg = "Warning! High temperature at ";
        bool first = true;
        for (int i = 0; i < G1_NUM_MOTOR; ++i) {
          if (motor_high_temp_[i]) {
            any_high = true;
            int16_t t = std::max(unitree_joint_state[i].temperature()[0],
                                 unitree_joint_state[i].temperature()[1]);
            if (!first) { high_temp_msg += ", "; high_temp_print_msg += ", "; }
            high_temp_msg += joint_names_hw[i];
            high_temp_print_msg += std::string(joint_names_hw[i]) + "(" + std::to_string(t) + ")";
            first = false;
          }
        }
        high_temp_warning_ = any_high;
        high_temp_message_ = any_high ? high_temp_msg : "";

        // Print to console at ~1s intervals while overheating (50 Hz control loop)
        if (any_high) {
          static int high_temp_print_counter = 0;
          if (high_temp_print_counter % 50 == 0) {
            std::cout << "[HighTemp] " << high_temp_print_msg << std::endl;
          }
          high_temp_print_counter++;
        }
      }

      std::array<double, 4> base_quat = float_to_double<4>(ls->imu_state().quaternion()); // qw, qx, qy, qz
      std::array<double, 3> base_ang_vel = float_to_double<3>(ls->imu_state().gyroscope());
      std::array<double, 3> base_accel = float_to_double<3>(ls->imu_state().accelerometer());

      std::array<double, 4> body_torso_quat = float_to_double<4>(imu_torso->quaternion()); //qw, qx, qy, qz 
      std::array<double, 3> body_torso_ang_vel = float_to_double<3>(imu_torso->gyroscope());
      std::array<double, 3> body_torso_accel = float_to_double<3>(imu_torso->accelerometer());

      // Collect hand states from Dex3 hands
      std::array<double, 7> left_hand_q = {0.0};
      std::array<double, 7> left_hand_dq = {0.0};
      std::array<double, 7> right_hand_q = {0.0};
      std::array<double, 7> right_hand_dq = {0.0};
      
      auto left_hand_state_ptr = dex3_hands_.getState(true);
      if (left_hand_state_ptr) {
        for (int i = 0; i < 7; ++i) {
          left_hand_q[i] = left_hand_state_ptr->motor_state()[i].q();
          left_hand_dq[i] = left_hand_state_ptr->motor_state()[i].dq();
        }
      }
      
      auto right_hand_state_ptr = dex3_hands_.getState(false);
      if (right_hand_state_ptr) {
        for (int i = 0; i < 7; ++i) {
          right_hand_q[i] = right_hand_state_ptr->motor_state()[i].q();
          right_hand_dq[i] = right_hand_state_ptr->motor_state()[i].dq();
        }
      }

      // Log robot state for analysis and debugging
      if (state_logger_) {
        // Get ROS timestamp if using ROS2 output interface (0.0 for non-ROS2 interfaces)
        double ros_timestamp = GetRosTimestamp();
        feedback_state_index_=state_logger_->LogFullState(base_quat, base_ang_vel, base_accel, body_torso_quat, body_torso_ang_vel, body_torso_accel,
                                    std::span(body_q),
                                    std::span(body_dq),
                                    std::span(last_action),
                                    std::span(motor_temperature),
                                    std::span(motor_error),
                                    std::span(motor_torque),
                                    battery_soc,
                                    std::span(left_hand_q),
                                    std::span(left_hand_dq),
                                    std::span(right_hand_q),
                                    std::span(right_hand_dq),
                                    std::span(last_left_hand_action),
                                    std::span(last_right_hand_action),
                                    ros_timestamp);
      }
      return true;
    }

    /**
     * @brief Snapshot all input-interface data into local buffers.
     *
     * Called once per control tick **before** GatherObservations().  Copies VR
     * positions / orientations / compliance, hand joints, upper-body targets,
     * and external token state from the active InputInterface into member
     * buffers so that observations, logging, and output all use a consistent
     * snapshot.
     *
     * Also handles the external-token-state fallback logic:
     *  - If encoder is loaded → token_state_data_ will be populated later
     *    by GatherTokenState() during observation gathering.
     *  - If no encoder and external token data arrives (ZMQ/ROS2) → copies it.
     *  - If no encoder and no external data → error recovery depending on
     *    initial_encoder_mode_ (-1 = stop, 0+ = fall back to local encoder).
     */
    bool GatherInputInterfaceData() {
      VLOG(2) << "[GatherInputInterfaceData] Starting to gather input interface data";

      // Snapshot input interface data into buffers before gathering observations
      // This ensures observations, logging, and output all use the same data
      // some of the data will be overwritten by the motion dataset if we are not using the buffered interface data
      std::tie(has_vr_3point_data_, vr_3point_position_buffer_) = input_interface_->GetVR3PointPosition();
      std::tie(std::ignore, vr_3point_orientation_buffer_) = input_interface_->GetVR3PointOrientation();
      vr_3point_compliance_buffer_ = input_interface_->GetVR3PointCompliance();
      std::tie(has_vr_5point_data_, vr_5point_position_buffer_) = input_interface_->GetVR5PointPosition();
      std::tie(std::ignore, vr_5point_orientation_buffer_) = input_interface_->GetVR5PointOrientation();
      std::tie(has_left_hand_data_, left_hand_joint_buffer_) = input_interface_->GetHandPose(true);
      std::tie(has_right_hand_data_, right_hand_joint_buffer_) = input_interface_->GetHandPose(false);
      std::tie(has_upper_body_data_, upper_body_joint_positions_buffer_) = input_interface_->GetUpperBodyJointPositions();
      std::tie(std::ignore, upper_body_joint_velocities_buffer_) = input_interface_->GetUpperBodyJointVelocities();
      std::tie(has_sparse_human_data_, sparse_human_window_buffer_) = input_interface_->GetSparseHumanWindow();
      std::tie(has_sparse_direct_data_, sparse_direct_window_buffer_) =
          input_interface_->GetSparseDirectWindow();
      const bool sparse_timing_hold_requested = input_interface_->ConsumeSparseTimingHoldRequest();
      const bool sparse_input_exit_hold_requested = input_interface_->ConsumeSparseHumanExitHoldRequest();
      const bool sparse_exit_hold_requested =
          sparse_input_exit_hold_requested || sparse_timing_hold_requested;
      const bool managed_root_hold = managed_control_ &&
          sparse_reference_frame_ == SparseReferenceFrame::kGlobal &&
          sparse_root_recovery_gate_.IsHolding();
      if (managed_root_reset_pending_ && sparse_input_exit_hold_requested) {
        // The Input thread publishes this only after cancelling and clearing
        // its stream. Do not release the root hold ahead of that acknowledgement.
        managed_root_reset_pending_ = false;
      }
      if (sparse_timing_hold_requested || managed_root_hold ||
          (managed_control_ && sparse_exit_hold_requested)) {
        // The input thread can expire the stream after the window snapshot
        // above. Timeout/managed pause wins over that snapshot in this tick.
        has_sparse_human_data_ = false;
        sparse_human_window_buffer_ = {};
      }
      const bool sparse_availability_changed =
          has_sparse_human_data_ != previous_has_sparse_human_data_;
      if (sparse_timing_hold_requested) sparse_timing_hold_active_ = true;
      if (hybrid_input_ && !sparse_timing_hold_requested && planner_ &&
          planner_->planner_state_.enabled && !has_sparse_human_data_)
        sparse_timing_hold_active_ = false;
      if (has_sparse_human_data_) {
        // A live packet supersedes the previous exit hold. If this session is
        // later force-cleared without an Enter request, retain legacy fallback.
        sparse_exit_hold_active_ = false;
        sparse_exit_hold_pending_ = false;
        sparse_timing_hold_active_ = false;
      }
      bool sparse_frame_rewound = false;
      if (has_sparse_human_data_ &&
          sparse_human_window_buffer_.HasMinimumFrames()) {
        const std::int64_t current_frame =
            sparse_human_window_buffer_.frame_indices.front();
        sparse_frame_rewound =
            last_sparse_human_frame_index_.has_value() &&
            current_frame < *last_sparse_human_frame_index_;
        last_sparse_human_frame_index_ = current_frame;
      } else {
        last_sparse_human_frame_index_.reset();
      }

      if (has_sparse_human_data_ && sparse_human_window_buffer_.timing_session != sparse_timing_session_) {
        sparse_frame_rewound = true;
        sparse_timing_session_ = sparse_human_window_buffer_.timing_session;
      }
      if (sparse_frame_rewound) {
        reinitialize_heading_ = true;
        std::cout << "[Sparse Human] Frame index rewound; starting a new session"
                  << std::endl;
      }

      if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal &&
          (sparse_availability_changed || sparse_frame_rewound)) {
        ResetSparseGlobalSession();
        if (has_sparse_human_data_) {
          // A new protocol-v5 session must capture both heading and XY anchors
          // from the same first accepted H-prime window.
          reinitialize_heading_ = true;
          std::cout << "[Sparse Human Global] New protocol-v5 session; "
                       "alignment will lock on its first window"
                    << std::endl;
        } else {
          std::cout << "[Sparse Human Global] Protocol-v5 session cleared" << std::endl;
        }
      }
      if (sparse_exit_hold_requested &&
          !(managed_root_hold && (sparse_exit_hold_pending_ || sparse_exit_hold_active_))) {
        // Defer FK capture until observation gathering, where the current
        // state and the canonical hardware default joint pose are available.
        sparse_exit_hold_pending_ = true;
        std::cout << "[Sparse Human] Protocol-v5 session cleared; "
                     "capturing current-heading exit hold"
                  << std::endl;
      }
      if (sparse_availability_changed) {
        previous_has_sparse_human_data_ = has_sparse_human_data_;
      }

      VLOG(2) << "[GatherInputInterfaceData] Snapshot complete - VR3Point: " << has_vr_3point_data_
              << ", VR5Point: " << has_vr_5point_data_
              << ", LeftHand: " << has_left_hand_data_
              << ", RightHand: " << has_right_hand_data_
              << ", SparseHuman: " << has_sparse_human_data_;

      auto last_update_time = input_interface_->GetLastUpdateTime();
      if (last_update_time.has_value()) {
        auto streaming_data_delay = std::chrono::steady_clock::now() - last_update_time.value();
        streaming_data_delay_rolling_stats_.push(static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(streaming_data_delay).count()));

        bool streaming_data_absent = streaming_data_delay > STREAMING_DATA_ABSENT_THRESHOLD;
        streaming_data_absent_debouncer_.update(streaming_data_absent);
      }

      auto low_state_data = low_state_buffer_.GetDataWithTime();
      bool low_state_late = (std::chrono::steady_clock::now() - low_state_data.timestamp) > LOW_STATE_LATE_THRESHOLD;

      audio_thread_->SetCommand(
        AudioCommand{
          .streaming_data_absent = streaming_data_absent_debouncer_.state(),
          .motor_error = error_monitor_.hasErrors(),
          .low_state_late = low_state_late,
          .tts_message = std::move(pending_tts_),
          .high_temperature = high_temp_warning_,
          .high_temperature_message = high_temp_message_,
        });
      pending_tts_.clear();

      // if encoder mode is not -2, we need to get the token state data either from the encoder or the external token state
      if (initial_encoder_mode_ != -2) {
        VLOG(2) << "[GatherInputInterfaceData] Token mode enabled (initial_encoder_mode_=" << initial_encoder_mode_
                << ", is_using_encoder_=" << is_using_encoder_ << ")";

        // get the external token state from the input interface
        bool has_ext_token_data;
        std::vector<double> temp_token_state_data;
        {
            std::lock_guard<std::mutex> motion_lock(current_motion_mutex_);
            std::tie(has_ext_token_data, temp_token_state_data) = input_interface_->GetExternalTokenState();
        }

        VLOG(2) << "[GatherInputInterfaceData] GetExternalTokenState - has_data: " << has_ext_token_data
                << ", size: " << temp_token_state_data.size();

        // if the external token state is not empty, we need to copy the data to the token_state_data_
        // and set the is_using_encoder_ to false
        if (has_ext_token_data) {
          VLOG(2) << "[GatherInputInterfaceData] External token data available";

          if (temp_token_state_data.empty()) {
            LOG(WARNING) << "[Token] External token state is empty despite has_ext_token_data=true";
            std::cout << "⚠ Warning: The external token state is empty" << std::endl;
            std::cout << "but interface says it has external token state" << std::endl;
            std::cout << "No copying happened." << std::endl;
            return true;
          }

          // check if the size of the temp_token_state_data is the same as the token_state_data_
          if (temp_token_state_data.size() != token_state_data_.size()) {
            LOG(WARNING) << "[Token] Size mismatch - received: " << temp_token_state_data.size()
                        << ", expected: " << token_state_data_.size();
            std::cout << "⚠ Warning: The size of the external token state is not the same as what defined in the config file" << std::endl;
            std::cout << "temp_token_state_data.size(): " << temp_token_state_data.size() << std::endl;
            std::cout << "token_state_data_.size(): " << token_state_data_.size() << std::endl;
            std::cout << "No copying happened." << std::endl;
          } else {
            std::copy(temp_token_state_data.begin(), temp_token_state_data.end(), token_state_data_.begin());
            is_using_encoder_ = false;

            VLOG(1) << "[Token] Successfully copied " << temp_token_state_data.size()
                    << " tokens, first 3: [" << token_state_data_[0] << ", "
                    << token_state_data_[1] << ", " << token_state_data_[2] << "]";

            // Safety: Mark that we've received at least one token
            if (!first_token_received_) {
              first_token_received_ = true;
              LOG(INFO) << "[Token Safety] ✓ First token received! Control can now be started.";
              std::cout << "[Token Safety] ✓ First token received! Control can now be started." << std::endl;
            }
            last_token_time_ = std::chrono::steady_clock::now();

            static int token_copy_count = 0;
            if (token_copy_count % 50 == 0) {  // Log every ~1 second
              LOG(INFO) << "[DEBUG-TOKEN] ✓ Token received! Count=" << token_copy_count
                       << ", Size=" << temp_token_state_data.size()
                       << ", First 5 values=[" << token_state_data_[0] << ", "
                       << token_state_data_[1] << ", " << token_state_data_[2] << ", "
                       << token_state_data_[3] << ", " << token_state_data_[4] << "]";
              std::cout << "[Token Flow] Copied external tokens, tokens[0]=" << token_state_data_[0] << std::endl;
              VLOG(1) << "[Token Flow] Copy count: " << token_copy_count << ", tokens[0]=" << token_state_data_[0];
            }
            token_copy_count++;
          }
        }
        else if (!has_ext_token_data && !is_using_encoder_) { // if encoder is not used and the external token state is empty
          VLOG(2) << "[GatherInputInterfaceData] No external token and not using encoder";
          LOG(WARNING) << "[DEBUG-TOKEN] ⚠ No external token data received! has_ext_token_data=" << has_ext_token_data
                       << ", is_using_encoder_=" << is_using_encoder_;

          if (initial_encoder_mode_ == -1) { // no encoder is loaded, we need to wait for the external tokens
            // Token input mode: waiting for external tokens
            auto now = std::chrono::steady_clock::now();

            // Check if we've received first token
            if (!first_token_received_) {
              // Warn but don't block - allow control to start
              static auto startup_time = std::chrono::steady_clock::now();
              auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - startup_time);

              // Reset the current token_state_data_ to zeros
              token_state_data_.assign(token_state_data_.size(), 0.0);

              static int wait_count = 0;
              if (wait_count % 250 == 0) {  // Print every ~5 seconds (50Hz * 250 = 5s)
                LOG(WARNING) << "[Token Safety] No tokens received yet (" << elapsed.count()
                            << "s elapsed). Using zero tokens.";
                std::cout << "⚠ [Token Safety] WARNING: No tokens received yet ("
                          << elapsed.count() << "s elapsed). "
                          << "Robot will use zero tokens until tokens start streaming." << std::endl;
              }
              wait_count++;
            } else {
              // We've received tokens before, check freshness
              if (last_token_time_.has_value()) {
                auto time_since_last = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - last_token_time_.value());

                if (time_since_last > TOKEN_TIMEOUT_MS) {
                  static int stale_count = 0;
                  if (stale_count % 50 == 0) {  // Warn every ~1 second
                    LOG(WARNING) << "[Token Safety] Token timeout: " << time_since_last.count()
                                << "ms > " << TOKEN_TIMEOUT_MS.count() << "ms. Using last received tokens.";
                    std::cout << "⚠ [Token Safety] WARNING: No tokens received for "
                              << time_since_last.count() << "ms (timeout: "
                              << TOKEN_TIMEOUT_MS.count() << "ms). "
                              << "Robot will use last received tokens." << std::endl;
                  }
                  stale_count++;
                  // Don't pause - just warn
                }
              }
            }

          } else {
            // if encoder mode is not -1, we need to turn on the encoder
            LOG(INFO) << "[Token] Switching to local encoder mode (encoder_mode=" << initial_encoder_mode_ << ")";
            std::cout << "No encoder is used and not using external tokens" << std::endl;
            std::cout << "Turning on the encoder now" << std::endl;
            is_using_encoder_ = true;
          }
        }
      }
      VLOG(2) << "[GatherInputInterfaceData] Complete";
      return true;
    }

    /**
     * @brief Run the policy neural network and produce a motor command.
     *
     * Converts the double-precision observation buffer to float, copies it
     * into the PolicyEngine's pinned input buffer, runs TensorRT inference,
     * then maps the action output (IsaacLab order) to a MotorCommand
     * (hardware order) using `g1_action_scale` and `default_angles`.
     */
    bool CreatePolicyCommand() {
      // A command is committed as one complete same-tick snapshot only after
      // inference, action clipping/mapping and final q_target validation.
      feedback_diagnostics_snapshot_.valid=false;
      VLOG(2) << "[CreatePolicyCommand] Starting policy inference, obs_buffer size: " << obs_buffer_.size();
      VLOG(2) << "[DEBUG-POLICY] ► Starting policy inference, obs_buffer size: " << obs_buffer_.size();

      // Convert double observation to float and populate policy's internal input buffer
      auto& obs_buffer_float = policy_engine_->GetInputBuffer();
      for (size_t i = 0; i < obs_buffer_.size(); i++) {
        obs_buffer_float[i] = static_cast<float>(obs_buffer_[i]);
      }

      if (!GuardFeedbackFP32("decoder_input1319", obs_buffer_float)) return false;

      VLOG(3) << "[CreatePolicyCommand] Observation buffer converted to float, first 5 values: ["
              << obs_buffer_float[0] << ", " << obs_buffer_float[1] << ", "
              << obs_buffer_float[2] << ", " << obs_buffer_float[3] << ", "
              << obs_buffer_float[4] << "]";
      VLOG(2) << "[DEBUG-POLICY] Observation buffer first 10 values: ["
                << obs_buffer_float[0] << ", " << obs_buffer_float[1] << ", "
                << obs_buffer_float[2] << ", " << obs_buffer_float[3] << ", "
                << obs_buffer_float[4] << ", " << obs_buffer_float[5] << ", "
                << obs_buffer_float[6] << ", " << obs_buffer_float[7] << ", "
                << obs_buffer_float[8] << ", " << obs_buffer_float[9] << "]";

      // Run policy inference (handles CPU→GPU transfer, inference, GPU→CPU transfer)
      VLOG(2) << "[CreatePolicyCommand] Running TensorRT inference";
      VLOG(2) << "[DEBUG-POLICY] Running TensorRT inference...";
      const auto decoder_started = std::chrono::steady_clock::now();
      if (!policy_engine_->Infer()) {
        LOG(ERROR) << "[CreatePolicyCommand] Policy inference failed";
        LOG(ERROR) << "[DEBUG-POLICY] ✗ Policy inference FAILED!";
        std::cerr << "✗ Error: Policy inference failed" << std::endl;
        return false;
      }
      const auto decoder_completed = std::chrono::steady_clock::now();
      decoder_inference_us_ = std::chrono::duration<double, std::micro>(decoder_completed - decoder_started).count();
      const double feedback_inference_time_s=std::chrono::duration<double>(
          decoder_completed.time_since_epoch()).count();
      ReportFeedbackGraphRuntimeState();

      VLOG(2) << "[CreatePolicyCommand] Inference complete, processing action output";
      VLOG(2) << "[DEBUG-POLICY] ✓ Inference complete! Processing action output...";

      // Get action output buffer
      auto& action_buffer = policy_engine_->GetActionBuffer();
      float* floatarr = action_buffer.data();
      if (!GuardFeedbackFP32("decoder_action29", action_buffer)) return false;

      VLOG(3) << "[CreatePolicyCommand] Action output first 5 values (IsaacLab order): ["
              << floatarr[0] << ", " << floatarr[1] << ", "
              << floatarr[2] << ", " << floatarr[3] << ", "
              << floatarr[4] << "]";
      VLOG(2) << "[DEBUG-POLICY] Action output first 10 values (IsaacLab order): ["
                << floatarr[0] << ", " << floatarr[1] << ", "
                << floatarr[2] << ", " << floatarr[3] << ", "
                << floatarr[4] << ", " << floatarr[5] << ", "
                << floatarr[6] << ", " << floatarr[7] << ", "
                << floatarr[8] << ", " << floatarr[9] << "]";

      // ActionManager in training consumes clamp(raw_action,-20,20). Use
      // that same action for motor scaling AND the next proprio last-action
      // history. Keep engine/raw_action snapshots untouched for ONNX parity.
      std::array<float,29> applied_action{};
      if (feedback_deployment_) {
        for (std::size_t i=0; i<applied_action.size(); ++i) {
          applied_action[i] = anchor::feedback::ProcessPolicyAction(
              action_buffer[i], true, feedback_action_clip_value_);
        }
        floatarr = applied_action.data();
      }

      // Map actions from IsaacLab order to MuJoCo hardware order
      MotorCommand motor_command_tmp;
      for (int i = 0; i < G1_NUM_MOTOR; i++) {
        const double action_value = static_cast<double>(floatarr[isaaclab_to_mujoco[i]]) * g1_action_scale[i];
        last_action[i] = static_cast<double>(floatarr[i]);
        motor_command_tmp.q_target.at(i) = static_cast<float>(default_angles[i] + action_value);
        motor_command_tmp.tau_ff.at(i) = 0.0;
        motor_command_tmp.kp.at(i) = kps[i];
        motor_command_tmp.kd.at(i) = kds[i];
        motor_command_tmp.dq_target.at(i) = 0.0;
      }

      // --- Smooth transitions on VLA engage / disengage ------------------------
      // The real "VLA engaged" / "VLA paused" events are the EDGES of is_using_encoder_,
      // not the operator_state.play edge: at Execute, play rises a few ticks BEFORE the
      // external tokens actually take over, and the robot only jumps to the VLA pose when
      // is_using_encoder_ flips false (tokens copied in GatherInputInterfaceData). At
      // Pause, the tokens stop and is_using_encoder_ flips back true — that is when the
      // robot would jump back. These edges happen ONLY in the VLA deploy (teleop runs the
      // local encoder, so is_using_encoder_ stays true and never edges), so no extra gate
      // is needed. used_low_state_data_ was refreshed this tick by GatherRobotStateToLogger.
      // On EITHER edge the raw policy output switches and would jump: on engage (1→0)
      // it becomes the VLA pose; on disengage/Pause (0→1) the decoder reverts to the
      // local encoder at play=0 and the policy naturally produces the SONIC standing
      // pose (the same pose as right after Stand — NOT the non-SONIC default_angles/INIT
      // reset). We do NOT override q_target toward any fixed pose: we simply ease it from
      // the measured pose into whatever the policy now outputs, so the engine produces the
      // correct target (VLA motion, or SONIC standing) and the fade only removes the jump.
      // The decoder stays in CONTROL the whole time (Pause does not trigger
      // operator_state.pause/INIT), so SONIC keeps running.
      //
      // On Pause the token-space easing alone is the smoothing. token_blender_
      // ran earlier this tick (GatherObservations precedes this), and it eases
      // the WHOLE body from the last VLA token into the local encoder's output,
      // which is the SONIC standing pose the policy is about to produce anyway.
      // Fading q_target on top of that smoothed a jump that no longer happens:
      // it only made the arms lag, and it did so on the upper body alone while
      // the legs already tracked the eased token. The fade stays as the fallback
      // for the case where the token easing did NOT engage (token size mismatch,
      // no previous token, blend disabled) — there the pose really would snap.
      const bool enc_now = is_using_encoder_;
      if (prev_using_encoder_ != enc_now) {
        // Engage keeps its fade: the incoming external token is the relay's
        // stand token, whose decoded pose need not match where the robot is
        // physically standing, and only a fade that STARTS at the measured pose
        // can absorb that gap. Disengage has no such gap — it returns to the
        // policy's own output.
        const bool token_eased = token_blender_.active();
        const double secs = enc_now ? (token_eased ? 0.0 : kPauseSettleSecs)
                                    : kSmoothStartSecs;   // engage → fade into VLA
        if (secs > 0.0) {
          play_blend_total_ = std::max(1, static_cast<int>(secs / control_dt_ + 0.5));
          play_blend_idx_ = 0;
          const auto ls = used_low_state_data_.data;
          for (int i = 0; i < G1_NUM_MOTOR; i++) {
            play_blend_q_start_[i] = ls ? ls->motor_state()[i].q()
                                        : static_cast<double>(motor_command_tmp.q_target.at(i));
          }
          std::cout << (enc_now ? "[SmoothPause] VLA paused (token easing unavailable) — "
                                  "easing q_target to SONIC standing over "
                                : "[SmoothStart] VLA engaged — fading policy in over ")
                    << play_blend_total_ << " frames (" << secs << "s)" << std::endl;
        } else {
          // Cancel any fade still running from the engage edge: letting it play
          // out would drag the upper body toward a start pose the robot has
          // already left, against a token that is now easing the other way.
          play_blend_idx_ = -1;
          if (enc_now) {
            std::cout << "[SmoothPause] VLA paused — token-space easing covers "
                         "the whole body, no q_target fade" << std::endl;
          }
        }
      }
      prev_using_encoder_ = enc_now;

      if (play_blend_idx_ >= 0 && play_blend_idx_ < play_blend_total_) {
        double a = (play_blend_total_ <= 1)
                     ? 1.0
                     : static_cast<double>(play_blend_idx_) /
                           static_cast<double>(play_blend_total_ - 1);
        a = a * a * (3.0 - 2.0 * a);  // smoothstep: 0→1, zero slope at both ends
        // IMPORTANT: only ease the UPPER body (waist + arms, mujoco idx 12..28). The
        // lower body (legs, idx 0..11) must keep tracking the raw policy output so the
        // policy's closed-loop balance is never overridden — blending leg targets through
        // intermediate poses makes the robot step/stagger to catch its balance. The
        // visible "jump" the smoothing targets is the arms/torso, which don't carry balance.
        for (int j : upper_body_joint_mujoco_order_in_mujoco_index) {
          motor_command_tmp.q_target.at(j) = static_cast<float>(
              (1.0 - a) * play_blend_q_start_[j] +
              a * static_cast<double>(motor_command_tmp.q_target.at(j)));
        }
        if (++play_blend_idx_ >= play_blend_total_) {
          play_blend_idx_ = -1;
          std::cout << "[Smooth] transition complete" << std::endl;
        }
      }

      VLOG(3) << "[CreatePolicyCommand] Motor commands computed, first 3 q_targets: ["
              << motor_command_tmp.q_target[0] << ", "
              << motor_command_tmp.q_target[1] << ", "
              << motor_command_tmp.q_target[2] << "]";
      VLOG(2) << "[DEBUG-POLICY] Motor commands computed, first 6 q_targets: ["
                << motor_command_tmp.q_target[0] << ", "
                << motor_command_tmp.q_target[1] << ", "
                << motor_command_tmp.q_target[2] << ", "
                << motor_command_tmp.q_target[3] << ", "
                << motor_command_tmp.q_target[4] << ", "
                << motor_command_tmp.q_target[5] << "]";

      if (!GuardFeedbackFP32("q_target29", motor_command_tmp.q_target)) return false;
      if(policy_engine_->HasFeedbackDiagnostics()) {
        auto& snapshot=feedback_diagnostics_snapshot_;
        snapshot.state_index=feedback_state_index_;
        snapshot.decoder=policy_engine_->GetFeedbackDiagnostics();
        snapshot.inference_time_s=feedback_inference_time_s;
        snapshot.error_source=anchor::feedback::SourceBit(feedback_error_source_);
        if(obs_buffer_float.size()!=snapshot.decoder_input.size() || action_buffer.size()!=snapshot.raw_action.size())
          return false;
        std::copy(obs_buffer_float.begin(),obs_buffer_float.end(),snapshot.decoder_input.begin());
        std::copy(action_buffer.begin(),action_buffer.end(),snapshot.raw_action.begin());
        std::copy(applied_action.begin(),applied_action.end(),snapshot.clipped_action.begin());
        std::copy(motor_command_tmp.q_target.begin(),motor_command_tmp.q_target.end(),snapshot.q_target.begin());
        if(!snapshot.Commit())return false;
      }
      motor_command_buffer_.SetData(motor_command_tmp);
      if(policy_engine_->HasFeedbackDiagnostics())feedback_diagnostics_buffer_.SetData(feedback_diagnostics_snapshot_);

      VLOG(2) << "[CreatePolicyCommand] Complete, motor commands published to buffer";
      VLOG(2) << "[DEBUG-POLICY] ✓ Motor commands published to buffer successfully!";
      return true;
    }

    /**
     * @brief Advance the playback cursor and blend planner output.
     *
     * Called at the end of each control tick.  Two cases:
     *
     * 1. **Planner active**: Checks if a new planner animation is available.
     *    If so, blends it into the existing planner_motion_ using a linear
     *    cross-fade over 8 frames.  Then advances current_frame_ by 1.
     *
     * 2. **Reference-motion mode**: Advances current_frame_ by 1.  Clamps or
     *    resets to 0 when the motion ends (except for "streamed" motions,
     *    which hold the last valid frame while waiting for new data).
     *
     * @return True on success.
     */
    bool CurrentFrameAdvancement() {
      // get current motion and frame from planner when planner is enabled and initialized
      std::lock_guard<std::mutex> motion_lock(current_motion_mutex_);
      // Protocol v5 carries its own complete H-prime temporal window.  It does
      // not replace current_motion_, so allowing the fallback/planner cursor to
      // advance here would eventually finish that unrelated motion and set
      // reinitialize_heading_, periodically discontinuing the sparse reference.
      if (!ShouldAdvanceFallbackMotion(
              has_sparse_human_data_, sparse_human_window_buffer_)) {
        return true;
      }
      if (planner_ && planner_->planner_state_.enabled && planner_->planner_state_.initialized) {
        std::lock_guard<std::mutex> planner_lock(planner_->planner_motion_mutex_);
        
        // Check if the planner thread has finished generating a valid animation:
        if (planner_->motion_available_ && planner_->planner_motion_50hz_.timesteps > 0) {
          
          const auto &planner_motion_gen = planner_->planner_motion_50hz_;
          planner_->motion_available_ = false;

          // special case if this is the first time we're receiving a planner motion:
          bool is_the_first_time = false;
          bool success = false;
          if(planner_motion_->timesteps == 0)
          {
            // step through the frames and copy the animation over:
            for(int f = 0; f < planner_motion_gen.timesteps; ++f)
            {
              std::copy(
                planner_motion_gen.JointPositions(f),
                planner_motion_gen.JointPositions(f) + planner_motion_gen.GetNumJoints(),
                planner_motion_->JointPositions(f)
              );

              std::copy(
                planner_motion_gen.JointVelocities(f),
                planner_motion_gen.JointVelocities(f) + planner_motion_gen.GetNumJoints(),
                planner_motion_->JointVelocities(f)
              );

              planner_motion_->BodyPositions(f)[0] = planner_motion_gen.BodyPositions(f)[0];
              planner_motion_->BodyQuaternions(f)[0] = planner_motion_gen.BodyQuaternions(f)[0];
            }
            planner_motion_->timesteps = planner_motion_gen.timesteps;
            success = true;
            is_the_first_time = true;
          }
          else
          {

            auto fgen = planner_->gen_frame_;

            // Ok, a new planner animation is available. We want to do these things:
            //  * rebase the old planner_motion_ so current_frame_ is at frame 0
            //  * fade in the new planner animation, starting at frame fgen - current_frame_
            //    (or frame 0 if fgen < current_frame_)

            // The newly generated animation starts at frame fgen - current_frame_ on this
            // new timeline, so the total length of the animation will be this:
            auto new_anim_length = fgen - current_frame_ + planner_motion_gen.timesteps;

            // guess we've got to sit this out if things arrived so late that we don't have any frames
            // we can copy over...
            if(new_anim_length > 0)
            {
              // We want to insert a region where the old animation is blended with the new one
              // using a linearly decaying weight. If current_frame_ > fgen, this needs to start
              // immediately, otherwise it should start at at frame fgen - current_frame_:
              auto blend_start_frame = std::max(0, fgen - current_frame_);

              // choosing 8 for the width of the blend region because this is about the size of the
              // context we use for conditioning the planner model
              const int blend_num_frames = planner_tuning_.BlendFrames(
                  planner_->generated_mode_ == static_cast<int>(LocomotionMode::IDLE));

              // step through the frames and blend the animations:
              for(int f = 0; f < new_anim_length; ++f)
              {
                // corresponding frames in the old animation and the new one from the
                // planner that we're blending in:
                int f_old = f + current_frame_;
                int f_new = f_old - fgen;

                // clamp to valid ranges:
                f_old = std::clamp(f_old, 0, planner_motion_->timesteps - 1);
                f_new = std::clamp(f_new, 0, planner_motion_gen.timesteps - 1);
                
                // calculate linearly decaying blend weight:
                double w_new = double(f - blend_start_frame) / blend_num_frames;
                w_new = planner_tuning_.Blend(w_new);
                double w_old = 1.0 - w_new;

                // blend joint_positions + joint_velocities:
                for(size_t j=0; j < planner_motion_->GetNumJoints(); ++j)
                {
                  planner_motion_->JointPositions(f)[j] = 
                    w_old * planner_motion_->JointPositions(f_old)[j] +
                    w_new * planner_motion_gen.JointPositions(f_new)[j];
                  planner_motion_->JointVelocities(f)[j] = 
                      w_old * planner_motion_->JointVelocities(f_old)[j] +
                      w_new * planner_motion_gen.JointVelocities(f_new)[j];
                }

                // blend the global xyz position:
                for(int j=0; j < 3; ++j)
                {
                  planner_motion_->BodyPositions(f)[0][j] = 
                      w_old * planner_motion_->BodyPositions(f_old)[0][j] +
                      w_new * planner_motion_gen.BodyPositions(f_new)[0][j];
                }
                
                // blend the global rotation quaternion using a slerp:
                std::array<double, 4> q0 = planner_motion_->BodyQuaternions(f_old)[0];
                std::array<double, 4> q1 = planner_motion_gen.BodyQuaternions(f_new)[0];
                planner_motion_->BodyQuaternions(f)[0] = quat_slerp_d(q0, q1, w_new);
              }

              // set the new timestep count and reset the current frame to 0:
              planner_motion_->timesteps = new_anim_length;
              success = true;
            }
          }

          if(success)
          {
            if (planner_tuning_.noncross_sole_margin_m > 0.) {
              if (!EnsureSparseRobotFk()) return false;
              PlannerFootSeparation constraint(*sparse_robot_fk_, planner_tuning_.noncross_pairwise);
              constraint.Apply(*planner_motion_, planner_tuning_.noncross_sole_margin_m);
            }
            if(planner_motion_file_)
            {
              // log the motion that we just copied/blended over:
              for(int frame = 0; frame < planner_motion_->timesteps; frame++) {
                (*planner_motion_file_) << planner_motion_->BodyPositions(frame)[0][0] << ",";
                (*planner_motion_file_) << planner_motion_->BodyPositions(frame)[0][1] << ",";
                (*planner_motion_file_) << planner_motion_->BodyPositions(frame)[0][2] << ",";

                (*planner_motion_file_) << planner_motion_->BodyQuaternions(frame)[0][0] << ",";
                (*planner_motion_file_) << planner_motion_->BodyQuaternions(frame)[0][1] << ",";
                (*planner_motion_file_) << planner_motion_->BodyQuaternions(frame)[0][2] << ",";
                (*planner_motion_file_) << planner_motion_->BodyQuaternions(frame)[0][3] << ",";

                for(int i = 0; i < 29; i++) {
                  (*planner_motion_file_) << planner_motion_->JointPositions(frame)[isaaclab_to_mujoco[i]] << ",";
                }

                (*planner_motion_file_) << std::endl;
              }

              // insert a blank line to separate motions:
              (*planner_motion_file_) << std::endl;
            }

            // switch the current motion to planner_motion:
            current_frame_ = 0;
            // Assign shared_ptr directly - planner_motion_ is already a shared_ptr
            current_motion_ = planner_motion_;
            idle_readapt_stored_ = false;
            if(is_the_first_time) {
              reinitialize_heading_ = true;
            }
          }
        }
          
        // Frame advancement at control frequency (50Hz) for smooth playback
        if (current_motion_->timesteps > 0 && operator_state.play) {
          int new_frame = current_frame_ + 1;
            if (new_frame >= current_motion_->timesteps) {
              new_frame = current_motion_->timesteps - 1; // Clamp to last frame
              // Error-based readaptation in idle mode with double-threshold state machine.
              // IDLE: do nothing. ADAPTING: blend toward robot state. RECOVERING: blend toward planner target.
              auto movement_state_data = movement_state_buffer_.GetDataWithTime().data;
              if(movement_state_data && movement_state_data->locomotion_mode == static_cast<int>(LocomotionMode::IDLE)) {
                auto low_state = low_state_buffer_.GetDataWithTime().data;
                if (low_state) {
                  auto motor_state = low_state->motor_state();

                  // Store original planner targets on first entry
                  if (!idle_readapt_stored_) {
                    for (int idx : lower_body_joint_isaaclab_order_in_isaaclab_index) {
                      idle_readapt_original_targets_[idx] = planner_motion_->JointPositions(new_frame)[idx];
                    }
                    idle_readapt_stored_ = true;
                    idle_readapt_state_ = IdleReadaptState::IDLE;
                  }

                  // Compute average error across all lower-body joints
                  double total_error = 0.0;
                  for (int idx : lower_body_joint_isaaclab_order_in_isaaclab_index) {
                    total_error += std::abs(planner_motion_->JointPositions(new_frame)[idx]
                                            - motor_state[mujoco_to_isaaclab[idx]].q());
                  }
                  double avg_error = total_error / static_cast<double>(lower_body_joint_isaaclab_order_in_isaaclab_index.size());

                  // State transitions
                  switch (idle_readapt_state_) {
                    case IdleReadaptState::IDLE:
                      if (avg_error > kAdaptTrigger) {
                        idle_readapt_state_ = IdleReadaptState::ADAPTING;
                      } else if (avg_error < kRecoverTrigger) {
                        idle_readapt_state_ = IdleReadaptState::RECOVERING;
                      }
                      break;
                    case IdleReadaptState::ADAPTING:
                      if (avg_error < kAdaptStop) {
                        idle_readapt_state_ = IdleReadaptState::IDLE;
                      }
                      break;
                    case IdleReadaptState::RECOVERING:
                      if (avg_error > kAdaptTrigger) {
                        idle_readapt_state_ = IdleReadaptState::ADAPTING;
                      }
                      break;
                  }

                  // Apply blend based on current state
                  if (idle_readapt_state_ == IdleReadaptState::ADAPTING) {
                    for (int idx : lower_body_joint_isaaclab_order_in_isaaclab_index) {
                      double actual = motor_state[mujoco_to_isaaclab[idx]].q();
                      planner_motion_->JointPositions(new_frame)[idx] =
                          0.98 * planner_motion_->JointPositions(new_frame)[idx] + 0.02 * actual;
                    }
                  } else if (idle_readapt_state_ == IdleReadaptState::RECOVERING) {
                    for (int idx : lower_body_joint_isaaclab_order_in_isaaclab_index) {
                      planner_motion_->JointPositions(new_frame)[idx] =
                          0.98 * planner_motion_->JointPositions(new_frame)[idx] + 0.02 * idle_readapt_original_targets_[idx];
                    }
                  }
                  // IDLE state: do nothing
                }
              }
            }
          current_frame_ = new_frame;
        }
      }

      // Update motion frame playback for non-planner motion
      bool use_planner_motion = (current_motion_ && current_motion_ == planner_motion_);
      if (!use_planner_motion && current_motion_ && current_motion_->timesteps > 0 && operator_state.play) {
        // Update display motion current frame
        current_frame_++;
        // Check if motion completed (reached the end)
        if (current_motion_->name != "streamed") {
          if (current_frame_ >= current_motion_->timesteps) {
            operator_state.play = false;
            if (current_motion_ ->name != "temporary_motion") {
              std::cout << "______________________________________________________" << std::endl;
              std::cout << "Motion index: " << motion_reader_.current_motion_index_ << " : " << current_motion_->name << " completed." << std::endl;
              std::cout << "______________________________________________________" << std::endl;
            } else {
              std::cout << "Temporary motion completed." << std::endl;
            }
            current_frame_ = 0; // Reset to beginning
            // Total reset: both base quaternion and delta heading
            reinitialize_heading_ = true;
            std::cout << "Reset to frame 0." << std::endl;
          }
        } else {
          if (current_frame_ >= current_motion_->timesteps - saved_frame_for_observation_window_) {
            current_frame_ = current_frame_ - 1;
            std::cout << "Motion " << current_motion_->name << " completed and waiting following motion" << std::endl;                    
          }
        }
      }
      return true;
    }

    /**
     * @brief Input thread body (100 Hz).
     *
     * 1. Calls input_interface_->update() to poll keyboard / gamepad / network.
     * 2. Forwards raw gamepad data from LowState to the active interface.
     * 3. Calls input_interface_->handle_input() to translate flags into
     *    system-state changes (motion switching, planner commands, etc.).
     * 4. Optionally records / plays back input state for offline replay.
     */
    void Input() {
      if (operator_state.stop) { return; }
      const auto low_state_snapshot = low_state_buffer_.GetDataWithTime();
      const auto low_state_data = low_state_snapshot.data;
      if (managed_control_) {
        const bool fresh = motor_safety::Fresh(static_cast<bool>(low_state_data),
            motor_safety::Clock::now() - low_state_snapshot.timestamp, LOW_STATE_ABSENT_THRESHOLD);
        input_interface_->UpdateWirelessRemote(
            low_state_data ? low_state_data->wireless_remote().data() : nullptr,
            low_state_data ? low_state_data->wireless_remote().size() : 0, fresh);
      }
      // Update input interface (poll for new data)
      input_interface_->update();
      
      // Handle input using the interface - input handler updates everything directly
      std::array<double, 4> current_quat = {0.0, 0.0, 0.0, 1.0};
      if(low_state_data) {
        current_quat = float_to_double<4>(low_state_data->imu_state().quaternion());
      }
      
      // Update gamepad data if using gamepad interface (or manager)
      if (auto gamepad = dynamic_cast<unitree::common::Gamepad*>(input_interface_.get())) {
        if(low_state_data) {
          memcpy(gamepad->gamepad_data.buff, &low_state_data->wireless_remote()[0], 40);
        }else{
          for(int i = 0; i < 40; i++) {
            gamepad->gamepad_data.buff[i] = 0;
          }
        }
      }
      else if (auto manager = dynamic_cast<InterfaceManager*>(input_interface_.get())) {
        if (low_state_data) {
          manager->UpdateGamepadRemoteData(&low_state_data->wireless_remote()[0], 40);
        } else {
          uint8_t zeros[40] = {0};
          manager->UpdateGamepadRemoteData(zeros, 40);
        }
      }
      else if (auto gamepad_mgr = dynamic_cast<GamepadManager*>(input_interface_.get())) {
        if (low_state_data) {
          gamepad_mgr->UpdateGamepadRemoteData(&low_state_data->wireless_remote()[0], 40);
        } else {
          uint8_t zeros[40] = {0};
          gamepad_mgr->UpdateGamepadRemoteData(zeros, 40);
        }
      }
    
     
      bool has_planner = static_cast<bool>(planner_);
      
      if (has_planner) {
        input_interface_->handle_input(motion_reader_, current_motion_, current_frame_, operator_state,
                                      reinitialize_heading_, heading_state_buffer_, has_planner, planner_->planner_state_, movement_state_buffer_, current_motion_mutex_, report_temperature_);
      } else {
        PlannerState planner_state{false, false};
        input_interface_->handle_input(motion_reader_, current_motion_, current_frame_, operator_state,
                                      reinitialize_heading_, heading_state_buffer_, has_planner, planner_state, movement_state_buffer_, current_motion_mutex_, report_temperature_);
      }

      if (playback_input_file_ && program_state_ == ProgramState::CONTROL) {
        std::string line;
        PlannerState ps{false, false};
        auto &planner_state = has_planner ? planner_->planner_state_ : ps;
        if (std::getline(*playback_input_file_, line)) {

          MovementState movement_state;
          std::istringstream iss(line);
          std::string token;
          std::getline(iss, token, ',');
          motion_reader_.current_motion_index_ = std::stoi(token);
          std::getline(iss, token, ',');
          //current_frame_ = std::stoi(token);
          std::getline(iss, token, ',');
          operator_state.play = std::stoi(token);
          std::getline(iss, token, ',');
          operator_state.start = std::stoi(token);
          std::getline(iss, token, ',');
          operator_state.stop = std::stoi(token);
          std::getline(iss, token, ',');
          planner_state.enabled = std::stoi(token);
          std::getline(iss, token, ',');
          planner_state.initialized = std::stoi(token);
          std::getline(iss, token, ',');
          movement_state.locomotion_mode = std::stoi(token);
          std::getline(iss, token, ',');
          movement_state.movement_direction[0] = std::stof(token);
          std::getline(iss, token, ',');
          movement_state.movement_direction[1] = std::stof(token);
          std::getline(iss, token, ',');
          movement_state.movement_direction[2] = std::stof(token);
          std::getline(iss, token, ',');
          movement_state.facing_direction[0] = std::stof(token);
          std::getline(iss, token, ',');
          movement_state.facing_direction[1] = std::stof(token);
          std::getline(iss, token, ',');
          movement_state.facing_direction[2] = std::stof(token);
          std::getline(iss, token, ',');
          movement_state.movement_speed = std::stof(token);
          movement_state_buffer_.SetData(movement_state);

          if(!(has_planner && planner_state.enabled && planner_state.initialized)) {
            std::lock_guard<std::mutex> lock(current_motion_mutex_);
            current_motion_ = motion_reader_.GetMotionShared(motion_reader_.current_motion_index_);
          }
        }
      }

      if (record_input_file_ && program_state_ == ProgramState::CONTROL) {
        auto movement_state_data = movement_state_buffer_.GetDataWithTime();
        PlannerState ps{false, false};
        const auto &planner_state = has_planner ? planner_->planner_state_ : ps;
        (*record_input_file_) << motion_reader_.current_motion_index_ << ",";
        (*record_input_file_) << current_frame_ << ",";
        (*record_input_file_) << operator_state.play.load() << ",";
        (*record_input_file_) << operator_state.start.load() << ",";
        (*record_input_file_) << operator_state.stop.load() << ",";

        (*record_input_file_) << planner_state.enabled.load() << ",";
        (*record_input_file_) << planner_state.initialized.load() << ",";
        
        (*record_input_file_) << movement_state_data.data->locomotion_mode << ",";
        (*record_input_file_) << movement_state_data.data->movement_direction[0] << ",";
        (*record_input_file_) << movement_state_data.data->movement_direction[1] << ",";
        (*record_input_file_) << movement_state_data.data->movement_direction[2] << ",";
        (*record_input_file_) << movement_state_data.data->facing_direction[0] << ",";
        (*record_input_file_) << movement_state_data.data->facing_direction[1] << ",";
        (*record_input_file_) << movement_state_data.data->facing_direction[2] << ",";
        (*record_input_file_) << movement_state_data.data->movement_speed << ",";
        (*record_input_file_) << movement_state_data.data->height << ",";
        (*record_input_file_) << std::endl;
      }

    }

    /**
     * @brief Planner thread body (10 Hz).
     *
     * When the planner is enabled:
     *  - First call: initialises the planner with the robot's current pose
     *    (base quaternion + joint positions) and runs an initial inference.
     *  - Subsequent calls: reads the latest MovementState from the
     *    movement_state_buffer_, decides whether a replan is needed (mode
     *    change, direction change, or periodic timer), and if so calls
     *    UpdatePlanning() which runs TensorRT inference and produces a new
     *    30 Hz trajectory (resampled to 50 Hz by the base class).
     *
     * Replan intervals vary by locomotion type:
     *  - Running: every 0.1 s
     *  - Crawling: every 0.2 s
     *  - Boxing: every 1.0 s
     *  - Default: every 1.0 s
     *
     * The generated animation is stored in planner_->planner_motion_50hz_
     * and picked up by CurrentFrameAdvancement() in the control thread.
     */
    void Planner() {
      if (operator_state.stop) { return; }
      auto low_state_data = low_state_buffer_.GetDataWithTime();
      const std::shared_ptr<const LowState_> ls = low_state_data.data;
      
      if (planner_ && planner_->planner_state_.enabled) {
        if (ls) {
          if (!planner_->planner_state_.initialized) {
            try {
              std::cout << "Initializing planner..." << std::endl;
              { std::lock_guard<std::mutex> lock(current_motion_mutex_); planner_motion_->timesteps = 0; }
              std::cout << "Setting planner_motion encode mode to " << initial_encoder_mode_ << std::endl;
              planner_motion_->SetEncodeMode(initial_encoder_mode_);
              // Get base quaternion and joint positions from robot state
              std::array<double, 4> base_quat = float_to_double<4>(ls->imu_state().quaternion());
              std::array<double, 29> joint_positions;
              for (int i = 0; i < G1_NUM_MOTOR; i++) {
                joint_positions[i] = ls->motor_state()[i].q();
              }
              // Initialize planner with robot state
              if(!planner_->Initialize(base_quat, joint_positions)) {
                throw std::runtime_error("Error when initializing planner");
              }

              std::cout << "Planner initialized successfully!" << std::endl;
              
              // Start recording session for planner motion (if enabled)
              if (enable_motion_recording_) {
                if (planner_motion_recorder_.IsActive()) {
                  planner_motion_recorder_.Finalize();
                }
                planner_motion_recorder_.StartSession("planner_motion");
              }
              
            } catch (const std::exception& e) {
              std::cout << "✗ Error initializing planner: " << e.what() << std::endl;
              if (managed_control_) operator_state.stop = true;
              std::cout << "Disabling planner to prevent further errors..." << std::endl;
              planner_->planner_state_.enabled = false;
              planner_->planner_state_.initialized = false;
              { std::lock_guard<std::mutex> lock(current_motion_mutex_); planner_motion_->timesteps = 0; }
              // reset operator state and current motion and frame
              {
                std::lock_guard<std::mutex> lock(current_motion_mutex_);
                operator_state.play = false;
                current_frame_ = 0;
                current_motion_ = motion_reader_.GetMotionShared(motion_reader_.current_motion_index_);
              }
              // Finalize recording if initialization failed
              if (planner_motion_recorder_.IsActive()) {
                planner_motion_recorder_.Finalize();
              }
              
              return;
            }
          } 
          else {
            bool empty_motion;
            { std::lock_guard<std::mutex> lock(current_motion_mutex_); empty_motion = planner_motion_->timesteps == 0; }
            if (empty_motion) {
              std::cout << "Planner() no data in planner_motion_, returning. If control loop is started, this should only happen once when planner is initialized. If control loop is not started, this should keep returning until control loop is started." << std::endl;
              return;
            }
            bool need_replan = false;

            // bool of different reason to replan
            bool time_to_replan = false;
            bool facing_direction_changed = false;
            bool height_changed = false;
            bool movement_mode_changed = false;
            bool movement_speed_changed = false;
            bool movement_direction_changed = false;
            bool under_static_motion_mode = is_static_motion_mode(static_cast<LocomotionMode>(last_movement_state_.locomotion_mode));

            // Read current movement mode from thread-safe buffer
            auto movement_state_data = movement_state_buffer_.GetDataWithTime();

            if (movement_state_data.data) {
              planner_->ObserveReferenceTick(operator_state.policy_tick.load(), control_dt_);
              planner_->ObserveCommandHeading(movement_state_data.data->facing_direction, planner_dt_);
              // bool of checking if facing direction is changed
              facing_direction_changed = movement_state_data.data->facing_direction[0] != last_movement_state_.facing_direction[0] || 
                                          movement_state_data.data->facing_direction[1] != last_movement_state_.facing_direction[1] || 
                                          movement_state_data.data->facing_direction[2] != last_movement_state_.facing_direction[2];
              // bool of checking if height is changed
              height_changed = movement_state_data.data->height != last_movement_state_.height;
              // bool of checking if movement mode is changed
              movement_mode_changed = movement_state_data.data->locomotion_mode != last_movement_state_.locomotion_mode;
              // bool of checking if movement speed is changed
              movement_speed_changed = movement_state_data.data->movement_speed != last_movement_state_.movement_speed;
              // bool of checking if movement direction is changed
              movement_direction_changed = movement_state_data.data->movement_direction[0] != last_movement_state_.movement_direction[0] || 
                                          movement_state_data.data->movement_direction[1] != last_movement_state_.movement_direction[1] || 
                                          movement_state_data.data->movement_direction[2] != last_movement_state_.movement_direction[2];
              // bool of checking if the last movement value is under the static motion mode
              under_static_motion_mode = is_static_motion_mode(static_cast<LocomotionMode>(movement_state_data.data->locomotion_mode));
            }
            bool is_running = movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::RUN);
            bool is_boxing = movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::LEFT_PUNCH) ||
                             movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::RIGHT_PUNCH) ||
                             movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::RANDOM_PUNCH) ||
                             movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::LEFT_HOOK) ||
                             movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::RIGHT_HOOK);
            bool is_crawling = movement_state_data.data->locomotion_mode == static_cast<int>(LocomotionMode::CRAWLING);
            // increment replan interval counter
            replan_interval_counter_ += planner_dt_;
            // check if need to replan
            if(is_running) {
              if(replan_interval_counter_ >= replan_interval_running_) {
                // reset replan interval counter
                replan_interval_counter_ = 0.0f;
                // set need to replan to true
                time_to_replan = true;
              }
            } else if(is_crawling) {
              if(replan_interval_counter_ >= replan_interval_crawling_) {
                // reset replan interval counter
                replan_interval_counter_ = 0.0f;
                // set need to replan to true
                time_to_replan = true;
              }
            } else if(is_boxing) {
              if(replan_interval_counter_ >= replan_interval_boxing_) {
                // reset replan interval counter
                replan_interval_counter_ = 0.0f;
                // set need to replan to true
                time_to_replan = true;
              }
            } else {
              if(replan_interval_counter_ >= replan_interval_) {
                // reset replan interval counter
                replan_interval_counter_ = 0.0f;
                // set need to replan to true
                time_to_replan = true;
              }
            }
            
            if (movement_mode_changed || facing_direction_changed || height_changed) {
              need_replan = true;
            } else if (!under_static_motion_mode && (movement_speed_changed || movement_direction_changed || (time_to_replan && movement_state_data.data->movement_speed != 0))) {
              need_replan = true;
            }

            need_replan = planner_->FilterReplanRequest(need_replan,
                movement_mode_changed || movement_speed_changed || height_changed);
            if (!need_replan) {
              // no need to replan, return
              return;
            }

            auto gather_input_start_time = std::chrono::steady_clock::now(); 
            
            int current_mode = static_cast<int>(LocomotionMode::IDLE);
            std::array<float, 3> movement_direction = {0.0f, 0.0f, 0.0f};
            std::array<float, 3> facing_direction = {1.0f, 0.0f, 0.0f};  // Default forward
            float movement_speed = -1.0f;
            float target_height = -1.0f;
            
            if (movement_state_data.data) {
              current_mode = movement_state_data.data->locomotion_mode;
              movement_direction[0] = movement_state_data.data->movement_direction[0];
              movement_direction[1] = movement_state_data.data->movement_direction[1]; 
              movement_direction[2] = movement_state_data.data->movement_direction[2];
              facing_direction[0] = movement_state_data.data->facing_direction[0];
              facing_direction[1] = movement_state_data.data->facing_direction[1];
              facing_direction[2] = movement_state_data.data->facing_direction[2];
              movement_speed = movement_state_data.data->movement_speed;
              target_height = movement_state_data.data->height;

              // Update last movement state for next iteration comparison (update here to avoid missing the update)
              last_movement_state_.locomotion_mode = movement_state_data.data->locomotion_mode;
              last_movement_state_.movement_direction = movement_state_data.data->movement_direction;
              last_movement_state_.facing_direction = movement_state_data.data->facing_direction;
              last_movement_state_.movement_speed = movement_state_data.data->movement_speed;
              last_movement_state_.height = movement_state_data.data->height;
            }
            
            try {
              std::shared_ptr<const MotionSequence> context;
              int context_frame;
              {
                std::lock_guard<std::mutex> lock(current_motion_mutex_);
                context = std::make_shared<MotionSequence>(*planner_motion_);
                context_frame = current_frame_;
              }
              // Inference reads a snapshot while the control loop advances the trajectory.

              // gotta make sure planner_motion actually has data...
              if(!planner_->UpdatePlanning(
                context_frame,
                context,
                current_mode,
                movement_speed,
                target_height,
                movement_direction,
                facing_direction
              )) {
                throw std::runtime_error("Error when updating planner");
              }
              
            } catch (const std::exception& e) {
              std::cout << "✗ Error during planning update: " << e.what() << std::endl;
              if (managed_control_) operator_state.stop = true;
              std::cout << "Disabling planner to prevent further errors..." << std::endl;
              planner_->planner_state_.enabled = false;
              planner_->planner_state_.initialized = false;
              { std::lock_guard<std::mutex> lock(current_motion_mutex_); planner_motion_->timesteps = 0; }
              // reset operator state and current motion and frame
              {
                std::lock_guard<std::mutex> lock(current_motion_mutex_);
                operator_state.play = false;
                current_frame_ = 0;
                current_motion_ = motion_reader_.GetMotionShared(motion_reader_.current_motion_index_);
              }
              // Finalize recording if planning update failed
              if (planner_motion_recorder_.IsActive()) {
                planner_motion_recorder_.Finalize();
              }
              
              return;
            }
          }
        }
      } else if (planner_ && !planner_->planner_state_.enabled) {
        // since the planner is disabled, we make sure to reset initialized and timesteps
        planner_->planner_state_.initialized = false;
        
        // Finalize planner motion recording when planner is disabled
        if (planner_motion_recorder_.IsActive()) {
          planner_motion_recorder_.Finalize();
        }
        
        return;
      }
    }

    /**
     * @brief Control thread body (50 Hz) — the main real-time control loop.
     *
     * State machine:
     *  - INIT: ramps the robot to the default standing pose (InitControl).
     *  - WAIT_FOR_CONTROL: idle, waiting for operator "start" signal.
     *  - CONTROL: each tick performs the full pipeline:
     *    1. GatherRobotStateToLogger — read IMU + joints, log to StateLogger.
     *    2. GatherInputInterfaceData — snapshot VR / hand / token data.
     *    3. GatherObservations — fill the policy observation vector.
     *    4. LogPostState — append encoder token to the latest log entry.
     *    5. CreatePolicyCommand — run TensorRT policy, produce MotorCommand.
     *    6. Update Dex3 hands (max-close ratio + joint targets).
     *    7. Publish state to all output interfaces (ZMQ / ROS2).
     *    8. Handle motion recording (streamed + planner).
     *    9. CurrentFrameAdvancement — advance playback cursor, blend planner.
     *    10. Periodic timing log every 50 ticks (~1 s).
     */
    void Control() {
      if (!takeover_confirmed_.load() || operator_state.stop.load() || motor_safety::ShutdownRequested()) return;
      feedback_diagnostics_snapshot_.BeginTick(++feedback_control_tick_,
          policy_engine_ && policy_engine_->HasFeedbackDiagnostics(),feedback_deployment_session_id_);
      // Invalid/legacy/stopped ticks must never expose the preceding command.
      feedback_diagnostics_buffer_.SetData(feedback_diagnostics_snapshot_);
      if (operator_state.stop) { return; }

      static ProgramState last_state = ProgramState::INIT;
      if (last_state != program_state_) {
        LOG(INFO) << "[DEBUG-STATE] ► State transition: "
                  << static_cast<int>(last_state) << " → " << static_cast<int>(program_state_.load());
        last_state = program_state_;
      }

      switch (program_state_) {
        case ProgramState::INIT:
          PublishControlPhase(0);
          LOG(INFO) << "[DEBUG-STATE] In INIT state, trying to initialize control...";
          if (!InitControl()) {
            std::cout << "LowState is not available, waiting for robot to be ready" << std::endl;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
          }
          // Re-publish robot_config so late-joining subscribers can receive it
          // before the policy is activated (ZMQ PUB has no persistence).
          for (auto& oi : output_interfaces_) { if (oi) oi->publish_config(); }
          break;

        case ProgramState::WAIT_FOR_CONTROL:
          static int wait_count = 0;
          if (wait_count % 50 == 0) {  // Log every ~1 second
            LOG(INFO) << "[DEBUG-STATE] In WAIT_FOR_CONTROL state, waiting for operator_state.start. Count=" << wait_count;
          }
          wait_count++;

          if (!CheckSafety()) {
            std::cout << "[ERROR] Safety check failed, cannot start control." << std::endl;
            LOG(ERROR) << "[DEBUG-STATE] Safety check failed in WAIT_FOR_CONTROL";
            operator_state.stop = true;
            break;
          }

          // WAIT is an active standing hold, so renew the checked command every
          // control tick. A stalled WAIT/Control thread still expires at the writer.
          if (const auto standing = motor_command_buffer_.GetDataWithTime().data) {
            motor_command_buffer_.SetData(*standing);
          } else {
            operator_state.stop = true;
            break;
          }

          // Re-publish robot_config so late-joining subscribers can receive it
          // before the policy is activated (ZMQ PUB has no persistence).
          for (auto& oi : output_interfaces_) { if (oi) oi->publish_config(); }
          if (managed_control_ && sparse_reference_frame_ == SparseReferenceFrame::kGlobal) {
            std::array<double, 3> root_position{};
            const bool root_fresh = GetFreshSparseRootPosition(root_position);
            if (managed_root_reset_pending_ && input_interface_->ConsumeSparseHumanExitHoldRequest())
              managed_root_reset_pending_ = false;
            if (!root_fresh) {
              RevokeManagedStart();
            } else if (!managed_root_reset_pending_) {
              operator_state.start_permitted = true;
            }
          }
          // Announce READY only after root readiness; INIT previously exposed an immediately stale START ticket.
          PublishControlPhase(!managed_control_ || operator_state.start_permitted.load() ? 1 : 0);
          if (operator_state.start && (!managed_control_ || operator_state.start_permitted.load())) {
            std::array<double, 3> sparse_root_position{};
            double sparse_root_age_ms = -1.0;
            if (!GetFreshSparseRootPosition(
                    sparse_root_position, &sparse_root_age_ms)) {
              if (managed_control_) RevokeManagedStart();
              if (wait_count % 50 == 0) {
                std::cout << "[Sparse Human Global] Waiting for fresh root localization on '"
                          << sparse_root_topic_ << "' before entering CONTROL (age="
                          << sparse_root_age_ms << "ms, limit="
                          << SPARSE_ROOT_LATE_THRESHOLD.count() << "ms)" << std::endl;
              }
              break;
            }
            if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal) {
              ClearSparseGlobalInputHold();
              sparse_last_valid_root_position_w_ = sparse_root_position;
            }
            // Warn if starting control in token mode without tokens, but allow it
            if (initial_encoder_mode_ == -1 && !first_token_received_) {
              static int warn_count = 0;
              if (warn_count % 50 == 0) {  // Warn every ~1 second
                std::cout << "⚠⚠⚠ [Token Safety] WARNING: Starting control before tokens arrive! "
                          << "Robot will use zero tokens until tokens start streaming." << std::endl;
              }
              warn_count++;
            }
            std::cout << "[Control] DEBUG: operator_state.start=true, transitioning to CONTROL state" << std::endl;
            LOG(INFO) << "[DEBUG-STATE] ✓ operator_state.start=true, transitioning to CONTROL state";
            // INIT may have changed both pose and heading since the previous
            // engagement. Never resume a startup/exit hold captured before it.
            sparse_startup_hold_.Reset();
            sparse_exit_hold_window_.reset();
            sparse_exit_hold_pending_ = false;
            sparse_exit_hold_active_ = false;
            sparse_timing_hold_active_ = false;
            sparse_exit_hold_blend_from_.reset();
            sparse_exit_hold_blend_idx_ = -1;
            sparse_last_v6_world_window_.reset();
            reinitialize_heading_ = true;
            program_state_ = ProgramState::CONTROL;
            PublishControlPhase(2);
          }
          break;

        case ProgramState::CONTROL: {
          static int control_loop_count = 0;
          if (control_loop_count % 50 == 0) {  // Log every ~1 second
            LOG(INFO) << "[DEBUG-STATE] ✓ In CONTROL state, running policy control loop. Loop count=" << control_loop_count;
          }
          control_loop_count++;

          std::array<double, 3> sparse_root_position{};
          double sparse_root_age_ms = -1.0;
          std::uint64_t sparse_root_generation = 0;
          const bool sparse_root_fresh = GetFreshSparseRootPosition(
              sparse_root_position, &sparse_root_age_ms, &sparse_root_generation);
          if (sparse_reference_frame_ == SparseReferenceFrame::kGlobal) {
            if (!sparse_root_recovery_gate_.IsHolding()) {
              if (sparse_root_fresh) {
                sparse_last_valid_root_position_w_ = sparse_root_position;
              } else {
                EnterSparseGlobalInputHold(sparse_root_age_ms);
              }
            } else if ((!managed_control_ || !managed_root_reset_pending_) &&
                       sparse_root_recovery_gate_.Observe(
                           sparse_root_fresh, sparse_root_generation)) {
              ClearSparseGlobalInputHold();
              sparse_last_valid_root_position_w_ = sparse_root_position;
              ResetSparseGlobalSession();
              reinitialize_heading_ = true;
              std::cout << "[Sparse Human Global] Received 5 distinct fresh root samples; "
                        << (managed_control_
                            ? "root is ready; managed input remains cancelled until a new START"
                            : "root is ready; a body timeout still requires manual re-enable")
                        << std::endl;
            }
            if (managed_control_) {
              if (sparse_root_fresh && !sparse_root_recovery_gate_.IsHolding() &&
                  !managed_root_reset_pending_) {
                operator_state.start_permitted = true;
              } else {
                RevokeManagedStart();
              }
            }
          }

          if (operator_state.pause.exchange(false)) {
            operator_state.start = false;
            time_ = 0.0;
            program_state_ = ProgramState::INIT;
            PublishControlPhase(0);
            std::cout << "[Control] PAUSED — ramping back to standing pose. Press 's' to resume." << std::endl;
            LOG(INFO) << "[DEBUG-STATE] Pause requested, transitioning CONTROL → INIT";
            break;
          }

          if (!CheckSafety()) {
            std::cout << "[ERROR] Safety check failed, stopping control." << std::endl;
            LOG(ERROR) << "[DEBUG-STATE] Safety check failed in CONTROL state";
            operator_state.stop = true;
            break;
          }

          // NEW: Get data with timestamps for loop timing analysis
          auto obs_start_time = std::chrono::steady_clock::now();
          encoder_inference_us_ = decoder_inference_us_ = -1.0;
          // Increment independent logging counter every control iteration
          logging_counter_++;

          if (!GatherRobotStateToLogger()) {
            std::cout << "✗ Error: Failed to gather robot state to logger in the middle of the control loop!" << std::endl;
            operator_state.stop = true;
            std::cout << "Stopping control system." << std::endl;
            return;
          }

          // Handle temperature report request (F key)
          if (report_temperature_) {
            report_temperature_ = false;
            const auto ls = used_low_state_data_.data;
            if (ls) {
              static const char* joint_names[] = {
                "Left Hip Pitch", "Left Hip Roll", "Left Hip Yaw", "Left Knee",
                "Left Ankle Pitch", "Left Ankle Roll", "Right Hip Pitch", "Right Hip Roll",
                "Right Hip Yaw", "Right Knee", "Right Ankle Pitch", "Right Ankle Roll",
                "Waist Yaw", "Waist Roll", "Waist Pitch",
                "Left Shoulder Pitch", "Left Shoulder Roll", "Left Shoulder Yaw", "Left Elbow",
                "Left Wrist Roll", "Left Wrist Pitch", "Left Wrist Yaw",
                "Right Shoulder Pitch", "Right Shoulder Roll", "Right Shoulder Yaw", "Right Elbow",
                "Right Wrist Roll", "Right Wrist Pitch", "Right Wrist Yaw",
              };

              // Print full report to console with joint names
              std::cout << "\n[Temperature Report] Motor temperatures (winding / driver):" << std::endl;
              std::array<std::pair<int16_t, int>, G1_NUM_MOTOR> max_temps;
              for (int i = 0; i < G1_NUM_MOTOR; ++i) {
                auto temp = ls->motor_state()[i].temperature();
                std::cout << "  " << std::setw(2) << i << " " << std::setw(22) << std::left
                          << joint_names[i] << std::right << ": "
                          << std::setw(4) << temp[0] << " / " << std::setw(4) << temp[1] << std::endl;
                max_temps[i] = {std::max(temp[0], temp[1]), i};
              }
              std::cout << std::endl;

              // TTS: top 3 hottest motors
              std::sort(max_temps.begin(), max_temps.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
              std::string tts = "Hottest motors: ";
              for (int k = 0; k < 3 && k < G1_NUM_MOTOR; ++k) {
                auto [temp_val, idx] = max_temps[k];
                if (k > 0) tts += ", ";
                tts += std::string(joint_names[idx]) + " " + std::to_string(temp_val);
              }
              pending_tts_ = tts;
            }
          }

          if (!GatherInputInterfaceData()) {
            LOG(ERROR) << "[Control] GatherInputInterfaceData failed";
            return;
          }

          VLOG(2) << "[Control] Input interface data gathered, proceeding to observation collection";


          // Lock mutex for observation gathering and output sending to ensure consistency
          // This ensures all observations use the same snapshot of current_motion_ and current_frame_
          int current_frame_copy;
          int current_encoder_mode_copy;
          bool current_play_copy;
          std::shared_ptr<const MotionSequence> current_motion_copy = nullptr;
          {
            std::lock_guard<std::mutex> lock(current_motion_mutex_);
            current_frame_copy = current_frame_;
            current_motion_copy = current_motion_;
            current_encoder_mode_copy = current_motion_copy->GetEncodeMode();
            current_play_copy = operator_state.play;

            VLOG(3) << "[Control] Motion state locked - frame: " << current_frame_copy
                    << ", encoder_mode: " << current_encoder_mode_copy
                    << ", play: " << current_play_copy;

            // reset saved frame for observation window before gathering observations so that we can get the latest value
            saved_frame_for_observation_window_ = 0;

            // Update heading state (handles reinitialize_heading_ and frame-0 init)
            // Must run before any orientation observation functions
            UpdateHeadingState();

            // Gather all observations using modular functions
            // This may update token_state_data_ with encoder output (if encoder is used)
            VLOG(2) << "[Control] Gathering observations";
            if (!GatherObservations()) {
              LOG(ERROR) << "[Control] Failed to gather observations";
              std::cout << "✗ Error: Failed to gather observations in the middle of the control loop!" << std::endl;
              std::cout << "Stopping control system." << std::endl;
              operator_state.stop = true;
              return;
            }
          } // Release lock after all observation-dependent operations

          VLOG(2) << "[Control] Observations gathered successfully";

          // Log post-state data (token state) to the most recent state logger entry
          // This must be called after GatherObservations() which populates token_state_data_
          if (state_logger_) {
            std::string motion_name = current_motion_copy ? current_motion_copy->name : "";
            if (!state_logger_->LogPostState(std::span(token_state_data_), current_encoder_mode_copy, motion_name, current_play_copy)) {
              LOG(WARNING) << "[Control] Failed to log token state to state logger";
              std::cerr << "[WARNING] Failed to log token state to state logger" << std::endl;
            } else {
              VLOG(3) << "[Control] Token state logged - encoder_mode: " << current_encoder_mode_copy
                      << ", motion: " << motion_name;
            }
          }

          auto obs_end_time = std::chrono::steady_clock::now();

          VLOG(2) << "[Control] Creating policy command";
          if (!CreatePolicyCommand()) {
            LOG(ERROR) << "[Control] Failed to create policy command";
            std::cout << "✗ Error: Failed to create policy command in the middle of the control loop!" << std::endl;
            std::cout << "Stopping control system." << std::endl;
            operator_state.stop = true;
            return;
          }
          const auto feedback_policy_end_time = std::chrono::steady_clock::now();
          const auto feedback_snapshot_tick = debug_snapshot_ticks_written_;
          WriteDebugSnapshot();
          auto motor_command_end_time = std::chrono::steady_clock::now();
          if (feedback_deployment_ && debug_snapshot_enabled_ &&
              debug_snapshot_ticks_written_ > feedback_snapshot_tick) {
            const auto us = [](auto delta) {
              return std::chrono::duration_cast<std::chrono::microseconds>(delta).count();
            };
            debug_feedback_timing_file_ << feedback_snapshot_tick << ','
                << std::chrono::duration_cast<std::chrono::nanoseconds>(obs_start_time.time_since_epoch()).count() << ','
                << us(obs_end_time - obs_start_time) << ','
                << us(feedback_policy_end_time - obs_end_time) << ','
                << us(feedback_policy_end_time - obs_start_time) << ','
                << us(motor_command_end_time - feedback_policy_end_time) << ','
                << (debug_feedback_previous_tick_.has_value()
                      ? us(obs_start_time - *debug_feedback_previous_tick_) : 0) << '\n';
            debug_feedback_timing_file_.flush();
            debug_feedback_previous_tick_ = obs_start_time;
          }

          VLOG(3) << "[Control] Timing - Obs: "
                  << std::chrono::duration_cast<std::chrono::microseconds>(obs_end_time - obs_start_time).count()
                  << "us, Policy: "
                  << std::chrono::duration_cast<std::chrono::microseconds>(motor_command_end_time - obs_end_time).count()
                  << "us";

          // Update Dex3 hands max close ratio from keyboard-controlled value (X/C keys)
          dex3_hands_.SetMaxCloseRatio(input_interface_->GetMaxCloseRatio());
          
          // set hand poses (use buffered data for consistency)
          if (hands_enabled_) dex3_hands_.setAllJointsCommand(true, left_hand_joint_buffer_);
          if (hands_enabled_) dex3_hands_.setAllJointsCommand(false, right_hand_joint_buffer_);
          
          // Update last hand actions for logging (use buffered data)
          for (int i = 0; i < 7; ++i) {
            last_left_hand_action[i] = left_hand_joint_buffer_[i];
            last_right_hand_action[i] = right_hand_joint_buffer_[i];
          }
          
          auto hand_joint_end_time = std::chrono::steady_clock::now();

          // Publish output data (state logger data, robot config, command/motion data) to all output interfaces
          for (auto& output_interface : output_interfaces_) {
            if (output_interface) {
              output_interface->publish(
                vr_3point_position_buffer_, vr_3point_orientation_buffer_, vr_3point_compliance_buffer_,
                left_hand_joint_buffer_, right_hand_joint_buffer_, init_ref_data_root_rot_array_,
                heading_state_buffer_, current_motion_copy, current_frame_copy
              );
            }
          }

          // Handle recording of streamed motion (if enabled)
          if (enable_motion_recording_) {
            if (current_motion_copy && current_motion_copy->name == "streamed") {
              // Start recording session when streamed starts at frame 0
              if (current_frame_copy == 0 && !zmq_motion_recorder_.IsActive()) {
                zmq_motion_recorder_.StartSession("streamed");
              }
              
              // Write current frame if recording is active
              if (zmq_motion_recorder_.IsActive() && operator_state.play) {
                zmq_motion_recorder_.WriteFrame(current_motion_copy, current_frame_copy);
              }
            } else {
              // Finalize recording when switching away from streamed
              if (zmq_motion_recorder_.IsActive()) {
                zmq_motion_recorder_.Finalize();
              }
            }
            
            // Handle recording of planner_motion (closed-loop result)
            if (current_motion_copy && current_motion_copy == planner_motion_) {
              // Write current frame if recording is active
              if (planner_motion_recorder_.IsActive() && operator_state.play) {
                planner_motion_recorder_.WriteFrame(current_motion_copy, current_frame_copy);
              }
            }
          }

          // Write target motion to file
          if (target_motion_file_) {
            (*target_motion_file_) << current_motion_copy->BodyPositions(current_frame_copy)[0][0] << ",";
            (*target_motion_file_) << current_motion_copy->BodyPositions(current_frame_copy)[0][1] << ",";
            (*target_motion_file_) << current_motion_copy->BodyPositions(current_frame_copy)[0][2] << ",";

            (*target_motion_file_) << current_motion_copy->BodyQuaternions(current_frame_copy)[0][0] << ",";
            (*target_motion_file_) << current_motion_copy->BodyQuaternions(current_frame_copy)[0][1] << ",";
            (*target_motion_file_) << current_motion_copy->BodyQuaternions(current_frame_copy)[0][2] << ",";
            (*target_motion_file_) << current_motion_copy->BodyQuaternions(current_frame_copy)[0][3] << ",";

            for(int i = 0; i < 29; i++) {
              (*target_motion_file_) << current_motion_copy->JointPositions(current_frame_copy)[isaaclab_to_mujoco[i]] << ",";
            }

            (*target_motion_file_) << std::endl;
          }

          if(policy_input_file_)
          {
            // dump neural network inputs to a log file:
            for(auto d : obs_buffer_)
            {
              (*policy_input_file_) << d << ",";
            }
            (*policy_input_file_) << std::endl;
          }

          if (!CurrentFrameAdvancement()) {
            std::cout << "✗ Error: Failed to advance current frame in the middle of the control loop!" << std::endl;
            std::cout << "Stopping control system." << std::endl;
            operator_state.stop = true;
            return;
          }
          if (!operator_state.stop.load()) operator_state.policy_tick.fetch_add(1);

          if (logging_counter_ % 50 == 0) {
            auto control_loop_end_time = std::chrono::steady_clock::now();
            auto obs_duration = std::chrono::duration_cast<std::chrono::microseconds>(obs_end_time - obs_start_time);
            auto policy_duration = std::chrono::duration_cast<std::chrono::microseconds>(motor_command_end_time - obs_end_time);
            auto motor_command_duration = std::chrono::duration_cast<std::chrono::microseconds>(motor_command_end_time - obs_start_time);
            auto post_hand_joint_duration = std::chrono::duration_cast<std::chrono::microseconds>(control_loop_end_time - hand_joint_end_time);
            
            std::cout << "Loop timing - LowState age: " << used_low_state_data_.GetAgeMs() << "ms"
                      << ", Streaming data mean delay: " << streaming_data_delay_rolling_stats_.mean() << "ms"
                      << ", Streaming data std delay: " << streaming_data_delay_rolling_stats_.stddev() << "ms"
                      << ", IMU age: " << used_imu_torso_data_.GetAgeMs() << "ms"
                      << ", Obs: " << obs_duration.count() << "us"
                      << ", Policy: " << policy_duration.count() << "us"
                      // Synchronized API wall time includes H2D, GPU, D2H; -1 means no local call this tick.
                      << ", Encoder inference: " << encoder_inference_us_ << "us"
                      << ", Decoder inference: " << decoder_inference_us_ << "us"
                      << ", Obs 2 Motor Command: " << motor_command_duration.count() << "us"
                      << ", Post processing: " << post_hand_joint_duration.count() << "us";
            
            // Add planner timing if planner is enabled and initialized
            if (planner_ && planner_->planner_state_.enabled && planner_->planner_state_.initialized) {
              std::cout << ", Planner - Gather Input: " << planner_->last_timing_.gather_input_duration.count() << "us"
                        << ", Model: " << planner_->last_timing_.model_duration.count() << "us"
                        << ", Convert50Hz: " << planner_->last_timing_.extract_duration.count() << "us"
                        << ", Total: " << planner_->last_timing_.total_duration.count() << "us";
            }
            
            // Only print compliance levels if the policy observes them
            if (has_vr_3point_compliance_obs_) {
              std::cout << " | Compliance [L,R,H]: [" 
                        << vr_3point_compliance_buffer_[0] << ", "
                        << vr_3point_compliance_buffer_[1] << ", "
                        << vr_3point_compliance_buffer_[2] << "]";
            }
            
            // Print hand max close ratio (keyboard-controlled via X/C keys)
            std::cout << " | HandCloseRatio: " << dex3_hands_.GetMaxCloseRatio();
            
            std::cout << std::endl;
          }
          break;
        }
      }
    }
};

/**
 * @brief Entry point: parse CLI arguments and run the G1 deployment application.
 *
 * Required positional arguments:
 *   1. network_interface – DDS network interface (e.g. "eth0")
 *   2. policy_file       – Path to the ONNX policy model
 *   3. motion_data_path  – Directory of pre-loaded reference motions
 *
 * All other arguments are optional flags (see --help for full list).
 * The main loop sleeps until the operator issues a stop signal or ROS2 shuts down.
 */
int main(int argc, char const* argv[]) {
  try {
    const int version = ValidateTensorRTRuntime();
    if (std::string(OrtGetApiBase()->GetVersionString()) != "1.16.3")
      throw std::runtime_error("C++ ONNX Runtime must be 1.16.3");
    if (argc == 2 && std::string(argv[1]) == "--runtime-versions") {
      std::cout << "{\"tensorrt_compile_version\":" << NV_TENSORRT_VERSION
                << ",\"tensorrt_runtime_version\":" << version
                << ",\"onnxruntime\":\"" << OrtGetApiBase()->GetVersionString() << "\"}" << std::endl;
      return std::string(OrtGetApiBase()->GetVersionString()) == "1.16.3" ? 0 : 1;
    }
    std::cout << "[TensorRT] compiled=" << NV_TENSORRT_VERSION << " loaded=" << version << std::endl;
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
  const char* configured_log_dir = std::getenv("G1_DEPLOY_LOG_DIR");
  const std::filesystem::path log_dir =
      configured_log_dir != nullptr && configured_log_dir[0] != '\0'
          ? std::filesystem::path(configured_log_dir)
          : std::filesystem::path(deployment_runtime::kLegacyLogDirectory);
  std::error_code log_dir_error;
  std::filesystem::create_directories(log_dir, log_dir_error);
  const bool file_logging_available = !log_dir_error;
  if (!file_logging_available) {
    std::cerr << "Failed to create log directory '" << log_dir.string()
              << "': " << log_dir_error.message()
              << "; logging to stderr only" << std::endl;
  }

  if (file_logging_available) {
    FLAGS_log_dir = log_dir.string();
  }
  FLAGS_logtostderr = !file_logging_available;
  FLAGS_alsologtostderr = true;       // Also log to stderr for console output
  FLAGS_colorlogtostderr = true;      // Colored stderr output
  FLAGS_minloglevel = google::INFO;   // Minimum log level

  google::InitGoogleLogging(argv[0]);
  LOG(INFO) << "[START] Logging to: "
            << (file_logging_available ? log_dir.string() : "stderr");

  std::cout << "[DEBUG] Program starting..." << std::endl;
  if (argc < 4) {
    std::cout << "Usage: " << argv[0] << " <network_interface> <policy_file> <motion_data_path> [OPTIONS]"
              << std::endl;
    std::cout << "  network_interface: network interface for DDS communication" << std::endl;
    std::cout << "  policy_file: path to ONNX policy file" << std::endl;
    std::cout << "  motion_data_path: path to motion data directory (e.g., reference/bones_072925_test/)" << std::endl;
    std::cout << "\nOptions:" << std::endl;
    std::cout << "  --controller-mode <teleop|planner|offline|hybrid>: managed input mode; offline source is supervised by scripts/teleop.py" << std::endl;
    std::cout << "  --planner-backend <motionbricks-tensorrt|motionbricks-onnxruntime>" << std::endl;
    std::cout << "  --planner-file <path>: specify a non-empty planner file (omit to disable planner)" << std::endl;
    std::cout << "  --input-type <keyboard|gamepad|gamepad_manager|manager|zmq|zmq_manager";
#if HAS_ROS2
    std::cout << "|ros2";
#endif
    std::cout << ">: input interface type (default: keyboard)" << std::endl;
    std::cout << "  --output-type <zmq|all";
#if HAS_ROS2
    std::cout << "|ros2";
#endif
    std::cout << ">: output interface type (default: zmq, 'all' creates all available)" << std::endl;
    std::cout << "  --target-motion-logfile <path>: write target motion to a csv file if provided" << std::endl;
    std::cout << "  --planner-motion-logfile <path>: write planner motion to a csv file if provided" << std::endl;
    std::cout << "  --policy-input-logfile <path>: write policy input tensors to a csv file if provided" << std::endl;
    std::cout << "  --disable-crc-check: disable packet CRC validation only" << std::endl;
    std::cout << "  --simulation: enable simulation behavior (verified loopback interface only)" << std::endl;
    std::cout << "  --simulation-backend <mujoco|isaacsim>: DDS producer identity (requires --simulation; default: mujoco)" << std::endl;
    std::cout << "  --allow-non-realtime: use normal scheduling (requires --simulation)" << std::endl;
    std::cout << "  --obs-config <path>: specify observation configuration YAML file" << std::endl;
    std::cout << "  --error-source <reference|reconstructed>: feedback-v1 decoder source (overrides YAML; unsupported for legacy models)" << std::endl;
    std::cout << "  --feedback-encoder-backend <tensorrt|canonical>: feedback encoder implementation (overrides YAML; existing feedback default: canonical)" << std::endl;
    std::cout << "  --feedback-decoder-recipe <feedback_debug178_batch1_opt1_r1|feedback_diagnostics_batch1_opt1_r1|feedback_diagnostics_opt0_r1>: diagnostic decoder recipe (default: v5; other recipes require separate matching acceptance)" << std::endl;
    std::cout << "  --prebuild-only: validate feedback bundle and cache FP32 TensorRT engines; no DDS or control threads" << std::endl;
    std::cout << "  --encoder-file <path>: specify encoder ONNX file (optional)" << std::endl;
    std::cout << "  --planner-precision <16|32>: specify precision to run the planner model at (default: 16)" << std::endl;
    std::cout << "  --policy-precision <16|32>: specify precision to run the policy model at (default: 32)" << std::endl;
    std::cout << "  --zmq-host <host>: ZMQ server host (default: localhost)" << std::endl;
    std::cout << "  --zmq-port <port>: ZMQ server port (default: 5556)" << std::endl;
    std::cout << "  --zmq-topic <topic>: ZMQ topic/prefix (default: pose)" << std::endl;
    std::cout << "  --zmq-conflate: enable ZMQ CONFLATE (default: disabled)" << std::endl;
    std::cout << "  --zmq-verbose: enable ZMQ subscriber verbose logs" << std::endl;
    std::cout << "  --managed-control: native sparse operator lifecycle for teleop, planner or offline" << std::endl;
    std::cout << "  --control-bind <endpoint>: managed control REP bind (default tcp://127.0.0.1:5559)" << std::endl;
    std::cout << "  --zmq-max-gap-frames <n>: teleop playback latency cap in frames (default: 200 = ~4s @ 50Hz; lower to bound lag)" << std::endl;
    std::cout << "  --allow-protocol-switch: let the input publisher swap protocol version mid-session" << std::endl;
    std::cout << "                           (v4 motion tokens <-> v3 mocap pose) instead of force-disabling" << std::endl;
    std::cout << "                           ZMQ. Needed for DAgger human takeover. (default: OFF)" << std::endl;
    std::cout << "  --sparse-reference-frame <relocate|global>: sparse position frame (default: relocate = previous sparse sample; relocate_prev alias)" << std::endl;
    std::cout << "  --sparse-timing-mode legacy|buffered (default legacy); V5 only" << std::endl;
    std::cout << "  --sparse-buffer-ms <0..500> (default 40); --sparse-stale-ms <positive ms> (default 500); buffered V5 only" << std::endl;
    std::cout << "  --sparse-source-timeout-ms <nonnegative ms>: legacy V5 source timeout (default 500; 0 disables; no buffering)" << std::endl;
    std::cout << "  --sparse-root-topic <topic>: DDS robot-root topic for sparse global mode (default: rt/sparse_root_localization)" << std::endl;
    std::cout << "  --publish-sparse-diagnostics: append current sparse five-point transforms to g1_debug (default: OFF)" << std::endl;
    std::cout << "  --zmq-out-port <port>: ZMQ port for output (default: 5557)" << std::endl;
    std::cout << "  --zmq-out-topic <topic>: ZMQ topic/prefix for output (default: g1_debug)" << std::endl;
    std::cout << "  --logs-dir <path>: optional logs output base directory (default: logs/<timestamp>/)" << std::endl;
    std::cout << "  --enable-csv-logs: enable writing CSV logs (default: OFF)" << std::endl;
    std::cout << "  --debug-snapshot-dir <path>: simulation-only first-CONTROL-tick tensor dump (default: OFF)" << std::endl;
    std::cout << "  --debug-snapshot-ticks <n>: number of debug snapshot ticks (default: 20)" << std::endl;
    std::cout << "  --enable-motion-recording: enable motion recording for ZMQ/planner (default: OFF)" << std::endl;
    std::cout << "  --set-compliance <value>: set initial VR 3-point compliance (0.01=rigid, 0.5=compliant; default: [0.5, 0.5, 0.0])" << std::endl;
    std::cout << "                                 Can specify 1 value (both hands) or 3 values (left_wrist,right_wrist,head)" << std::endl;
    std::cout << "                                 Keyboard controls: g/h = left hand +/- 0.1, b/v = right hand +/- 0.1" << std::endl;
    std::cout << "  --max-close-ratio <value>: set initial hand max close ratio (0.2-1.0; default: 1.0 = full closure)" << std::endl;
    std::cout << "                             0.2 = limited (80% open), 1.0 = full closure allowed" << std::endl;
    std::cout << "                             Keyboard controls: x/c = +/- 0.1 (always available)" << std::endl;
    std::cout << "\nExamples:" << std::endl;
    std::cout << "  " << argv[0] << " enp5s0 policy/single_frame/model.onnx reference/bones_072925_test/ --planner-file policy/planner.onnx --obs-config policy/single_frame/observation_config.yaml --disable-crc-check" << std::endl;
    std::cout << "  " << argv[0] << " enp5s0 policy/token/model.onnx reference/bones_072925_test/ --obs-config policy/token/observation_config.yaml --encoder-file policy/token/encoder.onnx" << std::endl;
    std::cout << "  " << argv[0] << " enp5s0 policy/single_frame/model.onnx reference/bones_072925_test/ --input-type gamepad --planner-file policy/planner.onnx" << std::endl;
    std::cout << "  " << argv[0] << " enp5s0 policy/single_frame/model.onnx reference/bones_072925_test/ --input-type gamepad_manager --planner-file policy/planner.onnx --zmq-host localhost --zmq-port 5556" << std::endl;
    std::cout << "  " << argv[0] << " enp5s0 policy/single_frame/model.onnx reference/bones_072925_test/ --input-type zmq --zmq-host 192.168.1.2 --zmq-port 5556 --zmq-topic pose --zmq-conflate" << std::endl;
    std::cout << "  " << argv[0] << " enp5s0 policy/single_frame/model.onnx reference/bones_072925_test/ --input-type zmq_manager --planner-file policy/planner.onnx --zmq-host localhost --zmq-port 5556" << std::endl;
#if HAS_ROS2
    std::cout << "  " << argv[0] << " enp5s0 policy/single_frame/model.onnx reference/bones_072925_test/ --input-type ros2 --planner-file policy/planner.onnx" << std::endl;
#endif
    exit(0);
  }
  std::cout << "[DEBUG] Arguments validated..." << std::endl;
  std::string networkInterface = argv[1];
  std::string modelFile = argv[2];
  std::string motionDataPath = argv[3];
  std::string plannerFile = "";
  std::string controllerMode = "teleop", plannerBackend = "motionbricks-tensorrt";

  // Parse optional arguments
  bool disableCrcCheck = false;
  bool simulation = false;
  std::string simulationBackend;
  bool allowNonRealtime = false;
  bool managedControl = false;
  std::string controlBind = "tcp://127.0.0.1:5559";
  std::string obsConfigPath = "";
  std::string errorSourceOverride;
  std::string feedbackEncoderBackendOverride;
  std::string feedbackDecoderRecipeOverride;
  bool prebuildOnly = false;
  std::string encoderFile = "";
  std::string targetMotionLogfile = "";
  std::string plannerMotionLogfile = "";
  std::string policyInputLogfile = "";
  std::string recordInputFile = "";
  std::string playbackInputFile = "";
  std::string inputType = "keyboard"; // Default to keyboard
  std::string outputType = "zmq"; // Default to zmq
  bool plannerFp16 = false;
  bool policyFp16 = false;
  std::string logsDir = "";
  bool enableCsvLogs = false;
  std::string debugSnapshotDir = "";
  std::size_t debugSnapshotTicks = 20;
  std::string zmq_host = "localhost";
  int zmq_port = 5556;
  std::string zmq_topic = "pose";
  bool zmq_conflate = false;  // default off; enable with --zmq-conflate
  bool zmq_verbose = false;
  int zmq_max_gap_frames = 200;  // teleop latency cap (frames @ 50 Hz); lower to bound lag
  // DAgger: let the publisher on the input port swap between VLA motion tokens
  // (v4) and mocap SMPL pose (v3) mid-session. Off by default — without it a
  // protocol change is treated as upstream corruption and force-disables ZMQ.
  bool zmq_allow_protocol_switch = false;
  SparseReferenceFrame sparse_reference_frame = SparseReferenceFrame::kRelocate;
  SparseTimingOptions sparse_timing;
  std::string sparse_root_topic = "rt/sparse_root_localization";
  bool publish_sparse_diagnostics = false;
  bool enableMotionRecording = false;  // default off; enable with --enable-motion-recording
  int zmq_out_port = 5557;
  std::string zmq_out_topic = "g1_debug";
  std::array<double, 3> initial_compliance = {0.5, 0.5, 0.0}; // initial compliance is 0.5 for both hands (keyboard controllable)
  double initial_max_close_ratio = 1.0; // default allows full closure, use --max-close-ratio to limit
  for (int i = 4; i < argc; i++) {
    if (std::string(argv[i]) == "--disable-crc-check") {
      disableCrcCheck = true;
      std::cout << "[INFO] Packet CRC validation disabled (no scheduling/safety changes)" << std::endl;
    } else if (std::string(argv[i]) == "--simulation") {
      simulation = true;
    } else if (std::string(argv[i]) == "--simulation-backend") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --simulation-backend requires mujoco or isaacsim" << std::endl;
        return 1;
      }
      simulationBackend = argv[++i];
      if (simulationBackend != "mujoco" && simulationBackend != "isaacsim") {
        std::cerr << "Error: --simulation-backend requires mujoco or isaacsim" << std::endl;
        return 1;
      }
    } else if (std::string(argv[i]).rfind("--simulation-backend=", 0) == 0) {
      simulationBackend = std::string(argv[i]).substr(std::string("--simulation-backend=").size());
      if (simulationBackend != "mujoco" && simulationBackend != "isaacsim") {
        std::cerr << "Error: --simulation-backend requires mujoco or isaacsim" << std::endl;
        return 1;
      }
    } else if (std::string(argv[i]) == "--allow-non-realtime") {
      allowNonRealtime = true;
    } else if (std::string(argv[i]) == "--controller-mode" || std::string(argv[i]) == "--planner-backend") {
      const bool mode = std::string(argv[i]) == "--controller-mode";
      if (i+1 >= argc) throw std::invalid_argument("Missing controller/planner option value");
      (mode ? controllerMode : plannerBackend) = argv[++i];
    } else if (std::string(argv[i]) == "--managed-control") {
      managedControl = true;
    } else if (std::string(argv[i]) == "--control-bind") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --control-bind requires a ZMQ endpoint" << std::endl;
        return 1;
      }
      controlBind = argv[++i];
    } else if (std::string(argv[i]) == "--prebuild-only") {
      prebuildOnly = true;
    } else if (std::string(argv[i]) == "--error-source") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --error-source requires reference or reconstructed" << std::endl;
        exit(1);
      }
      errorSourceOverride = argv[++i];
      try { anchor::feedback::ParseErrorSource(errorSourceOverride); }
      catch (const std::exception& error) { std::cerr << "Error: " << error.what() << std::endl; exit(1); }
    } else if (std::string(argv[i]) == "--feedback-encoder-backend") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --feedback-encoder-backend requires tensorrt or canonical" << std::endl;
        exit(1);
      }
      feedbackEncoderBackendOverride = argv[++i];
      try { anchor::trt::ParseFeedbackEncoderBackend(feedbackEncoderBackendOverride); }
      catch (const std::exception& error) { std::cerr << "Error: " << error.what() << std::endl; exit(1); }
    } else if (std::string(argv[i]) == "--feedback-decoder-recipe") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --feedback-decoder-recipe requires a versioned feedback_diagnostics_opt0_r1/v5/v6 selector" << std::endl;
        exit(1);
      }
      feedbackDecoderRecipeOverride = argv[++i];
      try { anchor::trt::ParseDiagnosticDecoderRecipe(feedbackDecoderRecipeOverride); }
      catch (const std::exception& error) { std::cerr << "Error: " << error.what() << std::endl; exit(1); }
    } else if (std::string(argv[i]) == "--obs-config") {
      if (i + 1 < argc) {
        obsConfigPath = argv[i + 1];
        std::cout << "[INFO] Using observation config: " << obsConfigPath << std::endl;
        i++; // Skip the next argument since it's the config path
      } else {
        std::cerr << "Error: --obs-config requires a path argument" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--encoder-file") {
      if (i + 1 < argc) {
        encoderFile = argv[i + 1];
        std::cout << "[INFO] Using encoder file: " << encoderFile << std::endl;
        i++; // Skip the next argument since it's the encoder file path
      } else {
        std::cerr << "Error: --encoder-file requires a path argument" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--planner-file") {
      if (i + 1 >= argc || argv[i + 1][0] == '\0' ||
          std::strncmp(argv[i + 1], "--", 2) == 0) {
        std::cerr << "Error: --planner-file requires a non-empty path argument" << std::endl;
        exit(1);
      }
      plannerFile = argv[i + 1];
      std::cout << "[INFO] Using planner file: " << plannerFile << std::endl;
      i++; // Skip the next argument since it's the planner path
    } else if (std::string(argv[i]) == "--target-motion-logfile") {
      if (i + 1 < argc) {
        targetMotionLogfile = argv[i + 1];
        std::cout << "[INFO] Using target motion logfile: " << targetMotionLogfile << std::endl;
        i++; // Skip the next argument since it's the target motion logfile
      }
    } else if (std::string(argv[i]) == "--planner-motion-logfile") {
      if (i + 1 < argc) {
        plannerMotionLogfile = argv[i + 1];
        std::cout << "[INFO] Using planner motion logfile: " << plannerMotionLogfile << std::endl;
        i++; // Skip the next argument since it's the planner motion logfile
      }
    } else if (std::string(argv[i]) == "--policy-input-logfile") {
      if (i + 1 < argc) {
        policyInputLogfile = argv[i + 1];
        std::cout << "[INFO] Using policy input logfile: " << policyInputLogfile << std::endl;
        i++; // Skip the next argument since it's the policy input logfile
      }
    } else if (std::string(argv[i]) == "--input-type") {
      if (i + 1 < argc) {
        inputType = argv[i + 1];
        // Validate input type based on what's available
        bool valid_input = (inputType == "keyboard" || inputType == "gamepad" || inputType == "gamepad_manager" || inputType == "zmq" || inputType == "zmq_manager" || inputType == "manager");
#if HAS_ROS2
        valid_input = valid_input || (inputType == "ros2");
#endif
        if (!valid_input) {
          std::cerr << "Error: --input-type must be 'keyboard', 'gamepad', 'gamepad_manager', 'manager', 'zmq', or 'zmq_manager'";
#if HAS_ROS2
          std::cerr << ", or 'ros2'";
#endif
          std::cerr << std::endl;
          exit(1);
        }
        std::cout << "[INFO] Using input type: " << inputType << std::endl;
        i++; // Skip the next argument since it's the input type
      } else {
        std::cerr << "Error: --input-type requires a type argument (keyboard, gamepad, gamepad_manager, manager, zmq, zmq_manager";
#if HAS_ROS2
        std::cerr << ", or ros2";
#endif
        std::cerr << ")" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--output-type") {
      if (i + 1 < argc) {
        outputType = argv[i + 1];
        bool valid_output = (outputType == "zmq" || outputType == "all");
#if HAS_ROS2
        valid_output = valid_output || (outputType == "ros2");
#endif
        if (!valid_output) {
          std::cerr << "Error: --output-type must be 'zmq', 'all'";
#if HAS_ROS2
          std::cerr << ", or 'ros2'";
#endif
          std::cerr << std::endl;
          exit(1);
        }
        std::cout << "[INFO] Using output type: " << outputType << std::endl;
        i++; // Skip the next argument since it's the output type
      } else {
        std::cerr << "Error: --output-type requires a type argument (zmq, all";
#if HAS_ROS2
        std::cerr << ", or ros2";
#endif
        std::cerr << ")" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--zmq-out-port") {
      if (i + 1 < argc) { zmq_out_port = std::stoi(argv[i + 1]); i++; }
    } else if (std::string(argv[i]) == "--zmq-out-topic") {
      if (i + 1 < argc) { zmq_out_topic = argv[i + 1]; i++; }
    } else if (std::string(argv[i]) == "--record-input-file") {
      if (i + 1 < argc) {
        recordInputFile = argv[i + 1];
        std::cout << "[INFO] Recording input to logfile: " << recordInputFile << std::endl;
        i++; // Skip the next argument since it's the input logfile
      }
    } else if (std::string(argv[i]) == "--playback-input-file") {
      if (i + 1 < argc) {
        playbackInputFile = argv[i + 1];
        std::cout << "[INFO] Playing input from logfile: " << playbackInputFile << std::endl;
        i++; // Skip the next argument since it's the input logfile
      }
    } else if (std::string(argv[i]) == "--planner-precision") {
      if (i + 1 < argc) {
        if(argv[i+1] == std::string("16"))
        {
          plannerFp16 = true;
        }
        else if(argv[i+1] == std::string("32"))
        {
          plannerFp16 = false;
        }
        else{
          throw std::runtime_error("invalid --planner-precision (should be 16 or 32): " + std::string(argv[i+1]));
        }
        std::cout << "[INFO] Planner precision: " << argv[i+1] << std::endl;
        i++; // Skip the next argument since it's the input logfile
      }
    } else if (std::string(argv[i]) == "--policy-precision") {
      std::cerr << "--policy-precision" << std::endl;
      if (i + 1 < argc) {
        if(argv[i+1] == std::string("16"))
        {
          policyFp16 = true;
        }
        else if(argv[i+1] == std::string("32"))
        {
          policyFp16 = false;
        }
        else{
          throw std::runtime_error("invalid --policy-precision (should be 16 or 32): " + std::string(argv[i+1]));
        }
        std::cout << "[INFO] Policy precision: " << argv[i+1] << std::endl;
        i++; // Skip the next argument since it's the input logfile
      }
      else{
        std::cerr << "old and weak" << std::endl;
      }
    } else if (std::string(argv[i]) == "--enable-csv-logs") {
      enableCsvLogs = true;
      std::cout << "[INFO] CSV logging enabled" << std::endl;
    } else if (std::string(argv[i]) == "--logs-dir") {
      if (i + 1 < argc) {
        logsDir = argv[i + 1];
        std::cout << "[INFO] Using logs directory: " << logsDir << std::endl;
        i++; // Skip next arg (the path)
      } else {
        std::cerr << "Error: --logs-dir requires a path argument" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--debug-snapshot-dir") {
      if (i + 1 < argc && std::string(argv[i + 1]).empty() == false) {
        debugSnapshotDir = argv[++i];
        std::cout << "[INFO] Policy debug snapshot directory: "
                  << debugSnapshotDir << std::endl;
      } else {
        std::cerr << "Error: --debug-snapshot-dir requires a non-empty path"
                  << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--debug-snapshot-ticks") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --debug-snapshot-ticks requires a positive integer"
                  << std::endl;
        exit(1);
      }
      try {
        const long long parsed = std::stoll(argv[++i]);
        if (parsed <= 0) {
          throw std::out_of_range("non-positive tick count");
        }
        debugSnapshotTicks = static_cast<std::size_t>(parsed);
      } catch (...) {
        std::cerr << "Error: --debug-snapshot-ticks requires a positive integer"
                  << std::endl;
        exit(1);
      }
      std::cout << "[INFO] Policy debug snapshot tick limit: "
                << debugSnapshotTicks << std::endl;
    } else if (std::string(argv[i]) == "--zmq-host") {
      if (i + 1 < argc) { zmq_host = argv[i + 1]; i++; }
    } else if (std::string(argv[i]) == "--zmq-port") {
      if (i + 1 < argc) { zmq_port = std::stoi(argv[i + 1]); i++; }
    } else if (std::string(argv[i]) == "--zmq-topic") {
      if (i + 1 < argc) { zmq_topic = argv[i + 1]; i++; }
    } else if (std::string(argv[i]) == "--zmq-conflate") {
      zmq_conflate = true;
    } else if (std::string(argv[i]) == "--zmq-verbose") {
      zmq_verbose = true;
    } else if (std::string(argv[i]) == "--allow-protocol-switch") {
      zmq_allow_protocol_switch = true;
      std::cout << "[INFO] ZMQ protocol switching allowed (DAgger takeover)" << std::endl;
    } else if (std::string(argv[i]) == "--zmq-max-gap-frames") {
      if (i + 1 < argc) {
        try {
          zmq_max_gap_frames = std::stoi(argv[i + 1]);
          if (zmq_max_gap_frames <= 0) {
            std::cerr << "Error: --zmq-max-gap-frames must be a positive integer" << std::endl;
            exit(1);
          }
          std::cout << "[INFO] Teleop latency cap set to " << zmq_max_gap_frames
                    << " frames (~" << (zmq_max_gap_frames * 20) << " ms @ 50 Hz)" << std::endl;
        } catch (...) {
          std::cerr << "Error: Invalid --zmq-max-gap-frames value: " << argv[i + 1] << std::endl;
          exit(1);
        }
        i++;  // Skip the value argument
      } else {
        std::cerr << "Error: --zmq-max-gap-frames requires an integer argument" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--sparse-timing-mode") {
      if (i+1 >= argc) { std::cerr << "Missing sparse timing mode" << std::endl; return 1; }
      const std::string mode = argv[++i];
      if (mode != "legacy" && mode != "buffered") {
        std::cerr << "Sparse timing mode must be legacy or buffered" << std::endl; return 1;
      }
      sparse_timing.buffered = mode == "buffered";
    } else if (std::string(argv[i]) == "--sparse-buffer-ms" ||
               std::string(argv[i]) == "--sparse-stale-ms" ||
               std::string(argv[i]) == "--sparse-source-timeout-ms") {
      const bool buffer = std::string(argv[i]) == "--sparse-buffer-ms";
      const bool source_timeout = std::string(argv[i]) == "--sparse-source-timeout-ms";
      if (i+1 >= argc) { std::cerr << "Missing sparse timing milliseconds" << std::endl; return 1; }
      try {
        const std::string value = argv[++i];
        std::size_t used = 0;
        const double number = std::stod(value, &used);
        if (used != value.size()) throw std::invalid_argument("invalid milliseconds");
        if (buffer) sparse_timing.buffer_ms = number;
        else if (source_timeout) sparse_timing.source_timeout_ms = number;
        else sparse_timing.stale_ms = number;
        sparse_timing.Validate();
      } catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
    } else if (std::string(argv[i]) == "--sparse-reference-frame") {
      if (i + 1 >= argc) {
        std::cerr << "Error: --sparse-reference-frame requires relocate or global" << std::endl;
        exit(1);
      }
      const std::string value = argv[++i];
      if (value == "relocate" || value == "relocate_prev") {
        sparse_reference_frame = SparseReferenceFrame::kRelocate;
      } else if (value == "global") {
        sparse_reference_frame = SparseReferenceFrame::kGlobal;
      } else {
        std::cerr << "Error: --sparse-reference-frame must be 'relocate' or 'global', got '"
                  << value << "'" << std::endl;
        exit(1);
      }
      std::cout << "[INFO] Sparse reference frame: "
                << (sparse_reference_frame == SparseReferenceFrame::kGlobal ? "global" : "relocate (previous sparse sample)")
                << std::endl;
    } else if (std::string(argv[i]) == "--sparse-root-topic") {
      if (i + 1 >= argc || std::string(argv[i + 1]).empty()) {
        std::cerr << "Error: --sparse-root-topic requires a non-empty DDS topic" << std::endl;
        exit(1);
      }
      sparse_root_topic = argv[++i];
      std::cout << "[INFO] Sparse root localization topic: " << sparse_root_topic << std::endl;
    } else if (std::string(argv[i]) == "--publish-sparse-diagnostics") {
      publish_sparse_diagnostics = true;
      std::cout << "[INFO] Sparse diagnostics publication enabled" << std::endl;
    } else if (std::string(argv[i]) == "--enable-motion-recording") {
      enableMotionRecording = true;
      std::cout << "[INFO] Motion recording enabled" << std::endl;
    } else if (std::string(argv[i]) == "--set-compliance") {
      if (i + 1 < argc) {
        // Parse compliance values (can be 1 or 3 values)
        std::string compliance_str = argv[i + 1];
        std::vector<double> values;
        std::stringstream ss(compliance_str);
        std::string token;
        while (std::getline(ss, token, ',')) {
          try {
            values.push_back(std::stod(token));
          } catch (...) {
            std::cerr << "Error: Invalid compliance value: " << token << std::endl;
            exit(1);
          }
        }
        if (values.size() == 1) {
          initial_compliance = {values[0], values[0], 0.0};
          std::cout << "[INFO] Initial VR 3-point compliance set to: [" << values[0] 
                    << ", " << values[0] << ", 0.0]" << std::endl;
        } else if (values.size() == 3) {
          initial_compliance = {values[0], values[1], values[2]};
          std::cout << "[INFO] Initial VR 3-point compliance set to: ["
                    << values[0] << ", " << values[1] << ", " << values[2] << "]" << std::endl;
        } else {
          std::cerr << "Error: --set-compliance requires 1 or 3 comma-separated values" << std::endl;
          exit(1);
        }
        i++; // Skip the next argument since it's the compliance value
      } else {
        std::cerr << "Error: --set-compliance requires a value argument" << std::endl;
        exit(1);
      }
    } else if (std::string(argv[i]) == "--max-close-ratio") {
      if (i + 1 < argc) {
        try {
          initial_max_close_ratio = std::stod(argv[i + 1]);
          // Validate range [0.2, 1.0]
          if (initial_max_close_ratio < 0.2 || initial_max_close_ratio > 1.0) {
            std::cerr << "Error: --max-close-ratio must be between 0.2 and 1.0" << std::endl;
            exit(1);
          }
          std::cout << "[INFO] Initial hand max close ratio set to: " << initial_max_close_ratio 
                    << " (0.2 = limited, 1.0 = full closure)" << std::endl;
        } catch (...) {
          std::cerr << "Error: Invalid max close ratio value: " << argv[i + 1] << std::endl;
          exit(1);
        }
        i++; // Skip the next argument since it's the ratio value
      } else {
        std::cerr << "Error: --max-close-ratio requires a value argument" << std::endl;
        exit(1);
      }
    }
  }

  const auto runtime_error = deployment_runtime::ValidateOptions(
      simulation, allowNonRealtime,
      deployment_runtime::IsLoopbackInterface(networkInterface), !debugSnapshotDir.empty());
  if (!simulationBackend.empty() && !simulation) {
    std::cerr << "Error: --simulation-backend requires --simulation" << std::endl;
    return 1;
  }
  if (!runtime_error.empty()) {
    std::cerr << "Error: " << runtime_error << std::endl;
    exit(1);
  }

  std::cout << "[DEBUG] Creating G1Deploy object..." << std::endl;
  try {
  motor_safety::SignalHandlers signal_handlers;
  G1Deploy custom(
    networkInterface,
    modelFile,
    motionDataPath,
    disableCrcCheck,
    obsConfigPath,
    encoderFile,
    plannerFile,
    targetMotionLogfile,
    plannerMotionLogfile,
    policyInputLogfile,
    inputType,
    outputType,
    recordInputFile,
    playbackInputFile,
    plannerFp16,
    policyFp16,
    logsDir,
    enableCsvLogs,
    zmq_host,
    zmq_port,
    zmq_topic,
    zmq_conflate,
    zmq_verbose,
    zmq_out_port,
    zmq_out_topic,
    enableMotionRecording,
    initial_compliance,
    initial_max_close_ratio,
    zmq_max_gap_frames,
    zmq_allow_protocol_switch,
    sparse_reference_frame,
    sparse_root_topic,
    publish_sparse_diagnostics,
    debugSnapshotDir,
    debugSnapshotTicks,
    simulation,
    allowNonRealtime,
    sparse_timing,
    errorSourceOverride,
    prebuildOnly,
    feedbackEncoderBackendOverride,
    feedbackDecoderRecipeOverride,
    managedControl,
    controlBind,
    simulationBackend,
    controllerMode,
    plannerBackend
  );
  std::cout << "[DEBUG] G1Deploy object created successfully!" << std::endl;
  if (prebuildOnly) {
    google::ShutdownGoogleLogging();
    return 0;
  }
  
  // Main application loop - check both operator_state.stop and ROS2 status if using ROS2
#if HAS_ROS2
  if (inputType == "ros2") {
    while (!custom.operator_state.stop && !motor_safety::ShutdownRequested() && rclcpp::ok()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (!rclcpp::ok()) {
      std::cout << "[INFO] ROS2 shutdown detected (Ctrl+C)" << std::endl;
    }
  } else {
    while (!custom.operator_state.stop && !motor_safety::ShutdownRequested()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
#else
  while (!custom.operator_state.stop && !motor_safety::ShutdownRequested()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
#endif
  
  std::cout << "[DEBUG] Stopping G1Deploy..." << std::endl;
  custom.Stop();
  std::cout << "[DEBUG] Program exiting normally..." << std::endl;

  // close google logger
  google::ShutdownGoogleLogging();

  return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << std::endl;
    google::ShutdownGoogleLogging();
    return 1;
  }
}
