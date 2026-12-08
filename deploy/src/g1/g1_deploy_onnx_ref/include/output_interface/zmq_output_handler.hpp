// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/output_interface/zmq_output_handler.hpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

/**
 * @file zmq_output_handler.hpp
 * @brief ZMQ PUB output handler for publishing robot state and configuration.
 *
 * Publishes two topic-prefixed streams over a single ZMQ PUB socket:
 *
 *   Topic Prefix    | Frequency       | Description
 *   ----------------|-----------------|-------------------------------------------
 *   {user_topic}    | Every tick      | Combined state + visualisation (msgpack).
 *   robot_config    | Every ~2 s      | Robot configuration (msgpack, always re-published).
 *
 * Wire format (single-part ZMQ message):
 *
 *   [topic_prefix][msgpack payload]
 *
 * The topic prefix is a plain string (e.g. "g1_debug") prepended to the
 * message so that subscribers using `zmq::sockopt::subscribe` can filter by
 * topic.
 *
 * ---------------------------------------------------------------------------
 * ## `{user_topic}` (e.g. `g1_debug`) — published every tick
 * ---------------------------------------------------------------------------
 *
 * A single msgpack map with state-logger fields, optional heading fields, and
 * visualisation fields.
 * All joints are in **MuJoCo order** (remapped from IsaacLab via
 * `isaaclab_to_mujoco`).
 *
 *   #  | Key                    | Type         | Description
 *   ---|------------------------|--------------|---------------------------------------------
 *      | **Metadata**           |              |
 *   1  | control_loop_type      | string       | Always "cpp".
 *   2  | index                  | int          | Monotonic state-logger entry index.
 *   3  | ros_timestamp          | double       | ROS 2 wall-clock (s); 0.0 if no ROS 2.
 *      |                        |              |
 *      | **Base IMU**           |              |
 *   4  | base_quat              | double[4]    | Base IMU quaternion (w,x,y,z).
 *   5  | base_ang_vel           | double[3]    | Base angular velocity.
 *   6  | base_accel             | double[3]    | Base proper acceleration (m/s², gravity included).
 *   7  | body_torso_quat        | double[4]    | Torso IMU quaternion.
 *   8  | body_torso_ang_vel     | double[3]    | Torso angular velocity.
 *   9  | body_torso_accel       | double[3]    | Torso proper acceleration (m/s², gravity included).
 *      |                        |              |
 *      | **Body joints**        |              |
 *  10  | body_q                 | double[29]   | Joint positions (+ default offsets).
 *  11  | body_dq                | double[29]   | Joint velocities.
 *      |                        |              |
 *      | **Hand joints**        |              |
 *  12  | left_hand_q            | double[7]    | Left-hand joint positions (from state logger).
 *  13  | left_hand_dq           | double[7]    | Left-hand joint velocities.
 *  14  | right_hand_q           | double[7]    | Right-hand joint positions (from state logger).
 *  15  | right_hand_dq          | double[7]    | Right-hand joint velocities.
 *      |                        |              |
 *      | **Policy actions**     |              |
 *  16  | last_action            | double[29]   | Last body action (scaled + default offsets).
 *  17  | last_left_hand_action  | double[7]    | Last left-hand action.
 *  18  | last_right_hand_action | double[7]    | Last right-hand action.
 *      |                        |              |
 *      | **Encoder**            |              |
 *  19  | token_state            | double[N]    | Encoder token state (empty array if N/A).
 *  20  | motor_temperature      | double[2×M]  | Per-motor temperatures (two sensors per motor).
 *  21  | battery_soc            | double       | Battery state of charge percentage (-1 if N/A).
 *      |                        |              |
 *      | **Heading** *(conditional — only when heading state is available)* |
 *  22  | init_base_quat         | double[4]    | Initial base quaternion at heading init.
 *  23  | delta_heading          | double       | Accumulated heading delta (rad).
 *      |                        |              |
 *      | **Viz: targets** *(from current motion frame + heading correction)* |
 *  24  | base_trans_target      | double[3]    | Target base translation.
 *  25  | base_quat_target       | double[4]    | Target base quaternion.
 *  26  | body_q_target          | double[29]   | Target joint positions.
 *      |                        |              |
 *      | **Viz: measured**      |              |
 *  27  | base_trans_measured    | double[3]    | Measured base translation (fixed default).
 *  28  | base_quat_measured     | double[4]    | Measured base quaternion (= base_quat).
 *  29  | body_q_measured        | double[29]   | Measured joint positions (= body_q).
 *  30  | left_hand_q_measured   | double[7]    | Measured left-hand Dex3 positions.
 *  31  | right_hand_q_measured  | double[7]    | Measured right-hand Dex3 positions.
 *      |                        |              |
 *      | **Viz: VR 3-point**    |              |
 *  32  | vr_3point_position     | double[9]    | VR positions (3×xyz, target body frame).
 *  33  | vr_3point_orientation  | double[12]   | VR orientations (3×quat wxyz).
 *  34  | vr_3point_compliance   | double[3]    | VR compliance (left arm, right arm, head).
 *      |                        |              |
 *      | **Sparse Human V1: encoder input** *(conditional — requires
 *      | `--publish-sparse-diagnostics` and a sparse observation built ≤500 ms
 *      | ago; present during startup/exit holds too, see `sparse_has_live_window`)* |
 *  35  | sparse_target_pos_b_mf_nonflat     | double[60] | H′ five-point xyz in the robot root frame.
 *  36  | sparse_target_pos_err_b_mf_nonflat | double[48] | Four end-effector targets minus robot FK, root frame.
 *  37  | sparse_pelvis_ori_b_mf_nonflat     | double[24] | H′ pelvis rot6d relative to the robot root.
 *  38  | sparse_target_ori_b_mf_nonflat     | double[96] | Four end-effector rot6d relative to the robot root.
 *  39  | sparse_target_ori_err_mf_nonflat   | double[96] | Four end-effector rot6d relative to robot FK.
 *  40  | sparse_heading_alignment_wxyz      | double[4]  | Yaw applied this tick — see note below.
 *  41  | sparse_has_live_window             | double[1]  | 1.0 driven by live v5 data, 0.0 during a hold.
 *      |                                    |            |
 *      | `sparse_heading_alignment_wxyz` is the H′→robot session alignment only
 *      | while `sparse_has_live_window` is 1. On hold ticks the controller resets
 *      | it to identity and substitutes the operator's q/e turn-in-place offset
 *      | (a hold window is already the robot's own FK in the robot's own frame,
 *      | so applying the session alignment would rotate it twice) — see
 *      | GatherSparseObservationV1. The two rows have to be read together.
 *      |                                    |            |
 *      | These five terms are the 324D `sparse_observation_v1` slice of the
 *      | encoder input, split per term and published verbatim — not a
 *      | quantity the observation was derived from. Concatenated in the order
 *      | above they reproduce `BuildSparseObservationV1`'s term-major layout
 *      | (60 + 48 + 24 + 96 + 96), each term frame-major (4 frames at
 *      | 0/20/40/60 ms) then point-major. rot6d is the first two rows of the
 *      | rotation matrix, row-major.
 *      |                        |              |
 *      | **Viz: Sparse Human V1** *(conditional; omitted unless a live v5
 *      | window ≤500 ms old exists — a stricter gate than the block above)* |
 *  42  | sparse_target_position_w        | double[15] | Current H′ five-point xyz, point-major.
 *  43  | sparse_target_orientation_wxyz  | double[20] | Current H′ five-point quaternion, wxyz.
 *  44  | sparse_robot_position_w         | double[15] | Current robot FK five-point xyz, point-major.
 *  45  | sparse_robot_orientation_wxyz   | double[20] | Current robot FK five-point quaternion, wxyz.
 *
 * Feedback diagnostics v1 (when the selected decoder exports the optional
 * schema) add a same-tick snapshot: reconstructed_near[180], selected_near[180],
 * error[144], exact decoder_input[1319], raw_action[29], clipped_action[29],
 * final q_target[29], source bit, monotonic inference-end time and control tick.
 * All numeric fields use `feedback_` keys and arrays. Raw/clipped actions use
 * IsaacLab order; q_target uses hardware/MuJoCo order after transition blending.
 * `feedback_deployment_session_id` is a string matching robot_config. The
 * validity bit is zero and payload omitted on legacy, stale or failed ticks.
 * Existing sparse error and last_action fields keep their original meaning.
 *
 * ---------------------------------------------------------------------------
 * ## Policy-state recording extension (anchor_policy_state_v1)
 * `policy_state_schema_version` is integer 1. `policy_state_same_tick` is true
 * only when the valid feedback snapshot names this StateLogger `index` and its
 * first 64 decoder inputs equal this entry's token. `feedback_state_index[1]`
 * links the two explicitly. Mismatches clear the feedback payload.
 * `motor_torque[29]` and `motor_error[29]` use hardware/MuJoCo joint order.
 * `state_time_unix_ns` / `state_time_monotonic_ns` are int64 host timestamps
 * taken while assembling the state entry, not hardware acquisition timestamps.
 * `publish_time_unix_ns` / `publish_time_monotonic_ns` are int64 timestamps at
 * serialization. The config's `policy_state_clock_id` identifies the Linux
 * boot/time namespace; monotonic time is not comparable across machines.
 * Base IMU and motor state share one LowState snapshot. Torso IMU comes from
 * another DDS topic, sampled in the same policy tick, without hardware sync.
 * The existing `last_action` is the previous action mapped to a joint target;
 * use `feedback_raw_action`, `feedback_clipped_action` or `feedback_q_target`
 * for the current inference. `base_trans_measured` remains a viewer placeholder.
 * PUB delivery is non-blocking and may drop packets; consumers detect gaps by
 * deployment session plus index/control tick and must not duplicate a sample.
 *
 * ## `robot_config` — re-published every ~2 s
 * ---------------------------------------------------------------------------
 *
 * StateLogger configuration map (policy parameters, joint mappings, etc.)
 * as a msgpack map of string → string | int | double | bool.
 * Re-published on every `publish()` tick (throttled to ~2 s intervals) so
 * that late-joining subscribers always receive it (ZMQ PUB has no persistence).
 *
 * ---------------------------------------------------------------------------
 * ## Socket Options
 * ---------------------------------------------------------------------------
 *
 * - Send HWM = 10 (old messages dropped rather than queued).
 * - Send buffer = 32 KB.
 * - Linger = 0 (immediate close, no pending-send wait).
 * - Non-blocking send (dontwait) to avoid stalling the control loop.
 */

#ifndef ZMQ_OUTPUT_HANDLER_HPP
#define ZMQ_OUTPUT_HANDLER_HPP

#include <memory>
#include <iostream>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <map>
#include <utility>
#include <vector>
#include <variant>
#include <stdexcept>
#include <zmq.hpp>
#include <msgpack.hpp>

#include "output_interface.hpp"
#include "../policy_parameters.hpp"  // For isaaclab_to_mujoco, default_angles, g1_action_scale
#include "../robot_parameters.hpp"   // For HeadingState
#include "../sparse_observation.hpp" // For SparseObservationV1Diagnostics
#include "../feedback_diagnostics.hpp"
#include "../utils.hpp"              // For DataBuffer

/**
 * @class ZMQOutputHandler
 * @brief OutputInterface that publishes state data over a ZMQ PUB socket.
 */
class ZMQOutputHandler : public OutputInterface {
public:
    static constexpr bool DEBUG_LOGGING = true;

    /**
     * @brief Construct the handler: create a ZMQ PUB socket and bind to the given port.
     * @param logger  Reference to the shared StateLogger.
     * @param port    TCP port to bind the PUB socket to (e.g. 5557).
     * @param topic   Topic prefix prepended to each published message.
     */
    explicit ZMQOutputHandler(
        StateLogger& logger, int port, const std::string& topic,
        DataBuffer<SparseObservationV1Diagnostics>* sparse_diagnostics_buffer = nullptr,
        DataBuffer<anchor::feedback::FeedbackDiagnosticsSnapshot>* feedback_diagnostics_buffer = nullptr)
        : OutputInterface(logger), realtime_debug_context_(1), topic_(topic),
          robot_config_topic_("robot_config"),
          sparse_diagnostics_buffer_(sparse_diagnostics_buffer),
          feedback_diagnostics_buffer_(feedback_diagnostics_buffer) {

        std::cout << "Initializing realtime debug socket" << std::endl;
        std::cout << "Binding to port: " << port << " and topic: " << topic_ << std::endl;
        realtime_debug_socket_ = std::make_unique<zmq::socket_t>(realtime_debug_context_, ZMQ_PUB);

        realtime_debug_socket_->set(zmq::sockopt::sndhwm, 10);     // Drop old messages quickly
        realtime_debug_socket_->set(zmq::sockopt::sndbuf, 32768);   // 32 KB send buffer
        realtime_debug_socket_->set(zmq::sockopt::linger, 0);       // No lingering on close
        realtime_debug_socket_->bind("tcp://*:" + std::to_string(port));

        std::cout << "[INFO] Realtime debug socket bound to port: " << port << std::endl;

        if constexpr (DEBUG_LOGGING) {
            std::cout << "[ZMQ Output DEBUG] ZMQOutputHandler initialized with topics: "
                      << "'" << topic_ << "' (combined state+viz), "
                      << "'" << robot_config_topic_ << "' (config)" << std::endl;
        }
        
        type_ = OutputType::ZMQ;
    }

    /**
     * @brief Send combined visualisation + state-logger data in a single ZMQ message (non-blocking, called each tick).
     *
     * Calls `create_output_data_map()` to compute visualisation targets, then
     * `pack_combined_state()` to merge state-logger + viz fields into one msgpack
     * buffer, and sends it on the user topic with `zmq::send_flags::dontwait`.
     */
    void publish(
        const std::array<double, 9>& vr_3point_position,
        const std::array<double, 12>& vr_3point_orientation,
        const std::array<double, 3>& vr_3point_compliance,
        const std::array<double, 7>& left_hand_joint,
        const std::array<double, 7>& right_hand_joint,
        const std::array<double, 4>& init_ref_data_root_rot_array,
        DataBuffer<HeadingState>& heading_state_buffer,
        std::shared_ptr<const MotionSequence> current_motion,
        int current_frame
    ) override
    {
        // 1. Compute visualisation data (populates output_data_map_)
        create_output_data_map(
            vr_3point_position,
            vr_3point_orientation,
            vr_3point_compliance,
            left_hand_joint,
            right_hand_joint,
            init_ref_data_root_rot_array,
            heading_state_buffer,
            current_motion,
            current_frame
        );
        update_sparse_visualisation_data();

        // 2. Build a single combined message with state-logger + visualisation fields
        pack_combined_state(heading_state_buffer);

        // 3. Send once on user topic (e.g. "g1_debug")
        if (state_data_sbuf_.size() > 0) {
            send_zmq_message(topic_, state_data_sbuf_);
        }

        // 4. Re-publish robot_config periodically (ZMQ has no persistence)
        publish_config();
    }

    /**
     * @brief Publish robot_config if enough time has elapsed since the last send.
     *
     * On the first call the config is serialised from StateLogger and cached.
     * Subsequent calls simply re-send the cached buffer every
     * `CONFIG_REPUBLISH_INTERVAL_SEC` seconds.  This gives ZMQ PUB the same
     * "late-subscriber" semantics as ROS 2's `transient_local` QoS.
     *
     * Called once during init (from g1_deploy_onnx_ref.cpp) and then on every
     * control-loop tick from `publish()`.
     */
    void publish_config() override {
        // Lazy-init: serialise once, reuse forever.
        if (config_sbuf_cache_.size() == 0) {
            auto config_opt = state_logger_.GetConfig();
            if (!config_opt.has_value() || config_opt->empty()) {
                throw std::runtime_error("[ZMQ Output ERROR] Cannot publish config: StateLogger config is empty");
            }
            pack_robot_config(config_sbuf_cache_, *config_opt);
            std::cout << "[ZMQ Output] Robot config cached ("
                      << config_opt->size() << " fields, "
                      << config_sbuf_cache_.size() << " bytes)" << std::endl;
        }

        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - config_last_publish_time_).count();
        if (elapsed >= CONFIG_REPUBLISH_INTERVAL_SEC) {
            send_zmq_message(robot_config_topic_, config_sbuf_cache_);
            config_last_publish_time_ = now;
        }
    }

private:
    zmq::context_t realtime_debug_context_;                ///< ZMQ context (1 I/O thread).
    std::unique_ptr<zmq::socket_t> realtime_debug_socket_; ///< ZMQ PUB socket.

    std::string topic_;              ///< User-provided topic name (e.g. "g1_debug") for combined state+viz.
    std::string robot_config_topic_; ///< Topic for robot config messages.
    DataBuffer<SparseObservationV1Diagnostics>* sparse_diagnostics_buffer_;

    DataBuffer<anchor::feedback::FeedbackDiagnosticsSnapshot>* feedback_diagnostics_buffer_;
    std::string feedback_deployment_session_id_;
    bool policy_state_same_tick_ = false;
    void update_feedback_diagnostics_data(const StateLogger::Entry& state) {
        anchor::feedback::FeedbackDiagnosticsSnapshot snapshot;
        if(feedback_diagnostics_buffer_) {
            const auto value=feedback_diagnostics_buffer_->GetDataWithTime();
            if(value.data) {
                snapshot=*value.data;
                if(value.GetAgeMs()>100.)snapshot.valid=false;
            }
        }
        policy_state_same_tick_=state.has_post_state_data &&
            anchor::feedback::MatchesPolicyState(snapshot,state.index,state.token_state);
        if(!policy_state_same_tick_)snapshot.valid=false;
        anchor::feedback::UpdateDiagnosticsWire(output_data_map_,snapshot);
        feedback_deployment_session_id_=snapshot.deployment_session_id;
    }

    msgpack::sbuffer state_data_sbuf_;  ///< Reused each tick; cleared in pack_combined_state().

    // -- Config re-publish (ZMQ equivalent of ROS 2 transient_local) --
    static constexpr double CONFIG_REPUBLISH_INTERVAL_SEC = 2.0;
    msgpack::sbuffer config_sbuf_cache_;  ///< Serialised config (populated on first publish_config()).
    std::chrono::steady_clock::time_point config_last_publish_time_;

    static constexpr double kSparseStalenessMs = 500.0;

    // The 324D encoder input, split into the five terms it is built from and
    // named exactly as the training observation terms, so the wire key, the
    // Hydra term and the recorded dataset column all read the same. Order and
    // sizes are BuildSparseObservationV1's term-major layout.
    static constexpr std::array<std::pair<const char*, std::size_t>, 5>
        kSparseEncoderTerms = {{
            {"sparse_target_pos_b_mf_nonflat", 60},
            {"sparse_target_pos_err_b_mf_nonflat", 48},
            {"sparse_pelvis_ori_b_mf_nonflat", 24},
            {"sparse_target_ori_b_mf_nonflat", 96},
            {"sparse_target_ori_err_mf_nonflat", 96},
        }};
    static_assert(60 + 48 + 24 + 96 + 96 ==
                      SparseObservationV1Diagnostics::kObservationDimension,
                  "sparse encoder terms must cover the whole observation");

    static constexpr const char* kSparseHeadingAlignment =
        "sparse_heading_alignment_wxyz";
    static constexpr const char* kSparseHasLiveWindow = "sparse_has_live_window";

    static constexpr const char* kSparseTargetPosition = "sparse_target_position_w";
    static constexpr const char* kSparseTargetOrientation =
        "sparse_target_orientation_wxyz";
    static constexpr const char* kSparseRobotPosition = "sparse_robot_position_w";
    static constexpr const char* kSparseRobotOrientation =
        "sparse_robot_orientation_wxyz";

    /**
     * @brief Refresh the two sparse blocks on the outgoing map.
     *
     * They are gated differently on purpose. The world-frame poses exist to
     * draw live teleoperation, so they keep the original stricter gate and
     * disappear whenever there is no live v5 window — that is what the MuJoCo
     * marker viewer reads. The encoder-input block is the network's actual
     * observation, so it is published whenever one was built, including during
     * the startup and exit holds where the target window is synthesised from
     * the robot's own FK: those ticks are still ticks the policy acted on, and
     * dropping them would leave a recording that silently omits them.
     * `sparse_has_live_window` is what tells the two cases apart afterwards.
     */
    void update_sparse_visualisation_data() {
        const auto erase_encoder_fields = [this]() {
            for (const auto& term : kSparseEncoderTerms) {
                output_data_map_.erase(term.first);
            }
            output_data_map_.erase(kSparseHeadingAlignment);
            output_data_map_.erase(kSparseHasLiveWindow);
        };
        const auto erase_visualisation_fields = [this]() {
            output_data_map_.erase(kSparseTargetPosition);
            output_data_map_.erase(kSparseTargetOrientation);
            output_data_map_.erase(kSparseRobotPosition);
            output_data_map_.erase(kSparseRobotOrientation);
        };
        if (sparse_diagnostics_buffer_ == nullptr) {
            erase_encoder_fields();
            erase_visualisation_fields();
            return;
        }
        const auto timestamped = sparse_diagnostics_buffer_->GetDataWithTime();
        if (!timestamped.data || timestamped.GetAgeMs() > kSparseStalenessMs) {
            erase_encoder_fields();
            erase_visualisation_fields();
            return;
        }

        const auto& diagnostics = *timestamped.data;
        if (diagnostics.has_encoder_observation) {
            std::size_t offset = 0;
            for (const auto& term : kSparseEncoderTerms) {
                auto& values = output_data_map_[term.first];
                values.assign(diagnostics.encoder_observation.begin() + offset,
                              diagnostics.encoder_observation.begin() + offset + term.second);
                offset += term.second;
            }
            // Not per-point: one frame-level quaternion, published alongside
            // the terms so a consumer sees the observation and the heading that
            // produced it together, or neither. Every value above has already
            // been rotated by it, so it cannot be recovered from them.
            auto& heading_alignment = output_data_map_[kSparseHeadingAlignment];
            heading_alignment.assign(diagnostics.heading_alignment_wxyz.begin(),
                                     diagnostics.heading_alignment_wxyz.end());
            output_data_map_[kSparseHasLiveWindow].assign(
                1, diagnostics.has_live_sparse_window ? 1.0 : 0.0);
        } else {
            erase_encoder_fields();
        }

        if (!diagnostics.has_live_sparse_window) {
            erase_visualisation_fields();
            return;
        }
        auto& target_position = output_data_map_[kSparseTargetPosition];
        auto& target_orientation = output_data_map_[kSparseTargetOrientation];
        auto& robot_position = output_data_map_[kSparseRobotPosition];
        auto& robot_orientation = output_data_map_[kSparseRobotOrientation];
        target_position.clear();
        target_orientation.clear();
        robot_position.clear();
        robot_orientation.clear();
        target_position.reserve(15);
        target_orientation.reserve(20);
        robot_position.reserve(15);
        robot_orientation.reserve(20);
        for (std::size_t point = 0; point < SparseHumanWindow::kNumPoints; ++point) {
            target_position.insert(
                target_position.end(), diagnostics.current_target_positions_w[point].begin(),
                diagnostics.current_target_positions_w[point].end());
            target_orientation.insert(
                target_orientation.end(),
                diagnostics.current_target_orientations_wxyz[point].begin(),
                diagnostics.current_target_orientations_wxyz[point].end());
            robot_position.insert(
                robot_position.end(), diagnostics.current_robot_positions_w[point].begin(),
                diagnostics.current_robot_positions_w[point].end());
            robot_orientation.insert(
                robot_orientation.end(),
                diagnostics.current_robot_orientations_wxyz[point].begin(),
                diagnostics.current_robot_orientations_wxyz[point].end());
        }
    }

    /// Non-blocking send of [topic][msgpack payload] over the PUB socket.
    void send_zmq_message(const std::string& topic, const msgpack::sbuffer& sbuf) {
        zmq::message_t msg(topic.size() + sbuf.size());
        memcpy(msg.data(), topic.c_str(), topic.size());
        memcpy(static_cast<char*>(msg.data()) + topic.size(), sbuf.data(), sbuf.size());
        realtime_debug_socket_->send(msg, zmq::send_flags::dontwait);
    }

    /**
     * @brief Serialise both state-logger and visualisation data into state_data_sbuf_.
     *
     * Combines into a single msgpack map:
     *   - State-logger fields (body_q, body_dq, last_action, etc. in MuJoCo order)
     *   - Visualisation fields from output_data_map_ (targets, VR data, measured poses)
     *
     * This avoids sending two overlapping messages per tick.
     */
    void pack_combined_state(const DataBuffer<HeadingState>& heading_state_buffer) {
        state_data_sbuf_.clear();

        if (state_logger_.size() == 0) {
            return;
        }

        std::vector<StateLogger::Entry> entries = state_logger_.GetLatest(1);
        const StateLogger::Entry& state = entries[0];
        update_feedback_diagnostics_data(state);
        // Producer clocks at serialization; no cross-machine monotonic comparison.
        const auto publish_time_unix_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const auto publish_time_monotonic_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        msgpack::packer<msgpack::sbuffer> pk(&state_data_sbuf_);

        HeadingState heading_state;
        bool has_heading_state = false;
        auto heading_state_data = heading_state_buffer.GetDataWithTime().data;
        if (heading_state_data) {
            heading_state = *heading_state_data;
            has_heading_state = true;
        }

        // State-logger fields: 21 legacy + 8 policy-state + 2 optional heading
        // Visualisation fields: output_data_map_.size() (typically 11)
        // NOTE: msgpack writes the map length up front — this count has to match
        // the number of pk.pack(key) calls below exactly, or the payload is
        // truncated/overrun and every subscriber fails to unpack the tick.
        int num_state_fields = has_heading_state ? 31 : 29;
        int num_viz_fields = static_cast<int>(output_data_map_.size());
        pk.pack_map(num_state_fields + num_viz_fields + (feedback_deployment_session_id_.empty()?0:1));
        if(!feedback_deployment_session_id_.empty()) {
            pk.pack("feedback_deployment_session_id");pk.pack(feedback_deployment_session_id_);
        }

        // ---- State-logger fields ----

        pk.pack("control_loop_type");
        pk.pack("cpp");

        pk.pack("index");
        pk.pack(state.index);

        pk.pack("policy_state_schema_version");pk.pack(1);
        pk.pack("policy_state_same_tick");pk.pack(policy_state_same_tick_);
        pk.pack("state_time_unix_ns");pk.pack(std::chrono::duration_cast<std::chrono::nanoseconds>(state.timestamp.time_since_epoch()).count());
        pk.pack("state_time_monotonic_ns");pk.pack(std::chrono::duration_cast<std::chrono::nanoseconds>(state.timestamp_monotonic.time_since_epoch()).count());
        pk.pack("publish_time_unix_ns");pk.pack(publish_time_unix_ns);
        pk.pack("publish_time_monotonic_ns");pk.pack(publish_time_monotonic_ns);
        pk.pack("motor_torque");pk.pack(state.motor_torque);
        pk.pack("motor_error");pk.pack(state.motor_error);

        pk.pack("ros_timestamp");
        pk.pack(state.ros_timestamp);

        pk.pack("base_quat");
        pk.pack_array(4);
        for (const auto& val : state.base_quat) pk.pack(val);

        pk.pack("base_ang_vel");
        pk.pack_array(3);
        for (const auto& val : state.base_ang_vel) pk.pack(val);

        // Accelerometer readings straight off the two IMUs, in their own sensor
        // frames and with gravity still in them (proper acceleration, ~[0,0,9.8]
        // at rest). Already carried on every StateLogger entry for the CSV sink;
        // published so the data exporter records them from the same tick — and
        // therefore the same LowState sample — as base_quat / base_ang_vel.
        pk.pack("base_accel");
        pk.pack_array(3);
        for (const auto& val : state.base_accel) pk.pack(val);

        pk.pack("body_torso_quat");
        pk.pack_array(4);
        for (const auto& val : state.body_torso_quat) pk.pack(val);

        pk.pack("body_torso_ang_vel");
        pk.pack_array(3);
        for (const auto& val : state.body_torso_ang_vel) pk.pack(val);

        pk.pack("body_torso_accel");
        pk.pack_array(3);
        for (const auto& val : state.body_torso_accel) pk.pack(val);

        // body_q: IsaacLab -> MuJoCo order, add default-angle offset
        pk.pack("body_q");
        pk.pack_array(state.body_q.size());
        if (state.body_q.size() == 29) {
            std::array<double, 29> body_q_mujoco;
            for (size_t i = 0; i < 29; ++i)
                body_q_mujoco[i] = state.body_q[isaaclab_to_mujoco[i]] + default_angles[i];
            for (const auto& val : body_q_mujoco) pk.pack(val);
        } else {
            for (const auto& val : state.body_q) pk.pack(val);
        }

        // body_dq: IsaacLab -> MuJoCo order (no offset for velocities)
        pk.pack("body_dq");
        pk.pack_array(state.body_dq.size());
        if (state.body_dq.size() == 29) {
            std::array<double, 29> body_dq_mujoco;
            for (size_t i = 0; i < 29; ++i)
                body_dq_mujoco[i] = state.body_dq[isaaclab_to_mujoco[i]];
            for (const auto& val : body_dq_mujoco) pk.pack(val);
        } else {
            for (const auto& val : state.body_dq) pk.pack(val);
        }

        // last_action: IsaacLab -> MuJoCo order, scale + default-angle offset
        pk.pack("last_action");
        pk.pack_array(state.last_action.size());
        if (state.last_action.size() == 29) {
            std::array<double, 29> last_action_mujoco;
            for (size_t i = 0; i < 29; ++i)
                last_action_mujoco[i] = state.last_action[isaaclab_to_mujoco[i]] * g1_action_scale[i] + default_angles[i];
            for (const auto& val : last_action_mujoco) pk.pack(val);
        } else {
            for (const auto& val : state.last_action) pk.pack(val);
        }

        pk.pack("left_hand_q");
        pk.pack_array(state.left_hand_q.size());
        for (const auto& val : state.left_hand_q) pk.pack(val);

        pk.pack("left_hand_dq");
        pk.pack_array(state.left_hand_dq.size());
        for (const auto& val : state.left_hand_dq) pk.pack(val);

        pk.pack("right_hand_q");
        pk.pack_array(state.right_hand_q.size());
        for (const auto& val : state.right_hand_q) pk.pack(val);

        pk.pack("right_hand_dq");
        pk.pack_array(state.right_hand_dq.size());
        for (const auto& val : state.right_hand_dq) pk.pack(val);

        pk.pack("last_left_hand_action");
        pk.pack_array(state.last_left_hand_action.size());
        for (const auto& val : state.last_left_hand_action) pk.pack(val);

        pk.pack("last_right_hand_action");
        pk.pack_array(state.last_right_hand_action.size());
        for (const auto& val : state.last_right_hand_action) pk.pack(val);

        pk.pack("token_state");
        if (state.has_post_state_data && !state.token_state.empty()) {
            pk.pack_array(state.token_state.size());
            for (const auto& val : state.token_state) pk.pack(val);
        } else {
            pk.pack_array(0);
        }

        // Motor temperature: hardware order, 2 values per motor (winding, driver)
        pk.pack("motor_temperature");
        pk.pack_array(state.motor_temperature.size());
        for (const auto& val : state.motor_temperature) pk.pack(val);

        pk.pack("battery_soc");
        pk.pack(state.battery_soc);

        if (has_heading_state) {
            pk.pack("init_base_quat");
            pk.pack_array(4);
            for (const auto& val : heading_state.init_base_quat) pk.pack(val);

            pk.pack("delta_heading");
            pk.pack(heading_state.delta_heading);
        }

        // ---- Visualisation fields (from output_data_map_) ----
        // Adds: base_trans_target, base_quat_target, body_q_target,
        //       base_trans_measured, base_quat_measured, body_q_measured,
        //       left_hand_q_measured, right_hand_q_measured,
        //       vr_3point_position, vr_3point_orientation, vr_3point_compliance
        for (const auto& [key, values] : output_data_map_) {
            pk.pack(key);
            pk.pack_array(values.size());
            for (const auto& val : values) pk.pack(val);
        }
    }

    /// Serialise a config map into the given sbuffer.
    static void pack_robot_config(msgpack::sbuffer& sbuf,
                                  const std::map<std::string, std::variant<std::string, int, double, bool>>& config) {
        sbuf.clear();
        msgpack::packer<msgpack::sbuffer> pk(&sbuf);
        pk.pack_map(config.size());
        for (const auto& [key, value] : config) {
            pk.pack(key);
            std::visit([&pk](auto&& arg) { pk.pack(arg); }, value);
        }
    }

};

#endif // ZMQ_OUTPUT_HANDLER_HPP
