// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/input_interface/zmq_endpoint_interface.hpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

/**
 * @file zmq_endpoint_interface.hpp
 * @brief ZMQ-based input interface for receiving streamed pose / motion data.
 *
 * ZMQEndpointInterface combines SimpleKeyboard-style local controls with
 * network-streamed motion data received via the ZMQ packed-message protocol.
 * Pressing **Enter** toggles between pre-loaded reference motions and live
 * ZMQ streaming.
 *
 * ## Keyboard Controls (when this interface is active)
 *
 *   Key    | Action
 *   -------|-------
 *   Enter  | Toggle ZMQ streaming on/off
 *   P/p    | Previous motion (non-streaming mode)
 *   N/n    | Next motion
 *   T/t    | Play / resume
 *   R/r    | Restart (frame 0, paused)
 *   ]      | Start control
 *   O/o    | Emergency stop
 *   Q/q    | Delta heading left
 *   E/e    | Delta heading right
 *   I/i    | Reinitialise heading
 *
 * ## Protocol Versions
 *
 * All versions carry `body_quat` and `frame_index` as required fields.
 * Additionally:
 *
 *   Version | Required                         | Optional
 *   --------|----------------------------------|---------------------------
 *   1       | joint_pos, joint_vel             | smpl_joints, smpl_pose
 *   2       | smpl_joints, smpl_pose           | joint_pos, joint_vel
 *   3       | joint_pos, joint_vel, smpl_joints, smpl_pose | —
 *
 * ## Optional Fields (all versions)
 *
 *   - `left_hand_joints`, `right_hand_joints` – 7-DOF Dex3 joint values.
 *   - `vr_position` (9 doubles) – enables VR 3-point tracking mode.
 *   - `vr_orientation` (12 doubles) – defaults used if absent.
 *   - `vr_compliance` (3 doubles) – **IGNORED** (compliance is keyboard-controlled).
 *   - `catch_up` (bool, default true) – controls gap tolerance for motion sync.
 *   - `heading_increment` (scalar) – incremental heading adjustment per message.
 *
 * ## Streaming Architecture
 *
 *   1. A background ZMQPackedMessageSubscriber thread receives messages and
 *      copies them into `buffered_header_` / `buffered_buffers_` under `data_mutex_`.
 *   2. update() reads keyboard input and resets per-frame flags.
 *   3. handle_input() checks `has_new_data_`, decodes the buffered message via
 *      DecodeIntoMotionSequence() (which delegates to StreamedMotionMerger for
 *      sliding-window logic), and swaps the current_motion pointer.
 */

#ifndef ZMQ_ENDPOINT_INTERFACE_HPP
#define ZMQ_ENDPOINT_INTERFACE_HPP

#include <termios.h>
#include <fcntl.h>
#include <unistd.h>
#include <iostream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <glog/logging.h>

#include "input_interface.hpp"
#include "zmq_packed_message_subscriber.hpp"
#include "streamed_motion_merger.hpp"
#include "teleop_latency_logger.hpp"
#include "../control_server.hpp"
#include "planner_keys.hpp"

/**
 * @class ZMQEndpointInterface
 * @brief InputInterface that streams pose / motion data over ZMQ and merges
 *        it into a MotionSequence for real-time playback.
 *
 * Can operate standalone (keyboard + network) or as a delegate inside
 * InterfaceManager / GamepadManager / ZMQManager.
 *
 * Protocol Version 4 additionally supports token-only streaming:
 *   REQUIRED: token_state (motion token array)
 *   OPTIONAL: frame_index, left_hand_joints, right_hand_joints, body_quat_w
 *   STORES:   token_state → external_token_state_ (for policy input)
 *             hand joints → left_hand_joint_/right_hand_joint_ (for robot control)
 *
 * Protocol Version 5 is a separate sparse-human path:
 *   REQUIRED: sparse_position [N,5,3] f32, sparse_orientation [N,5,4] f32,
 *             frame_index [N] i64, N >= 4
 *   STORES:   a self-contained H-prime window; it never enters the legacy
 *             StreamedMotionMerger used by protocols 1--3.
 */
class ZMQEndpointInterface : public InputInterface {
public:
    /// Compile-time toggle for debug log output.
    static constexpr bool DEBUG_LOGGING = false;
    
    // ------------------------------------------------------------------
    // Per-frame action flags (reset at the start of every update() call)
    // ------------------------------------------------------------------
    bool motion_prev = false;      ///< Previous pre-loaded motion.
    bool motion_next = false;      ///< Next pre-loaded motion.
    bool play_motion = false;      ///< Play / resume.
    bool motion_restart = false;   ///< Restart (frame 0, paused).
    bool prepare_control = false;   ///< Keyboard stand command, separate from live tracking.
    bool start_control = false;    ///< Start control system.
    bool stop_control = false;     ///< Quit program.
    bool pause_control = false;    ///< Pause and return to standing pose.
    bool delta_left = false;       ///< Heading nudge left.
    bool delta_right = false;      ///< Heading nudge right.
    bool reinitialize = false;     ///< Recapture IMU heading.
    bool toggle_zmq_mode = false;  ///< Toggle ZMQ streaming on/off (Enter key).
    bool report_temperature = false; ///< Report motor temperatures (F key).

    /// When true, handle_input() reads from the ZMQ stream instead of
    /// pre-loaded reference motions.
    bool use_zmq_stream = false;
    
    /// Reusable sliding-window merger that handles frame alignment, gap
    /// detection, and catch-up logic for streamed motion data.
    StreamedMotionMerger motion_merger_;
    
    /// Protocol version established by the first received ZMQ message.
    /// −1 = not yet established.  Changing mid-session is an error unless
    /// allow_protocol_switch_ is set (see below).
    int active_protocol_version_ = -1;

    /// Permit the publisher on the input port to change protocol version
    /// mid-session (DAgger: VLA motion tokens (v4) → mocap SMPL pose (v3) and
    /// back, so a human expert can take over a failing rollout).
    ///
    /// Off by default, which keeps the historical fail-safe: a protocol change
    /// is treated as upstream corruption and ZMQ streaming is force-disabled.
    /// On, the change is treated as what it actually is when it is deliberate —
    /// a new stream — and handled by the same catch-up path a large frame gap
    /// already uses, so the robot keeps tracking instead of resetting to the
    /// reference standing pose.
    bool allow_protocol_switch_ = false;

    /// True once a protocol change has been accepted and we are waiting for the
    /// first message of the new stream to re-establish the session.
    bool awaiting_protocol_reestablish_ = false;

    /// Shared pointer to the latest merged motion sequence from ZMQ data.
    std::shared_ptr<MotionSequence> streamed_motion_;
    /// Global frame index corresponding to streamed_motion_[0].
    int stream_window_start_ = 0;

    static constexpr std::string_view LOCALHOST = "localhost";

    // Opt-in only for the default native sparse deployment. The REP socket is
    // created on the input thread, which owns all its subsequent operations.
    void EnableManagedControl(const std::string& bind = "tcp://127.0.0.1:5559", bool offline = false) {
        if (bind.empty()) throw std::invalid_argument("managed control bind is empty");
        managed_control_bind_ = bind;
        managed_offline_ = offline;
        if (offline) wireless_control_ = anchor::WirelessControlEdges(
            anchor::WirelessControlEdges::kR2, anchor::WirelessControlEdges::kL1);
    }

    void EnableHybrid(const PlannerTuning& tuning) {
        hybrid_ = true;
        hybrid_command_.Configure(tuning);
    }

    void UpdateWirelessRemote(const std::uint8_t* data, std::size_t size, bool fresh) override {
        if (managed_control_bind_.empty()) return;
        std::uint16_t buttons = 0;
        const bool valid = fresh && data && size == 40;
        if (valid) buttons = static_cast<std::uint16_t>(data[2]) |
                             (static_cast<std::uint16_t>(data[3]) << 8);
        remote_control_edges_ = wireless_control_.Update(buttons, valid);
        if(hybrid_) {
            const auto planner_edges=hybrid_wireless_.Update(buttons,valid);
            remote_control_edges_.stop = remote_control_edges_.stop || planner_edges.stop;
            if(hybrid_planner_selected_) {
                remote_control_edges_.start = remote_control_edges_.start || planner_edges.start;
                remote_control_edges_.pause = remote_control_edges_.pause || planner_edges.pause;
            }
            hybrid_remote_valid_=valid;
            if(valid) {
                constexpr int offsets[]={4,20,8};
                for(int i=0;i<3;++i) {
                    float v; std::memcpy(&v,data+offsets[i],sizeof(v));
                    if(!std::isfinite(v) || std::abs(v)>1.f) { hybrid_remote_valid_=false; break; }
                    hybrid_remote_axes_[i]=std::abs(v)<(i==2?.05f:.1f)?0.:v;
                }
            }
            if(!hybrid_remote_valid_) hybrid_remote_axes_={};
        }
    }

    ZMQEndpointInterface(
        const std::string& host = std::string(LOCALHOST),
        int port = 5556,
        const std::string& topic = "pose",
        bool use_conflate = false,
        bool verbose = false,
        int max_gap_frames = StreamedMotionMerger::DEFAULT_MAX_GAP_FRAMES,
        bool allow_protocol_switch = false
    ) : InputInterface(), host_(host), port_(port), topic_(topic), verbose_(verbose),
        is_localhost_(host == LOCALHOST) {
        type_ = InputType::NETWORK;
        allow_protocol_switch_ = allow_protocol_switch;
        if (allow_protocol_switch_) {
            std::cout << "[ZMQEndpointInterface] Protocol switching ENABLED "
                         "(publisher may change protocol version mid-session)" << std::endl;
        }

        // Bound how far the playback cursor may drift behind the live mocap
        // stream before a catch-up reset (teleop latency cap).
        motion_merger_.SetMaxGapFrames(max_gap_frames);
        
        // Set terminal to non-blocking mode (same as SimpleKeyboard)
        tcgetattr(STDIN_FILENO, &old_termios_);
        struct termios new_termios = old_termios_;
        new_termios.c_lflag &= ~(ICANON | ECHO);
        tcsetattr(STDIN_FILENO, TCSANOW, &new_termios);
        fcntl(STDIN_FILENO, F_SETFL, O_NONBLOCK);
        
        // Create ZMQ subscriber
        subscriber_ = std::make_unique<ZMQPackedMessageSubscriber>(
            host, port, topic,
            /*timeout_ms=*/100,
            verbose,
            use_conflate,
            /*rcv_hwm=*/ use_conflate ? 1 : 3
        );
        
        // Setup callback to receive and buffer pose data
        subscriber_->SetOnDecodedMessage(
            [this](const std::string& topic,
                   const ZMQPackedMessageSubscriber::DecodedHeader& hdr,
                   const std::vector<ZMQPackedMessageSubscriber::BufferView>& bufs) {
                this->OnPoseDataReceived(topic, hdr, bufs);
            }
        );
        
        // Start background receiving thread
        subscriber_->Start();
        
        // Initialize streamed motion buffer (reserve large capacity for streaming)
        ResetStreamedMotion();
        
        std::cout << "[ZMQEndpointInterface] Connected to " << host << ":" << port
                  << " topic='" << topic << "'" << std::endl;
        std::cout << "[ZMQEndpointInterface] max_gap_frames=" << motion_merger_.GetMaxGapFrames()
                  << " (~" << (motion_merger_.GetMaxGapFrames() * 20) << " ms latency cap @ 50 Hz)" << std::endl;
        std::cout << "[ZMQEndpointInterface] Press ENTER to toggle between loaded motions and ZMQ stream" << std::endl;

        // Per-merge teleop latency CSV (see logs/teleop_latency_*.csv).
        latency_logger_ = std::make_unique<TeleopLatencyLogger>("logs");
    }
    
    ~ZMQEndpointInterface() {
        if (subscriber_) {
            subscriber_->Stop();
        }
        // Restore terminal
        tcsetattr(STDIN_FILENO, TCSANOW, &old_termios_);
    }
    
    // Flag to trigger safety reset in handle_input
    bool trigger_safety_reset = false;

    // Update is called each frame - read keyboard and check for network data
    void update() override {
        // Check for safety reset trigger from manager
        if (CheckAndClearSafetyReset()) {
            use_zmq_stream = false;
            trigger_safety_reset = true;
            std::cout << "[ZMQEndpointInterface] Safety reset triggered: will disable ZMQ streaming and return to reference motion" << std::endl;
        }

        // Reset input flags each frame
        prepare_control = false;
        start_control = false;
        stop_control = false;
        pause_control = false;
        motion_prev = false;
        motion_next = false;
        play_motion = false;
        motion_restart = false;
        delta_left = false;
        delta_right = false;
        reinitialize = false;
        toggle_zmq_mode = false;
        report_temperature = false;

        hybrid_keys_.clear();
        hybrid_switch_ = false;
        // Read keyboard input
        // Using shared buffered reading
        char ch;
        while (ReadStdinChar(ch)) {
            if (hybrid_) {
                if (ch == 'm' || ch == 'M') { hybrid_switch_ = true; continue; }
                if (hybrid_planner_active_ && std::string("wasdWASDqeQE,.1290rR` ").find(ch) != std::string::npos) {
                    hybrid_keys_ += ch;
                    continue;
                }
                // In standing, Planner turn keys must not fall through to a heading nudge.
                if (hybrid_planner_selected_ && (ch == 'q' || ch == 'Q' || ch == 'e' || ch == 'E')) continue;
            }
            if (managed_offline_ && (ch == 'a' || ch == 'A')) { start_control = true; continue; }
            if (managed_offline_ && (ch == 'b' || ch == 'B')) { pause_control = true; continue; }
            switch (ch) {
                case 'p':
                case 'P': motion_prev = true; break;
                case 'n':
                case 'N': motion_next = true; break;
                case 't':
                case 'T': play_motion = true; break;
                case 'r':
                case 'R': motion_restart = true; break;
                case ']': prepare_control = true; break;
                case 's':
                case 'S': prepare_control = true; break;  // 's' also starts control (easier to remember)
                case 'o':
                case 'O': pause_control = true; break;  // Pause and return to standing
                case 'x':
                case 'X': stop_control = true; break;   // Quit program
                case 'f':
                case 'F': report_temperature = true; break;
                case 'q':
                case 'Q': delta_left = true; break;
                case 'e':
                case 'E': delta_right = true; break;
                case 'i':
                case 'I': reinitialize = true; break;
                case '\n': toggle_zmq_mode = true; break; // Toggle ZMQ streaming
            }
        }
        if (!managed_control_bind_.empty()) {
            start_control = start_control || remote_control_edges_.start;
            pause_control = pause_control || remote_control_edges_.pause;
            stop_control = stop_control || remote_control_edges_.stop;
            remote_control_edges_ = {};
        }
    }
    
    /// Disable ZMQ streaming, reset to reference motion, and clear external token state.
    /// Called when an unrecoverable protocol error is detected during ZMQ processing.
    void DisableZmqAndReset(
        MotionDataReader& motion_reader,
        std::shared_ptr<const MotionSequence>& current_motion,
        int& current_frame,
        OperatorState& operator_state,
        bool& reinitialize_heading,
        std::mutex& current_motion_mutex,
        const std::string& reason)
    {
        std::cerr << "✗✗✗ ERROR: " << reason << std::endl;
        std::cerr << "✗✗✗ This is not allowed. Exiting ZMQ streaming mode for safety." << std::endl;

        use_zmq_stream = false;
        if (managed_control_) {
            managed_control_->Control().Cancel("pose_protocol_error");
            managed_cancelled_ = true;
            operator_state.start = false;
        }

        {
            std::lock_guard<std::mutex> lock(current_motion_mutex);
            has_external_token_state_ = false;
            external_token_state_.SetData({});
            has_sparse_human_control_ = false;
            has_sparse_direct_control_ = false;
            sparse_human_window_.SetData({});
            sparse_direct_window_.SetData({});
            operator_state.play = false;
            reinitialize_heading = true;
            current_motion = motion_reader.GetMotionShared(motion_reader.current_motion_index_);
            current_frame = 0;
            if (current_motion->GetEncodeMode() >= 0) {
                current_motion->SetEncodeMode(0);
            }
        }

        // Match the other three disable paths (safety reset and both toggle
        // branches), which all reset the merger and the protocol latch. Leaving
        // a stale active_protocol_version_ behind is inert today — the next
        // toggle-ON clears it — but only by accident.
        ResetStreamedMotion(false);
        if (managed_control_)
            sparse_human_exit_hold_requested_.store(true, std::memory_order_release);

        std::cout << "=====================================" << std::endl;
        std::cout << "ZMQ STREAMING MODE: FORCE DISABLED" << std::endl;
        std::cout << "=====================================" << std::endl;
        std::cout << "Returned to reference motion. Re-enable ZMQ mode to continue." << std::endl;
    }

    // Handle input and update motion data
    void handle_input(MotionDataReader& motion_reader,
                     std::shared_ptr<const MotionSequence>& current_motion,
                     int& current_frame,
                     OperatorState& operator_state,
                     bool& reinitialize_heading,
                     DataBuffer<HeadingState>& heading_state_buffer,
                     bool has_planner,
                     PlannerState& planner_state,
                     DataBuffer<MovementState>& movement_state_buffer,
                     std::mutex& current_motion_mutex,
                     bool& report_temperature) override {
        
        // Handle safety reset from interface manager
        if (trigger_safety_reset) {
            trigger_safety_reset = false;
            if (managed_control_) {
                managed_control_->Control().Cancel("input_safety_reset");
                managed_cancelled_ = true;
            }
            
            movement_state_buffer.SetData(MovementState(static_cast<int>(LocomotionMode::IDLE), {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, -1.0f, -1.0f));
            {
                std::lock_guard<std::mutex> lock(current_motion_mutex);
                // Encoder mode will be read from the motion's encode_mode
                has_external_token_state_ = false;
                external_token_state_.SetData({});
                operator_state.play = false;
                reinitialize_heading = true;
                auto temp_motion = std::make_shared<MotionSequence>(*current_motion);
                temp_motion->name = "temporary_motion";
                current_motion = temp_motion;
                if (has_planner && planner_state.enabled) {
                    planner_state.enabled = false;
                    planner_state.initialized = false;
                    std::cout << "Safety reset: Planner disabled" << std::endl;
                }
            }

            // Disable ZMQ streaming and return to reference motion
            use_zmq_stream = false;
            ResetStreamedMotion(); // Reset motion merger and protocol version
            if (managed_control_)
                sparse_human_exit_hold_requested_.store(true, std::memory_order_release);
            
            std::cout << "Safety reset: ZMQ streaming disabled, returned to reference motion at frame 0" << std::endl;
        }

        PollSparseTiming(operator_state);

        if (!managed_control_bind_.empty()) {
            try {
                UpdateManagedControl(operator_state, planner_state);
            } catch (const std::exception& error) {
                std::cerr << "[Managed control] " << error.what() << "; requesting stop" << std::endl;
                operator_state.stop = true;
                operator_state.start = false;
                return;
            }
        }

        // Handle ZMQ mode toggle
        if (toggle_zmq_mode) {
            use_zmq_stream = !use_zmq_stream;
            if (use_zmq_stream) {
                sparse_human_exit_hold_requested_.store(
                    false, std::memory_order_release);
                std::cout << "=====================================" << std::endl;
                std::cout << "ZMQ STREAMING MODE: ENABLED" << std::endl;
                std::cout << "=====================================" << std::endl;
                std::cout << "Using pose data from " << host_ << ":" << port_ << std::endl;
                std::cout << "Press ENTER again to return to loaded motions" << std::endl;
                // reset the heading state
                {
                    std::lock_guard<std::mutex> lock(current_motion_mutex);
                    operator_state.play = false;
                    reinitialize_heading = true; // reset the heading state
                }
                // reset streaming buffers when enabling to avoid mixing with stale data
                ResetStreamedMotion(); // This also resets protocol version in the merger
                { std::lock_guard<std::mutex> lock(data_mutex_); has_new_data_ = false; }
            } else {
                if (has_sparse_human_control_.load(std::memory_order_acquire)
                    || has_sparse_direct_control_.load(std::memory_order_acquire)) {
                    // Only an explicit Enter toggle requests the policy-driven
                    // current-heading exit hold. Safety/protocol resets retain
                    // their existing semantics. Both sparse protocols count: a
                    // v6 session is just as much a live sparse session, and
                    // leaving it out meant Enter never handed control back.
                    sparse_human_exit_hold_requested_.store(
                        true, std::memory_order_release);
                }
                std::cout << "=====================================" << std::endl;
                std::cout << "ZMQ STREAMING MODE: DISABLED" << std::endl;
                std::cout << "=====================================" << std::endl;
                std::cout << "Using pre-loaded motion data" << std::endl;
                
                // Encoder mode will be read from the motion's encode_mode
                
                // reset the current motion and frame
                {
                    std::lock_guard<std::mutex> lock(current_motion_mutex);
                    has_external_token_state_ = false;
                    external_token_state_.SetData({});
                    operator_state.play = false;
                    reinitialize_heading = true;
                    current_motion = motion_reader.GetMotionShared(motion_reader.current_motion_index_); // current motion is the pre-loaded motion
                    current_frame = 0; // current frame is 0
                    if (current_motion->GetEncodeMode() >= 0) {
                        current_motion->SetEncodeMode(0);
                    }
                }
                // reset the streamed motion (also resets protocol version)
                ResetStreamedMotion();
                { std::lock_guard<std::mutex> lock(data_mutex_); has_new_data_ = false; }
            }
        }
        if (managed_hold_pending_) {
            // Publish the hold only after closing/resetting the live window;
            // otherwise a concurrent policy read could consume and then clear it.
            sparse_human_exit_hold_requested_.store(true, std::memory_order_release);
            managed_hold_pending_ = false;
        }
        if (hybrid_) UpdateHybridPlanner(motion_reader, current_motion, current_frame,
            operator_state, reinitialize_heading, planner_state, movement_state_buffer, current_motion_mutex);
        if (stop_control) { operator_state.stop = true; }
        if (pause_control && managed_control_bind_.empty()) { operator_state.pause = true; }
        if (this->report_temperature) { report_temperature = true; }
        if ((start_control || prepare_control) && managed_control_bind_.empty()) { operator_state.start = true; }

        // Handle delta heading controls
        if (delta_left) {
            auto current_heading_state = heading_state_buffer.GetDataWithTime().data;
            HeadingState current_state = current_heading_state ? *current_heading_state : HeadingState();
            double new_delta = current_state.delta_heading + 0.1;
            heading_state_buffer.SetData(HeadingState(current_state.init_base_quat, new_delta));
            std::cout << "Delta heading left: " << new_delta << " rad" << std::endl;
        }

        if (delta_right) {
            auto current_heading_state = heading_state_buffer.GetDataWithTime().data;
            HeadingState current_state = current_heading_state ? *current_heading_state : HeadingState();
            double new_delta = current_state.delta_heading - 0.1;
            heading_state_buffer.SetData(HeadingState(current_state.init_base_quat, new_delta));
            std::cout << "Delta heading right: " << new_delta << " rad" << std::endl;
        }

        // If ZMQ mode is active, use streamed motion data
        if (use_zmq_stream) {
            // Check and decode new network data if available
            std::shared_ptr<MotionSequence> new_motion;
            int frame_offset_adjustment = 0;
            bool did_catchup = false;
            int protocol_version_for_mode_update = -1;
            int frame_step_for_log = 1;  // captured from merge result for latency logging
            {
                std::lock_guard<std::mutex> lock(data_mutex_);
                if (has_new_data_) {
                    has_new_data_ = false; // consumed
                    if (managed_control_ && buffered_header_.version != 5) {
                        DisableZmqAndReset(motion_reader, current_motion, current_frame,
                                          operator_state, reinitialize_heading, current_motion_mutex,
                                          "Managed feedback control requires sparse protocol v5");
                        return;
                    }
                    if constexpr (DEBUG_LOGGING) {
                        std::cout << "[ZMQEndpointInterface] *** Starting ZMQ processing ***" << std::endl;
                    }
                    // Decode into a new MotionSequence with current playback position
                    auto result = DecodeIntoMotionSequence(current_frame, streamed_motion_, stream_window_start_, heading_state_buffer);
                    
                    // Protocol change comes FIRST. A v4 message that was
                    // rejected for changing version arrives here looking exactly
                    // like a v4 frame with an empty token payload, so the v4
                    // block below used to swallow it and force-disable ZMQ —
                    // which is why the DAgger takeover (v4→v3) worked while the
                    // hand-back (v3→v4) always dropped the robot to standing.
                    if (result.protocol_changed) {
                        if (allow_protocol_switch_) {
                            // Deliberate stream swap. Clear only the merger +
                            // latch and let the NEXT message establish the new
                            // session: a motion stream lands in the catch-up
                            // branch below, a token stream in the v4 block, and
                            // neither touches program_state_ or reverts to the
                            // reference motion.
                            //
                            // Deliberately NOT cleared here:
                            // has_external_token_state_. It is sticky, so the
                            // robot keeps holding the last VLA token for however
                            // long the publisher swap takes (the mocap streamer
                            // needs seconds to boot). It is released in the
                            // catch-up branch, at the instant real motion data
                            // becomes current — so the local encoder never runs
                            // on the stale reference motion.
                            if (!ResetStreamedMotion(false)) {
                                use_zmq_stream = false;
                                has_sparse_human_control_ = false;
                                operator_state.play = false;
                                std::cout << "[Sparse timing] HOLD: source timeout; press Enter after recovery"
                                          << std::endl;
                                return;
                            }
                            std::cout << "[ZMQEndpointInterface] Protocol switch to "
                                      << result.protocol_version
                                      << " accepted; awaiting new stream" << std::endl;
                            awaiting_protocol_reestablish_ = true;
                            return;
                        }
                        DisableZmqAndReset(motion_reader, current_motion, current_frame,
                                           operator_state, reinitialize_heading, current_motion_mutex,
                                           "Protocol version changed from " + std::to_string(active_protocol_version_)
                                           + " to " + std::to_string(result.protocol_version)
                                           + " during active ZMQ session!");
                        return;
                    }

                    // Handle Protocol v4 (token-only) - no motion, just tokens
                    if (result.protocol_version == 4) {
                        if (result.motion) {
                            DisableZmqAndReset(motion_reader, current_motion, current_frame,
                                               operator_state, reinitialize_heading, current_motion_mutex,
                                               "Protocol version 4 with motion data is impossible!");
                            return;
                        }

                        if (result.token_data.empty()) {
                            DisableZmqAndReset(motion_reader, current_motion, current_frame,
                                               operator_state, reinitialize_heading, current_motion_mutex,
                                               "Protocol version 4 with empty token data!");
                            return;
                        }

                        // Keep robot active
                        {
                            std::lock_guard<std::mutex> lock(current_motion_mutex);
                            external_token_state_.SetData(result.token_data);
                            has_external_token_state_ = true;
                            operator_state.play = true; // this should be redundant because the robot never read reference motion
                        }
                        // The token stream is live again (DAgger hand-back):
                        // setting has_external_token_state_ is itself what makes
                        // the local encoder stand down, so the pending-switch
                        // bookkeeping is done.
                        awaiting_protocol_reestablish_ = false;

                        // Skip motion handling and keyboard controls
                        return;
                    }

                    // Protocol v5 carries a self-contained H-prime sparse window.
                    if (result.protocol_version == 5) {
                        if (result.motion || !result.has_sparse_window) {
                            DisableZmqAndReset(motion_reader, current_motion, current_frame,
                                               operator_state, reinitialize_heading, current_motion_mutex,
                                               "Protocol version 5 contained invalid sparse data!");
                            return;
                        }
                        {
                            std::lock_guard<std::mutex> lock(current_motion_mutex);
                            has_external_token_state_ = false;
                            external_token_state_.SetData({});
                            if (current_motion && current_motion->GetEncodeMode() >= 0) {
                                // Sparse is encoder slot zero in the sparse-only ONNX export.
                                current_motion->SetEncodeMode(0);
                            }
                            operator_state.play = true;
                            if (result.established_new_protocol) {
                                reinitialize_heading = true;
                            }
                        }
                        awaiting_protocol_reestablish_ = false;
                        return;
                    }

                    // Protocol v6 carries a body-frame encoder target.
                    if (result.protocol_version == 6) {
                        if (result.motion || !result.has_sparse_window) {
                            DisableZmqAndReset(motion_reader, current_motion, current_frame,
                                               operator_state, reinitialize_heading, current_motion_mutex,
                                               "Protocol version 6 contained invalid sparse data!");
                            return;
                        }
                        {
                            std::lock_guard<std::mutex> lock(current_motion_mutex);
                            has_external_token_state_ = false;
                            external_token_state_.SetData({});
                            if (current_motion && current_motion->GetEncodeMode() >= 0) {
                                // Sparse is encoder slot zero in the sparse-only ONNX export.
                                current_motion->SetEncodeMode(0);
                            }
                            operator_state.play = true;
                            // Deliberately no reinitialize_heading: a v6 target is
                            // already in the robot's body frame, so there is no
                            // session heading to capture. Asking for one would
                            // latch an alignment that nothing downstream applies.
                        }
                        awaiting_protocol_reestablish_ = false;
                        return;
                    }

                    if (result.motion) {
                        // Determine encode_mode based on protocol version (only once when first established)
                        // Version 1: Use encoder mode 0 (joint-based)
                        // Version 2/3: Use encoder mode 2 (SMPL-based)
                        if constexpr (DEBUG_LOGGING) {
                            std::cout << "[ZMQEndpointInterface] active_protocol_version_=" << active_protocol_version_ << std::endl;
                            std::cout << "[ZMQEndpointInterface] result.motion->GetEncodeMode()=" << result.motion->GetEncodeMode() << std::endl;
                        }
                    
                        
                        new_motion = result.motion;
                        if (verbose_) {
                            std::cout << "[ZMQEndpointInterface] motion name: " << new_motion->name << std::endl;
                        }
                        stream_window_start_ = result.window_start;
                        frame_offset_adjustment = result.frame_offset_adjustment;
                        did_catchup = result.did_catchup_reset;
                        frame_step_for_log = result.frame_step;
                        
                        if constexpr (DEBUG_LOGGING) {
                            int window_end_msg_idx = stream_window_start_ + result.frame_step * (new_motion->timesteps - 1);
                            std::cout << "[ZMQEndpointInterface] Merged streamed data: " 
                                      << new_motion->timesteps << " current-rate frames, "
                                      << "window [" << stream_window_start_ << ".." << window_end_msg_idx << "] (message-index)"
                                      << ", frame_step=" << result.frame_step
                                      << ", frame_offset_adjustment=" << frame_offset_adjustment
                                      << ", did_catchup=" << did_catchup << std::endl;
                        }
                    }
                    if constexpr (DEBUG_LOGGING) {
                        std::cout << "[ZMQEndpointInterface] *** End of ZMQ decoding processing ***" << std::endl;
                    }
                }
            }
            
            // update streamed_motion_ and current_frame if we have new data
            if (new_motion) {
                streamed_motion_ = new_motion;
                int cursor_after_merge = 0;  // playback cursor right after this merge (for latency log)

                // Handle catch-up reset: when window was reset due to large gap, start from beginning
                if (did_catchup) {
                    std::lock_guard<std::mutex> lock(current_motion_mutex);
                    current_frame = 0;
                    current_motion = streamed_motion_;  // Assign shared_ptr directly for thread safety
                    operator_state.play = true; // Auto-play when entering ZMQ mode
                    reinitialize_heading = true;

                    // A motion stream has just taken over from a token stream
                    // (DAgger: VLA → teleoperator). Release the sticky external
                    // token now, and only now: the robot has been holding it
                    // through the whole publisher swap, and this is the first
                    // tick at which the local encoder has real motion data to
                    // work from. Releasing any earlier would run the encoder on
                    // the stale reference motion and stand the robot up — which
                    // is exactly the failure pose we are trying to preserve.
                    if (awaiting_protocol_reestablish_ && has_external_token_state_) {
                        has_external_token_state_ = false;
                        external_token_state_.SetData({});
                        std::cout << "[ZMQEndpointInterface] New motion stream is live — "
                                     "released external token, local encoder takes over"
                                  << std::endl;
                    }
                    awaiting_protocol_reestablish_ = false;

                    if constexpr (DEBUG_LOGGING) {
                        std::cout << "[ZMQEndpointInterface] Catch-up: Reset to frame 0 at global frame "
                                  << stream_window_start_ << std::endl;
                    }
                } else {
                    // Normal case: Adjust current_frame to maintain global playback position after window shift
                    // current_frame represents "the next frame to be read" (not yet consumed)
                    int adjusted_frame = current_frame - frame_offset_adjustment;
                    
                    // Validate the adjustment doesn't cause discontinuities due to clamping
                    if (adjusted_frame < 0) {
                        if constexpr (DEBUG_LOGGING) {
                            std::cout << "[ZMQEndpointInterface] WARNING: Window shifted past playback position. "
                                      << "Skipping from global frame " << (stream_window_start_ - frame_offset_adjustment + current_frame)
                                      << " to " << stream_window_start_ << std::endl;
                        }
                        adjusted_frame = 0; // Start from beginning of new window
                    } else if (adjusted_frame >= streamed_motion_->timesteps) {
                        if constexpr (DEBUG_LOGGING) {
                            std::cout << "[ZMQEndpointInterface] WARNING: Playback position beyond new window. "
                                      << "Clamping to last frame." << std::endl;
                        }
                        // Safety: ensure we don't set negative frame index if timesteps is 0
                        adjusted_frame = (streamed_motion_->timesteps > 0) ? (streamed_motion_->timesteps - 1) : 0;
                    }
                    
                    std::lock_guard<std::mutex> lock(current_motion_mutex);
                    current_frame = adjusted_frame;
                    current_motion = streamed_motion_;  // Assign shared_ptr directly for thread safety
                    operator_state.play = true; // Auto-play when entering ZMQ mode
                    cursor_after_merge = adjusted_frame;
                }

                // ── Teleop latency instrumentation ──────────────────────────
                // How far the playback cursor sits behind the newest buffered
                // frame == the dominant, variable component of teleop latency.
                if (latency_logger_) {
                    const int fs = (frame_step_for_log > 0) ? frame_step_for_log : 1;
                    const long ts = static_cast<long>(streamed_motion_->timesteps);
                    long latency_frames = (ts > 0) ? (ts - 1 - cursor_after_merge) : 0;
                    if (latency_frames < 0) latency_frames = 0;

                    const double now_mono_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                    const double now_wall_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::system_clock::now().time_since_epoch()).count();
                    const double interarrival_ms =
                        (last_log_mono_ms_ > 0.0) ? (now_mono_ms - last_log_mono_ms_) : 0.0;
                    last_log_mono_ms_ = now_mono_ms;

                    constexpr double kControlPeriodMs = 20.0;  // 50 Hz control loop
                    TeleopLatencyLogger::Row row;
                    row.wall_time_ms = now_wall_ms;
                    row.monotonic_ms = now_mono_ms;
                    row.msg_interarrival_ms = interarrival_ms;
                    row.newest_frame_index = static_cast<long>(stream_window_start_) + fs * (ts - 1);
                    row.playback_frame = static_cast<long>(stream_window_start_) + fs * cursor_after_merge;
                    row.latency_frames = latency_frames;
                    row.latency_ms = latency_frames * kControlPeriodMs;
                    row.did_catchup = did_catchup ? 1 : 0;
                    row.frame_step = fs;
                    latency_logger_->Record(row);
                }
            }
            return; // Skip keyboard motion controls when in ZMQ mode
        }

        // Legacy CSV playback is not a native sparse source. Managed lifecycle
        // commands select canonical standing until a validated V5 window arrives.
        if (!managed_control_bind_.empty()) return;
        
        // Standard keyboard controls (same as SimpleKeyboard, without planner)
        if (motion_prev && !motion_reader.motions.empty()) {
            motion_reader.current_motion_index_ =
                (motion_reader.current_motion_index_ - 1 + motion_reader.motions.size()) % motion_reader.motions.size();
            std::string motion_name;
            {
                std::lock_guard<std::mutex> lock(current_motion_mutex);
                operator_state.play = false;
                current_motion = motion_reader.GetMotionShared(motion_reader.current_motion_index_);
                current_frame = 0;
                motion_name = current_motion->name;
                reinitialize_heading = true;
            }
        }

        if (motion_next && !motion_reader.motions.empty()) {
            motion_reader.current_motion_index_ = (motion_reader.current_motion_index_ + 1) % motion_reader.motions.size();
            std::string motion_name;
            {
                std::lock_guard<std::mutex> lock(current_motion_mutex);
                operator_state.play = false;
                current_motion = motion_reader.GetMotionShared(motion_reader.current_motion_index_);
                current_frame = 0;
                motion_name = current_motion->name;
                reinitialize_heading = true;
            }
        }

        if (play_motion) {
            if (!operator_state.play) {
                int frame_copy;
                size_t timesteps_copy;
                {
                    std::lock_guard<std::mutex> lock(current_motion_mutex);
                    operator_state.play = true;
                    frame_copy = current_frame;
                    timesteps_copy = current_motion ? current_motion->timesteps : 0;
                }
                std::cout << "Playing motion " << motion_reader.current_motion_index_ << " from frame " << frame_copy << " to end ("
                          << timesteps_copy << " total frames)" << std::endl;
            }
        }

        if (motion_restart) {
            {
                std::lock_guard<std::mutex> lock(current_motion_mutex);
                operator_state.play = false;
                current_frame = 0;
                reinitialize_heading = true;
            }
            std::cout << "Reset motion " << motion_reader.current_motion_index_ << " to frame 0 (paused)" << std::endl;
        }

        // Handle reinitialize command
        if (reinitialize) {
            std::lock_guard<std::mutex> lock(current_motion_mutex);
            reinitialize_heading = true;
            std::cout << "Reinitialized base quaternion and reset delta heading to 0" << std::endl;
        }
    }

    // Public method to trigger ZMQ mode toggle (for programmatic control from GamepadManager)
    void TriggerZMQToggle() {
        toggle_zmq_mode = true;
    }

    void ConfigureSparseTiming(const SparseTimingOptions& options) override {
        options.Validate();
        std::lock_guard<std::mutex> lock(sparse_timing_mutex_);
        sparse_timing_options_ = options;
        auto metadata_options = options;
        if (!options.buffered && options.source_timeout_ms > 0)
            metadata_options.stale_ms = options.source_timeout_ms;
        sparse_time_buffer_ = SparseTimeBuffer(metadata_options);
        sparse_source_timeout_ = SparseSourceTimeout(options.source_timeout_ms);
        sparse_timing_metadata_seen_ = false;
        sparse_timing_hold_requested_ = false;
        sparse_timing_timeout_reported_ = false;
        if (options.buffered) {
            const auto path = "logs/sparse_timing_" + std::to_string(SparseMonotonicNow()) + ".csv";
            sparse_timing_log_.open(path);
            if (sparse_timing_log_) sparse_timing_log_ << "time,packets,source_dt_ms,receive_dt_ms,coverage_ms,age_ms,samples,underruns,duplicates,rejected,sessions,holds,relative_clock,holding\n";
            std::cout << "[Sparse timing] buffered: extra=" << options.buffer_ms
                      << "ms, stale=" << options.stale_ms << "ms; diagnostics=" << path << std::endl;
        } else {
            std::cout << "[Sparse timing] legacy: source_timeout=" << options.source_timeout_ms
                      << "ms (0=off); original windows, no extra buffer" << std::endl;
        }
    }

    std::pair<bool, SparseHumanWindow> GetSparseHumanWindow() const override {
        std::lock_guard<std::mutex> lock(sparse_timing_mutex_);
        CheckSparseTimeout(SparseMonotonicNow());
        if (SparseTimeoutExpired()) return {false, {}};
        if (!sparse_timing_options_.buffered) return InputInterface::GetSparseHumanWindow();
        SparseHumanWindow window;
        const bool ready = has_sparse_human_control_ &&
            sparse_time_buffer_.SampleAt(SparseMonotonicNow(), window);
        RequestSparseTimingHold();
        return {ready, std::move(window)};
    }
    bool ConsumeSparseTimingHoldRequest() override {
        std::lock_guard<std::mutex> lock(sparse_timing_mutex_);
        const bool requested = sparse_timing_hold_requested_;
        sparse_timing_hold_requested_ = false;
        return requested;
    }

    std::optional<std::chrono::steady_clock::time_point> GetLastUpdateTime() const override {
      if (is_localhost_) {
        return data_timestamp_;
      }
      return last_receive_time_;
    }
    
private:
    std::string managed_control_bind_;
    bool managed_offline_ = false;
    std::unique_ptr<anchor::ControlServer> managed_control_;
    anchor::WirelessControlEdges wireless_control_;
    anchor::WirelessControlEdges::Edges remote_control_edges_;
    bool managed_cancelled_ = false;
    bool managed_hold_pending_ = false;
    std::optional<bool> managed_start_permitted_;

    bool hybrid_ = false, hybrid_switch_ = false, hybrid_planner_active_ = false;
    std::string hybrid_keys_;
    PlannerKeys hybrid_command_;
    std::uint64_t hybrid_epoch_ = 0;
    bool hybrid_pico_neutral_ = false;
    bool hybrid_planner_selected_ = true, hybrid_remote_valid_ = false, hybrid_remote_neutral_ = false;
    int hybrid_owner_ = 0; // 0 unclaimed, 1 keyboard, 2 Pico, 3 Unitree; reset on pause/switch.
    std::array<double,3> hybrid_remote_axes_{};
    anchor::WirelessControlEdges hybrid_wireless_{anchor::WirelessControlEdges::kR2,anchor::WirelessControlEdges::kL1};
    double hybrid_pico_at_ = -1.;
    std::int64_t hybrid_pico_stamp_ = 0;
    std::array<double, 3> hybrid_axes_{};
    int hybrid_gait_ = 0;
    double hybrid_input_log_at_ = -1.;

    anchor::ControlResult ReceivePlannerInput(const nlohmann::json& v, double now) {
        if (!v.is_array() || v.size() != 5) return {false, "invalid_planner_input"};
        for (int i=0;i<3;++i)
            if (!v[i].is_number() || !std::isfinite(v[i].get<double>()) || std::abs(v[i].get<double>())>1.)
                return {false, "invalid_axes"};
        if (!v[3].is_number_integer() || v[3]<0 || v[3]>2 ||
            !v[4].is_number_integer() || v[4]<=0 || v[4]>std::numeric_limits<std::int64_t>::max()) return {false, "invalid_gait_or_clock"};
        const auto stamp=v[4].get<std::int64_t>();
        if(stamp<=hybrid_pico_stamp_) return {false, "stale_input_clock"};
        hybrid_pico_stamp_=stamp; hybrid_pico_at_=now;
        for(int i=0;i<3;++i) hybrid_axes_[i]=std::abs(v[i].get<double>())<(i==2?.05:.1)?0.:v[i].get<double>();
        hybrid_gait_=v[3].get<int>();
        if(hybrid_axes_==std::array<double,3>{}) hybrid_pico_neutral_=true;
        return {true, "planner_input_received"};
    }
    void UpdateHybridPlanner(MotionDataReader& reader, std::shared_ptr<const MotionSequence>& motion,
            int& frame, OperatorState& op, bool& heading, PlannerState& planner,
            DataBuffer<MovementState>& movement, std::mutex& mutex) {
        auto& control=managed_control_->Control();
        const double now=anchor::ControlSteadyNow();
        bool enable=control.PlannerSelected() && control.StreamEnabled();
        if(enable && ((hybrid_owner_==2 && now-hybrid_pico_at_>.3) ||
                      (hybrid_owner_==3 && !hybrid_remote_valid_))) {
            std::cout << "[Hybrid planner] input_lost owner=" << hybrid_owner_ << " t_ms=" << static_cast<std::int64_t>(now*1000.) << std::endl;
            control.Cancel("planner_input_lost"); enable=false;
        }
        if(enable!=hybrid_planner_active_) {
            std::cout << "[Hybrid planner] enabled=" << enable << " t_ms=" << static_cast<std::int64_t>(now*1000.) << std::endl;
            hybrid_command_.Reset(); hybrid_axes_={}; hybrid_gait_=0;
            hybrid_pico_neutral_=false;
            hybrid_remote_neutral_=false; hybrid_owner_=0;
            hybrid_planner_active_=enable;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(planner.enabled!=enable) {
                planner.enabled=enable; planner.initialized=false; op.play=false;
                if(!enable) {
                    motion=reader.GetMotionShared(reader.current_motion_index_); frame=0; heading=true;
                    sparse_human_exit_hold_requested_=true;
                }
            }
            if(enable && planner.initialized && motion && motion->name=="planner_motion") op.play=true;
        }
        if(!enable) { movement.SetData(MovementState(0,{0.,0.,0.},{1.,0.,0.},-1.,-1.)); return; }
        if(hybrid_remote_valid_ && hybrid_remote_axes_==std::array<double,3>{}) hybrid_remote_neutral_=true;
        if(hybrid_owner_==0) {
            if(!hybrid_keys_.empty()) hybrid_owner_=1;
            else if(hybrid_pico_neutral_ && now-hybrid_pico_at_<=.3 && hybrid_axes_!=std::array<double,3>{}) hybrid_owner_=2;
            else if(hybrid_remote_valid_ && hybrid_remote_neutral_ && hybrid_remote_axes_!=std::array<double,3>{}) hybrid_owner_=3;
        }
        if(hybrid_owner_==3) { hybrid_axes_=hybrid_remote_axes_; hybrid_gait_=1; }
        if(hybrid_owner_==2 || hybrid_owner_==3) {
            hybrid_command_.FeedAxes(hybrid_axes_[0],hybrid_axes_[1],hybrid_axes_[2],hybrid_gait_,now,
                                    hybrid_owner_==2);
        } else hybrid_command_.Feed(hybrid_keys_,now);
        if(hybrid_owner_==2 && now-hybrid_input_log_at_>=.20) {
            const auto cmd=hybrid_command_.Movement();
            std::cout << "[Pico planner input] t_ms=" << static_cast<std::int64_t>(now*1000.)
                      << " axes=" << hybrid_axes_[0] << "," << hybrid_axes_[1] << "," << hybrid_axes_[2]
                      << " gait=" << hybrid_gait_ << " mode=" << cmd.locomotion_mode
                      << " speed=" << cmd.movement_speed
                      << " direction=" << cmd.movement_direction[0] << "," << cmd.movement_direction[1]
                      << " facing=" << cmd.facing_direction[0] << "," << cmd.facing_direction[1]
                      << " phase=" << hybrid_command_.TranslationPhase() << std::endl;
            hybrid_input_log_at_=now;
        }
        movement.SetData(hybrid_command_.Movement());
    }

    void UpdateManagedControl(OperatorState& operator_state, PlannerState& planner) {
        if (!managed_control_) managed_control_ = std::make_unique<anchor::ControlServer>(managed_control_bind_);
        auto& control = managed_control_->Control();
        if(hybrid_ && !control.ModeSwitching()) {
            control.EnableModeSwitching();
            managed_control_->Protocol().planner_input=[this](const auto& input,double now) { return ReceivePlannerInput(input,now); };
        }
        control.RequirePreparedStart(true);
        control.RequireOfflineSelection(managed_offline_);
        auto& protocol = managed_control_->Protocol();
        protocol.BeginCycle();
        if (managed_cancelled_) { protocol.BlockStartThisCycle(); managed_cancelled_ = false; }
        const bool was_requested = control.RequestedRun();
        const double now = anchor::ControlSteadyNow();
        const auto phase = static_cast<anchor::ControlPhase>(operator_state.control_phase.load(std::memory_order_acquire));
        control.Observe(phase, operator_state.policy_tick.load(std::memory_order_acquire),
                        control.PlannerSelected() ? planner.enabled && planner.initialized :
                        use_zmq_stream && has_sparse_human_control_.load(std::memory_order_acquire), now);
        const bool start_permitted = operator_state.start_permitted.load(std::memory_order_acquire);
        if (managed_start_permitted_ && *managed_start_permitted_ != start_permitted) {
            // A ticket acquired before readiness changed must not become a
            // queued START when localization later recovers.
            control.Cancel(start_permitted ? "readiness_restored" : "start_not_permitted");
        }
        managed_start_permitted_ = start_permitted;
        if (!start_permitted) {
            if (control.RequestedRun()) control.Cancel("start_not_permitted");
            protocol.BlockStartThisCycle();
        }
        if (was_requested && !control.RequestedRun()) protocol.BlockStartThisCycle();
        if (operator_state.stop.load(std::memory_order_acquire) || stop_control) {
            protocol.LocalAction(anchor::ControlAction::Stop, now);
        } else if (pause_control || (toggle_zmq_mode && control.RequestedRun())) {
            protocol.LocalAction(anchor::ControlAction::Pause, now);
        } else if (hybrid_ && hybrid_switch_) {
            protocol.LocalAction(anchor::ControlAction::SwitchMode, now);
        } else if (prepare_control) {
            protocol.LocalAction(anchor::ControlAction::Prepare, now);
        } else if (start_control || toggle_zmq_mode || prepare_control) {
            // A fresh Unitree Start first enters policy standing; another Start
            // from standing authorizes tracking. Enter alone cannot skip standing.
            const bool stand = start_control && phase == anchor::ControlPhase::Ready;
            protocol.LocalAction(stand ? anchor::ControlAction::Prepare : anchor::ControlAction::Start, now);
        }
        managed_control_->Poll();
        hybrid_planner_selected_=control.PlannerSelected();
        const bool mode_changed=hybrid_epoch_!=control.ModeEpoch();
        hybrid_epoch_=control.ModeEpoch();
        if (mode_changed || (was_requested && !control.RequestedRun()) || protocol.HoldRequestedThisCycle())
            managed_hold_pending_ = true;
        // Route changes through the existing enable/disable reset branches. A
        // START never opens reception before 50 successful canonical policy ticks.
        toggle_zmq_mode = (control.StreamEnabled() && !control.PlannerSelected()) != use_zmq_stream;
        operator_state.start = control.StartPolicyRequested();
        if (control.Stopped()) operator_state.stop = true;
    }

    bool SparseTimeoutExpired() const {
        if (sparse_timing_options_.buffered) return sparse_time_buffer_.Expired();
        return sparse_timing_options_.source_timeout_ms > 0 &&
            (sparse_source_timeout_.Expired() ||
             (sparse_timing_metadata_seen_ && sparse_time_buffer_.Expired()));
    }
    // Caller holds sparse_timing_mutex_. Do not read input-thread protocol or
    // streaming flags from the control thread: only accepted V5 packets arm us.
    void CheckSparseTimeout(double now) const {
        if (sparse_timing_options_.buffered || sparse_timing_metadata_seen_)
            sparse_time_buffer_.CheckTimeout(now);
        if (!sparse_timing_options_.buffered)
            sparse_source_timeout_.CheckTimeout(now);
        RequestSparseTimingHold();
    }
    // Caller holds sparse_timing_mutex_. The controller consumes this once;
    // new packets/root recovery cannot clear the latch, only operator re-enable.
    void RequestSparseTimingHold() const {
        if (SparseTimeoutExpired() && !sparse_timing_timeout_reported_) {
            sparse_timing_hold_requested_ = true;
            sparse_timing_timeout_reported_ = true;
        }
    }
    void PollSparseTiming(OperatorState& operator_state) {
        std::lock_guard<std::mutex> lock(sparse_timing_mutex_);
        const double now = SparseMonotonicNow();
        CheckSparseTimeout(now);
        if (SparseTimeoutExpired()) {
            if (use_zmq_stream) {
                use_zmq_stream = false;
                has_sparse_human_control_ = false;
                operator_state.play = false;
                if (managed_control_) {
                    managed_control_->Control().Cancel("source_timeout");
                    managed_cancelled_ = true;
                    sparse_human_exit_hold_requested_.store(true, std::memory_order_release);
                    operator_state.start = false;
                }
                std::cout << "[Sparse timing] HOLD: source timeout; press Enter after recovery" << std::endl;
            }
        }
        if (sparse_timing_options_.buffered && now - sparse_timing_last_log_ >= 1.0) {
            sparse_timing_last_log_ = now;
            const auto v = sparse_time_buffer_.Stats(now);
            if (v.packets) {
                std::cout << "[Sparse timing] samples=" << v.samples << " coverage_ms=" << v.coverage_ms
                          << " age_ms=" << v.age_ms << " underruns=" << v.underruns
                          << " rejected=" << v.rejected << " holds=" << v.holds << std::endl;
                if (sparse_timing_log_) sparse_timing_log_ << now << ',' << v.packets << ','
                    << v.sample_interval_ms << ',' << v.receive_interval_ms << ',' << v.coverage_ms << ','
                    << v.age_ms << ',' << v.samples << ',' << v.underruns << ',' << v.duplicates << ','
                    << v.rejected << ',' << v.resets << ',' << v.holds << ',' << v.relative_clock << ','
                    << v.holding << std::endl;
            }
        }
    }
    SparseTimingOptions sparse_timing_options_;
    mutable std::mutex sparse_timing_mutex_;
    mutable SparseTimeBuffer sparse_time_buffer_;
    mutable SparseSourceTimeout sparse_source_timeout_;
    bool sparse_timing_metadata_seen_ = false;
    mutable bool sparse_timing_hold_requested_ = false, sparse_timing_timeout_reported_ = false;
    std::ofstream sparse_timing_log_;
    double sparse_timing_last_log_ = 0;
    double buffered_receive_time_ = 0;
    bool warned_missing_sparse_timing_ = false;

    /// Reset the streamed motion buffer, merger state, and protocol version.
    /// Called on construction, when toggling ZMQ mode, and on safety reset.
    bool ResetStreamedMotion(bool clear_timeout = true) {
        {
            std::lock_guard<std::mutex> lock(sparse_timing_mutex_);
            // A concurrent control-tick timeout must survive automatic protocol
            // resets. Only an explicit operator reset/re-enable clears it.
            CheckSparseTimeout(SparseMonotonicNow());
            if (!clear_timeout && SparseTimeoutExpired()) return false;
            sparse_time_buffer_.Reset();
            sparse_source_timeout_.Reset();
            sparse_timing_metadata_seen_ = false;
            sparse_timing_timeout_reported_ = false;
            sparse_timing_hold_requested_ = false;
            has_sparse_human_control_ = false;
            sparse_human_window_.SetData({});
        }
        motion_merger_.Reset();
        active_protocol_version_ = -1;  // Reset protocol version tracking
        awaiting_protocol_reestablish_ = false;
        // v6 has to be cleared here too, or an operator stop leaves the direct
        // session latched on: the window buffer is never age-gated, so the
        // controller would keep tracking the last body-frame target forever.
        has_sparse_direct_control_ = false;
        sparse_direct_window_.SetData({});
        // Update legacy fields for backward compatibility
        streamed_motion_ = std::make_shared<MotionSequence>();
        streamed_motion_->name = "streamed";
        streamed_motion_->ReserveCapacity(15000, 29, 1, 1, 0, 0); // max 15k frames, 29 joints, 1 body, 1 quat
        stream_window_start_ = 0;
        data_timestamp_.reset();
        last_receive_time_.reset();
        return true;
    }
    
    /// Outcome of DecodeIntoMotionSequence().
    struct DecodeResult {
        std::shared_ptr<MotionSequence> motion;  ///< Merged motion (nullptr on failure / version change).
        int window_start = 0;                     ///< Global frame index of motion[0].
        int frame_offset_adjustment = 0;          ///< Subtract from current_frame for window shift.
        bool did_catchup_reset = false;            ///< True → caller should reset playback to frame 0.
        int frame_step = 1;                        ///< Detected stride between frame indices.
        int protocol_version = 0;                  ///< Protocol version from the message (1, 2, or 3).
        std::vector<double> token_data;            ///< Token data from the message.
        /// The publisher changed protocol version mid-session; nothing else in
        /// this result is meaningful. Explicit because the alternative — reading
        /// it off "version 4 with empty token_data" — is ambiguous with a
        /// genuinely empty token frame, and that ambiguity silently defeated
        /// allow_protocol_switch_ in the v3→v4 direction.
        bool protocol_changed = false;
        bool has_sparse_window = false;            ///< Valid protocol-v5 sparse window was stored.
        bool established_new_protocol = false;     ///< First valid packet in this ZMQ session.
    };
    
    /**
     * @brief Decode buffered network data into a new MotionSequence.
     *
     * Called from handle_input() (with data_mutex_ held) whenever `has_new_data_`
     * is true.  This method:
     *  1. Parses the buffered JSON header to determine field indices and dtypes.
     *  2. Validates required fields for the detected protocol version.
     *  3. Decodes binary buffers into typed C++ containers (joint_pos, body_quat, …).
     *  4. Delegates to StreamedMotionMerger::MergeIncomingData() for sliding-window logic.
     *  5. Sets encoder mode on the resulting motion based on protocol version.
     *  6. Updates VR / hand-joint buffers if the corresponding optional fields are present.
     *
     * @param current_playback_frame  Current playback cursor in the old motion.
     * @param old_motion              Previous streamed motion (for window overlap).
     * @param old_window_start        Global frame index of old_motion[0].
     * @param heading_state_buffer    Heading buffer (for heading_increment field).
     * @return DecodeResult describing the merged motion and playback adjustments.
     */
    DecodeResult DecodeIntoMotionSequence(int current_playback_frame, 
                                          std::shared_ptr<MotionSequence> old_motion,
                                          int old_window_start,
                                          DataBuffer<HeadingState>& heading_state_buffer) {
        DecodeResult result;
        if (buffered_buffers_.empty()) {
            std::cerr << "[ZMQEndpointInterface] No buffered buffers" << std::endl;
            return result;
        }
        
        // Track timing between decode calls
        uint64_t decode_start_time = std::chrono::steady_clock::now().time_since_epoch().count() / 1000000; // milliseconds
        
        // Check protocol version
        int protocol_version = buffered_header_.version;
        if constexpr (DEBUG_LOGGING) {
            std::cout << "[ZMQEndpointInterface] Protocol version: " << protocol_version << std::endl;
        }
        
        // Find expected fields by name (including frame_index for alignment)
        int joint_pos_idx = -1, joint_vel_idx = -1, body_quat_idx = -1, frame_index_idx = -1, smpl_joints_idx = -1, smpl_pose_idx = -1;
        int left_hand_joints_idx = -1, right_hand_joints_idx = -1, catch_up_idx = -1;
        int token_state_idx = -1;  // Protocol v4: token-only streaming
        int sparse_position_idx = -1, sparse_orientation_idx = -1;  // Protocol v5
        // Protocol v6: body-frame encoder target, already placed by the sender.
        int sparse_target_pos_b_idx = -1, sparse_target_ori_b_idx = -1;
        int sparse_pelvis_ori_b_idx = -1;
        int heading_increment_idx = -1;
        int timestamp_monotonic_idx = -1;
        // VR 3-point tracking fields (optional)
        int vr_position_idx = -1, vr_orientation_idx = -1, vr_compliance_idx = -1;
        
        for (size_t i = 0; i < buffered_header_.fields.size(); ++i) {
            const auto& f = buffered_header_.fields[i];
            if (f.name == "joint_pos") joint_pos_idx = static_cast<int>(i);
            else if (f.name == "joint_vel") joint_vel_idx = static_cast<int>(i);
            else if (f.name == "body_quat_w" || f.name == "body_quat") body_quat_idx = static_cast<int>(i);
            else if (f.name == "frame_index" || f.name == "last_smpl_global_frames") frame_index_idx = static_cast<int>(i);
            else if (f.name == "smpl_joints") smpl_joints_idx = static_cast<int>(i);
            else if (f.name == "smpl_pose") smpl_pose_idx = static_cast<int>(i);
            else if (f.name == "left_hand_joints") left_hand_joints_idx = static_cast<int>(i);
            else if (f.name == "right_hand_joints") right_hand_joints_idx = static_cast<int>(i);
            else if (f.name == "catch_up") catch_up_idx = static_cast<int>(i);
            else if (f.name == "token_state") token_state_idx = static_cast<int>(i);
            else if (f.name == "sparse_position") sparse_position_idx = static_cast<int>(i);
            else if (f.name == "sparse_orientation") sparse_orientation_idx = static_cast<int>(i);
            else if (f.name == "sparse_target_pos_b") sparse_target_pos_b_idx = static_cast<int>(i);
            else if (f.name == "sparse_target_ori_b") sparse_target_ori_b_idx = static_cast<int>(i);
            else if (f.name == "sparse_pelvis_ori_b") sparse_pelvis_ori_b_idx = static_cast<int>(i);
            else if (f.name == "heading_increment") heading_increment_idx = static_cast<int>(i);
            else if (f.name == "timestamp_monotonic") timestamp_monotonic_idx = static_cast<int>(i);
            // VR 3-point tracking fields
            else if (f.name == "vr_position") vr_position_idx = static_cast<int>(i);
            else if (f.name == "vr_orientation") vr_orientation_idx = static_cast<int>(i);
            else if (f.name == "vr_compliance") vr_compliance_idx = static_cast<int>(i);
        }

        // ===== PROTOCOL VERSION 6: body-frame sparse encoder target =====
        //
        // The sender has already placed the target in the robot's body frame, so
        // there is no window to relocate, no heading alignment to apply, and no
        // session state to keep. The controller adds only the two
        // forward-kinematics error terms, which it recomputes every control tick
        // -- that is what keeps a ~9 Hz sender from staling them.
        //
        // Fields are named rather than one flat 180 so a shape mistake fails
        // here, loudly, instead of arriving as a transposed limb.
        if (protocol_version == 6) {
            if (active_protocol_version_ != -1 && active_protocol_version_ != protocol_version) {
                result.protocol_version = protocol_version;
                result.protocol_changed = true;
                return result;
            }

            if (sparse_target_pos_b_idx < 0 || sparse_target_ori_b_idx < 0
                || sparse_pelvis_ori_b_idx < 0 || frame_index_idx < 0) {
                LOG(ERROR) << "Protocol v6 requires sparse_target_pos_b, "
                              "sparse_target_ori_b, sparse_pelvis_ori_b and frame_index";
                return result;
            }

            const auto& pos_field = buffered_header_.fields[static_cast<std::size_t>(sparse_target_pos_b_idx)];
            const auto& ori_field = buffered_header_.fields[static_cast<std::size_t>(sparse_target_ori_b_idx)];
            const auto& pelvis_field = buffered_header_.fields[static_cast<std::size_t>(sparse_pelvis_ori_b_idx)];
            const auto& frame_field = buffered_header_.fields[static_cast<std::size_t>(frame_index_idx)];
            const auto& pos_buffer = buffered_buffers_[static_cast<std::size_t>(sparse_target_pos_b_idx)];
            const auto& ori_buffer = buffered_buffers_[static_cast<std::size_t>(sparse_target_ori_b_idx)];
            const auto& pelvis_buffer = buffered_buffers_[static_cast<std::size_t>(sparse_pelvis_ori_b_idx)];
            const auto& frame_buffer = buffered_buffers_[static_cast<std::size_t>(frame_index_idx)];

            if (pos_field.dtype != "f32" || ori_field.dtype != "f32"
                || pelvis_field.dtype != "f32" || frame_field.dtype != "i64"
                || pos_field.shape.size() != 3 || ori_field.shape.size() != 3
                || pelvis_field.shape.size() != 2 || frame_field.shape.size() != 1
                || pos_field.shape[0] != SparseDirectWindow::kFrames
                || pos_field.shape[1] != SparseDirectWindow::kNumPoints
                || pos_field.shape[2] != 3
                || ori_field.shape[0] != SparseDirectWindow::kFrames
                || ori_field.shape[1] != SparseDirectWindow::kNumEndEffectors
                || ori_field.shape[2] != 6
                || pelvis_field.shape[0] != SparseDirectWindow::kFrames
                || pelvis_field.shape[1] != 6) {
                LOG(ERROR) << "Protocol v6 field dtype/shape mismatch";
                return result;
            }

            if (pos_buffer.size() != SparseDirectWindow::kTargetPosDim * sizeof(float)
                || ori_buffer.size() != SparseDirectWindow::kTargetOriDim * sizeof(float)
                || pelvis_buffer.size() != SparseDirectWindow::kPelvisOriDim * sizeof(float)
                || frame_buffer.size() < sizeof(std::int64_t)) {
                LOG(ERROR) << "Protocol v6 buffer size mismatch";
                return result;
            }

            const bool needs_swap = buffered_header_.NeedsByteSwap();
            SparseDirectWindow window;

            auto read_block = [&](const std::vector<std::uint8_t>& buffer, double* out,
                                  std::size_t count, const char* what) {
                for (std::size_t i = 0; i < count; ++i) {
                    float value;
                    std::memcpy(&value, buffer.data() + i * sizeof(float), sizeof(float));
                    if (needs_swap) value = byte_swap(value);
                    if (!std::isfinite(value)) {
                        LOG(ERROR) << "Protocol v6 " << what << " contains NaN or Inf";
                        return false;
                    }
                    out[i] = static_cast<double>(value);
                }
                return true;
            };

            if (!read_block(pos_buffer, window.target_pos_b.data(),
                            SparseDirectWindow::kTargetPosDim, "sparse_target_pos_b")
                || !read_block(ori_buffer, window.target_ori_b.data(),
                               SparseDirectWindow::kTargetOriDim, "sparse_target_ori_b")
                || !read_block(pelvis_buffer, window.pelvis_ori_b.data(),
                               SparseDirectWindow::kPelvisOriDim, "sparse_pelvis_ori_b")) {
                return result;
            }

            // Reject rot6d that was never projected onto the rotation manifold.
            // The tolerance floor is the wire itself -- these are float32, so
            // even an exactly orthonormalized rotation only arrives orthonormal
            // to about 1e-7. The ceiling is what a sender that skipped the step
            // looks like: a 10k-step checkpoint measured ~8e-3 off.
            auto rows_orthonormal = [](const double* rot6d) {
                const double n0 = std::sqrt(rot6d[0] * rot6d[0] + rot6d[1] * rot6d[1]
                                            + rot6d[2] * rot6d[2]);
                const double n1 = std::sqrt(rot6d[3] * rot6d[3] + rot6d[4] * rot6d[4]
                                            + rot6d[5] * rot6d[5]);
                const double dot = rot6d[0] * rot6d[3] + rot6d[1] * rot6d[4]
                                 + rot6d[2] * rot6d[5];
                constexpr double kTolerance = 1e-2;
                return std::abs(n0 - 1.0) <= kTolerance && std::abs(n1 - 1.0) <= kTolerance
                    && std::abs(dot) <= kTolerance;
            };
            for (std::size_t i = 0; i < SparseDirectWindow::kTargetOriDim; i += 6) {
                if (!rows_orthonormal(&window.target_ori_b[i])) {
                    LOG(ERROR) << "Protocol v6 sparse_target_ori_b is not orthonormal; "
                                  "the sender did not project its rot6d prediction";
                    return result;
                }
            }
            for (std::size_t i = 0; i < SparseDirectWindow::kPelvisOriDim; i += 6) {
                if (!rows_orthonormal(&window.pelvis_ori_b[i])) {
                    LOG(ERROR) << "Protocol v6 sparse_pelvis_ori_b is not orthonormal";
                    return result;
                }
            }

            std::int64_t frame_index;
            std::memcpy(&frame_index, frame_buffer.data(), sizeof(std::int64_t));
            if (needs_swap) frame_index = byte_swap(frame_index);
            window.frame_index = frame_index;
            window.valid = true;

            sparse_direct_window_.SetData(window);
            has_sparse_direct_control_ = true;
            result.established_new_protocol = active_protocol_version_ == -1;
            active_protocol_version_ = protocol_version;
            result.protocol_version = 6;
            result.has_sparse_window = true;
            return result;
        }

        // ===== PROTOCOL VERSION 5: H-prime Sparse Human Window =====
        if (protocol_version == 5) {
            if (active_protocol_version_ != -1 && active_protocol_version_ != protocol_version) {
                result.protocol_version = protocol_version;
                result.protocol_changed = true;
                return result;
            }

            if (sparse_position_idx < 0 || sparse_orientation_idx < 0 || frame_index_idx < 0) {
                LOG(ERROR) << "Protocol v5 requires sparse_position, sparse_orientation, and frame_index";
                return result;
            }

            const auto& position_field = buffered_header_.fields[static_cast<std::size_t>(sparse_position_idx)];
            const auto& orientation_field = buffered_header_.fields[static_cast<std::size_t>(sparse_orientation_idx)];
            const auto& frame_field = buffered_header_.fields[static_cast<std::size_t>(frame_index_idx)];
            const auto& position_buffer = buffered_buffers_[static_cast<std::size_t>(sparse_position_idx)];
            const auto& orientation_buffer = buffered_buffers_[static_cast<std::size_t>(sparse_orientation_idx)];
            const auto& frame_buffer = buffered_buffers_[static_cast<std::size_t>(frame_index_idx)];

            if (position_field.dtype != "f32" || orientation_field.dtype != "f32"
                || frame_field.dtype != "i64"
                || position_field.shape.size() != 3 || orientation_field.shape.size() != 3
                || frame_field.shape.size() != 1
                || position_field.shape[1] != SparseHumanWindow::kNumPoints
                || position_field.shape[2] != 3
                || orientation_field.shape[1] != SparseHumanWindow::kNumPoints
                || orientation_field.shape[2] != 4
                || position_field.shape[0] != orientation_field.shape[0]
                || position_field.shape[0] != frame_field.shape[0]
                || position_field.shape[0] < SparseHumanWindow::kMinFrames) {
                LOG(ERROR) << "Protocol v5 field dtype/shape mismatch";
                return result;
            }

            const std::size_t num_frames = position_field.shape[0];
            const std::size_t num_points = num_frames * SparseHumanWindow::kNumPoints;
            if (position_buffer.size() != num_points * 3 * sizeof(float)
                || orientation_buffer.size() != num_points * 4 * sizeof(float)
                || frame_buffer.size() != num_frames * sizeof(std::int64_t)) {
                LOG(ERROR) << "Protocol v5 buffer size mismatch";
                return result;
            }

            const bool needs_swap = buffered_header_.NeedsByteSwap();
            SparseHumanWindow window;
            window.positions.resize(num_points);
            window.orientations.resize(num_points);
            window.frame_indices.resize(num_frames);

            for (std::size_t i = 0; i < num_points; ++i) {
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    float value;
                    std::memcpy(&value, position_buffer.data() + (i * 3 + axis) * sizeof(float), sizeof(float));
                    if (needs_swap) value = byte_swap(value);
                    if (!std::isfinite(value)) {
                        LOG(ERROR) << "Protocol v5 position contains NaN or Inf";
                        return result;
                    }
                    window.positions[i][axis] = static_cast<double>(value);
                }

                double norm_squared = 0.0;
                for (std::size_t component = 0; component < 4; ++component) {
                    float value;
                    std::memcpy(&value, orientation_buffer.data() + (i * 4 + component) * sizeof(float), sizeof(float));
                    if (needs_swap) value = byte_swap(value);
                    if (!std::isfinite(value)) {
                        LOG(ERROR) << "Protocol v5 orientation contains NaN or Inf";
                        return result;
                    }
                    window.orientations[i][component] = static_cast<double>(value);
                    norm_squared += static_cast<double>(value) * static_cast<double>(value);
                }
                if (norm_squared < 1e-12) {
                    LOG(ERROR) << "Protocol v5 orientation contains a zero quaternion";
                    return result;
                }
                const double inverse_norm = 1.0 / std::sqrt(norm_squared);
                for (double& component : window.orientations[i]) {
                    component *= inverse_norm;
                }
            }

            for (std::size_t i = 0; i < num_frames; ++i) {
                std::int64_t value;
                std::memcpy(&value, frame_buffer.data() + i * sizeof(std::int64_t), sizeof(std::int64_t));
                if (needs_swap) value = byte_swap(value);
                if (i > 0 && value != window.frame_indices[i - 1] + 1) {
                    LOG(ERROR) << "Protocol v5 frame_index must be contiguous and increasing";
                    return result;
                }
                window.frame_indices[i] = value;
            }

            std::lock_guard<std::mutex> timing_lock(sparse_timing_mutex_);
            const bool monitor_legacy = !sparse_timing_options_.buffered &&
                sparse_timing_options_.source_timeout_ms > 0;
            const bool has_timing_fields = std::any_of(
                buffered_header_.fields.begin(), buffered_header_.fields.end(),
                [](const auto& field) {
                    return field.name == "sparse_sample_time" || field.name == "sparse_sample_id" ||
                           field.name == "sparse_session_id" || field.name == "sparse_clock_id";
                });
            if (sparse_timing_options_.buffered ||
                (monitor_legacy && (has_timing_fields || sparse_timing_metadata_seen_))) {
                SparseWindowTiming timing;
                auto read = [&](const char* name, const char* dtype, auto& values) {
                    int found = -1;
                    for (std::size_t i = 0; i < buffered_header_.fields.size(); ++i) {
                        if (buffered_header_.fields[i].name != name) continue;
                        if (found >= 0) return false;
                        found = static_cast<int>(i);
                    }
                    if (found < 0) return false;
                    const auto& field = buffered_header_.fields[found];
                    const auto& bytes = buffered_buffers_[found];
                    if (field.dtype != dtype || field.shape != std::vector<std::size_t>{values.size()} ||
                        bytes.size() != values.size()*sizeof(values[0])) return false;
                    for (std::size_t i=0;i<values.size();++i) {
                        std::memcpy(&values[i], bytes.data()+i*sizeof(values[0]), sizeof(values[0]));
                        if (needs_swap) values[i] = byte_swap(values[i]);
                    }
                    return true;
                };
                std::array<std::int64_t, 1> clock{};
                if (!read("sparse_sample_time", "f64", timing.times) ||
                    !read("sparse_sample_id", "i64", timing.ids) ||
                    !read("sparse_session_id", "i64", timing.session) ||
                    !read("sparse_clock_id", "i64", clock)) {
                    if (!warned_missing_sparse_timing_) {
                        LOG(ERROR) << "V5 requires complete timing metadata for buffered or a timed session; "
                                      "partial metadata and removal of established timing are rejected";
                        warned_missing_sparse_timing_ = true;
                    }
                    return result;
                }
                timing.clock = clock[0];
                if (!sparse_time_buffer_.Push(window, timing, buffered_receive_time_)) return result;
                sparse_timing_metadata_seen_ = true;
            }
            // Untimed old replay/sender packets retain their original windows;
            // only fully validated V5 reception refreshes their watchdog. Timed
            // live sources additionally expire on real sample age, so repeated
            // packets cannot disguise a stopped acquisition device.
            if (monitor_legacy) sparse_source_timeout_.Observe(buffered_receive_time_);
            CheckSparseTimeout(SparseMonotonicNow());
            if (SparseTimeoutExpired()) return result;
            sparse_human_window_.SetData(window);
            has_sparse_human_control_ = true;
            result.established_new_protocol = active_protocol_version_ == -1;
            active_protocol_version_ = protocol_version;
            result.protocol_version = 5;
            result.has_sparse_window = true;
            return result;
        }
        
        // ===== PROTOCOL VERSION 4: Token-Only Streaming (check first, has different requirements) =====
        if (protocol_version == 4) {
            LOG(INFO) << "[Token Debug] Entering Protocol v4 token-only streaming mode";

            // Token-only mode - no motion data, just tokens for the policy
            if (token_state_idx < 0) {
                LOG(ERROR) << "[Token Debug] Version 4 missing required field 'token_state'";
                std::cerr << "[ZMQEndpointInterface] Version 4 missing required field 'token_state'" << std::endl;
                return result;
            }

            LOG(INFO) << "[Token Debug] token_state field found at index: " << token_state_idx;

            // Check protocol version before decoding token_state
            if (active_protocol_version_ == -1) {
                // First message - establish protocol version
                active_protocol_version_ = protocol_version;
                LOG(INFO) << "[Token Debug] Protocol version " << active_protocol_version_ << " established (first message)";
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Protocol version " << active_protocol_version_ << " established" << std::endl;
                }
            } else if (active_protocol_version_ != protocol_version) {
                // Protocol version changed - this is an error
                LOG(ERROR) << "[Token Debug] Protocol version changed from " << active_protocol_version_
                          << " to " << protocol_version << " (this is an error!)";
                std::cerr << "[ZMQEndpointInterface] ERROR: Protocol version changed from "
                        << active_protocol_version_ << " to " << protocol_version << std::endl;
                result.protocol_version = protocol_version;  // Signal the change to caller
                result.protocol_changed = true;
                return result;
            }

            // Decode token_state field
            const auto& token_field = buffered_header_.fields[static_cast<size_t>(token_state_idx)];
            const auto& token_buf = buffered_buffers_[static_cast<size_t>(token_state_idx)];

            LOG(INFO) << "[Token Debug] token_field.dtype: " << token_field.dtype
                     << ", buffer size: " << token_buf.size() << " bytes";

            // Calculate token dimension from shape
            size_t token_dim = 1;
            std::stringstream shape_str;
            shape_str << "[";
            for (size_t i = 0; i < token_field.shape.size(); ++i) {
                if (i > 0) shape_str << ", ";
                shape_str << token_field.shape[i];
                token_dim *= token_field.shape[i];
            }
            shape_str << "]";

            LOG(INFO) << "[Token Debug] token_field.shape: " << shape_str.str()
                     << " → total token_dim: " << token_dim;

            std::vector<double> token_data(token_dim);
            bool needs_swap = buffered_header_.NeedsByteSwap();

            LOG(INFO) << "[Token Debug] Byte swap needed: " << (needs_swap ? "YES" : "NO");

            if (token_field.dtype == "f32") {
                LOG(INFO) << "[Token Debug] Decoding as f32 (float32)";
                for (size_t i = 0; i < token_dim; ++i) {
                    float val;
                    std::memcpy(&val, token_buf.data() + i * sizeof(float), sizeof(float));
                    if (needs_swap) val = byte_swap(val);
                    token_data[i] = static_cast<double>(val);
                }
                LOG(INFO) << "[Token Debug] Successfully decoded " << token_dim << " f32 tokens";
                LOG(INFO) << "[Token Debug] First 5 tokens: ["
                         << token_data[0] << ", "
                         << (token_dim > 1 ? std::to_string(token_data[1]) : "N/A") << ", "
                         << (token_dim > 2 ? std::to_string(token_data[2]) : "N/A") << ", "
                         << (token_dim > 3 ? std::to_string(token_data[3]) : "N/A") << ", "
                         << (token_dim > 4 ? std::to_string(token_data[4]) : "N/A") << "]";
            } else if (token_field.dtype == "f64") {
                LOG(INFO) << "[Token Debug] Decoding as f64 (float64)";
                for (size_t i = 0; i < token_dim; ++i) {
                    double val;
                    std::memcpy(&val, token_buf.data() + i * sizeof(double), sizeof(double));
                    if (needs_swap) val = byte_swap(val);
                    token_data[i] = val;
                }
                LOG(INFO) << "[Token Debug] Successfully decoded " << token_dim << " f64 tokens";
                LOG(INFO) << "[Token Debug] First 5 tokens: ["
                         << token_data[0] << ", "
                         << (token_dim > 1 ? std::to_string(token_data[1]) : "N/A") << ", "
                         << (token_dim > 2 ? std::to_string(token_data[2]) : "N/A") << ", "
                         << (token_dim > 3 ? std::to_string(token_data[3]) : "N/A") << ", "
                         << (token_dim > 4 ? std::to_string(token_data[4]) : "N/A") << "]";
            } else {
                LOG(ERROR) << "[Token Debug] Unsupported dtype: '" << token_field.dtype
                          << "' for token_state (only f32 and f64 are supported)";
                std::cerr << "[ZMQEndpointInterface] Version 4: unsupported dtype '" << token_field.dtype << "' for token_state" << std::endl;
                return result;
            }
            
            // Log for debugging (show first token value and frame info if available)
            std::string frame_info = "";
            if (frame_index_idx >= 0) {
                const auto& frame_idx_field = buffered_header_.fields[static_cast<size_t>(frame_index_idx)];
                const auto& frame_idx_buf = buffered_buffers_[static_cast<size_t>(frame_index_idx)];
                if (frame_idx_field.dtype == "i64" && frame_idx_buf.size() >= sizeof(int64_t)) {
                    int64_t frame_val;
                    std::memcpy(&frame_val, frame_idx_buf.data(), sizeof(int64_t));
                    if (needs_swap) frame_val = byte_swap(frame_val);
                    frame_info = ", frame_index: " + std::to_string(frame_val);
                } else if (frame_idx_field.dtype == "i64" && frame_idx_buf.size() > sizeof(int64_t)) {
                    // Chunk mode: show range
                    int num_frames = frame_idx_buf.size() / sizeof(int64_t);
                    int64_t first_frame, last_frame;
                    std::memcpy(&first_frame, frame_idx_buf.data(), sizeof(int64_t));
                    std::memcpy(&last_frame, frame_idx_buf.data() + (num_frames - 1) * sizeof(int64_t), sizeof(int64_t));
                    if (needs_swap) {
                        first_frame = byte_swap(first_frame);
                        last_frame = byte_swap(last_frame);
                    }
                    frame_info = ", frames: " + std::to_string(first_frame) + " to " + std::to_string(last_frame) 
                               + " (chunk_size: " + std::to_string(num_frames) + ")";
                }
            }
            std::cout << "[ZMQEndpointInterface] Protocol v4: Received " << token_dim
                      << "D token (latent action), tokens[0]=" << token_data[0] << frame_info << std::endl;

            LOG(INFO) << "[Token Debug] === TOKEN RECEPTION SUMMARY ===";
            LOG(INFO) << "[Token Debug] Protocol version: v4";
            LOG(INFO) << "[Token Debug] Token dimension: " << token_dim;
            LOG(INFO) << "[Token Debug] Token dtype: " << token_field.dtype;
            // Log all token values
            std::ostringstream token_all;
            token_all << "[";
            for (size_t i = 0; i < token_data.size(); ++i) {
                if (i > 0) token_all << ", ";
                token_all << token_data[i];
            }
            token_all << "]";
            LOG(WARNING) << "[Token Debug] All token values (" << token_data.size() << " total): " << token_all.str();
            LOG(INFO) << "[Token Debug] Frame info: " << (frame_info.empty() ? "No frame_index" : frame_info);
            LOG(INFO) << "[Token Debug] Moving token_data to result.token_data";

            // Store tokens in the external token state buffer (inherited from InputInterface)
            result.token_data = std::move(token_data);

            LOG(INFO) << "[Token Debug] Token data stored in result, size: " << result.token_data.size();
            LOG(INFO) << "[Token Debug] === END TOKEN RECEPTION ===";
            
            // Decode hand joint positions if present (7 DOF joint values) - same as protocol v2/v3
            bool has_left_hand_joints = (left_hand_joints_idx >= 0);
            bool has_right_hand_joints = (right_hand_joints_idx >= 0);
            auto [has_left_hand_v4, left_hand_joint_values] = GetHandPose(true);
            auto [has_right_hand_v4, right_hand_joint_values] = GetHandPose(false);
            
            if (has_left_hand_joints) {
                const auto& left_hand_field = buffered_header_.fields[left_hand_joints_idx];
                const auto& left_hand_buf = buffered_buffers_[left_hand_joints_idx];
                
                // Validate shape: expect [7] or [N, 7] (for chunks, use first frame)
                int num_hand_joints = 0;
                if (left_hand_field.shape.size() == 1 && left_hand_field.shape[0] == 7) {
                    num_hand_joints = 7;
                } else if (left_hand_field.shape.size() == 2 && left_hand_field.shape[1] == 7) {
                    num_hand_joints = 7;
                }
                
                if (num_hand_joints == 7) {
                    // Decode 7 joint values (from first frame if chunked [N, 7])
                    if (left_hand_field.dtype == "f32") {
                        for (int j = 0; j < 7; ++j) {
                            float val;
                            std::memcpy(&val, left_hand_buf.data() + j * sizeof(float), sizeof(float));
                            if (needs_swap) val = byte_swap(val);
                            left_hand_joint_values[j] = static_cast<double>(val);
                        }
                    } else if (left_hand_field.dtype == "f64") {
                        for (int j = 0; j < 7; ++j) {
                            double val;
                            std::memcpy(&val, left_hand_buf.data() + j * sizeof(double), sizeof(double));
                            if (needs_swap) val = byte_swap(val);
                            left_hand_joint_values[j] = val;
                        }
                    }
                } else {
                    std::cerr << "[ZMQEndpointInterface] Protocol v4: Invalid left_hand_joints shape" << std::endl;
                    has_left_hand_joints = false;
                }
            }
            
            if (has_right_hand_joints) {
                const auto& right_hand_field = buffered_header_.fields[right_hand_joints_idx];
                const auto& right_hand_buf = buffered_buffers_[right_hand_joints_idx];
                
                // Validate shape: expect [7] or [N, 7] (for chunks, use first frame)
                int num_hand_joints = 0;
                if (right_hand_field.shape.size() == 1 && right_hand_field.shape[0] == 7) {
                    num_hand_joints = 7;
                } else if (right_hand_field.shape.size() == 2 && right_hand_field.shape[1] == 7) {
                    num_hand_joints = 7;
                }
                
                if (num_hand_joints == 7) {
                    // Decode 7 joint values (from first frame if chunked [N, 7])
                    if (right_hand_field.dtype == "f32") {
                        for (int j = 0; j < 7; ++j) {
                            float val;
                            std::memcpy(&val, right_hand_buf.data() + j * sizeof(float), sizeof(float));
                            if (needs_swap) val = byte_swap(val);
                            right_hand_joint_values[j] = static_cast<double>(val);
                        }
                    } else if (right_hand_field.dtype == "f64") {
                        for (int j = 0; j < 7; ++j) {
                            double val;
                            std::memcpy(&val, right_hand_buf.data() + j * sizeof(double), sizeof(double));
                            if (needs_swap) val = byte_swap(val);
                            right_hand_joint_values[j] = val;
                        }
                    }
                } else {
                    std::cerr << "[ZMQEndpointInterface] Protocol v4: Invalid right_hand_joints shape" << std::endl;
                    has_right_hand_joints = false;
                }
            }
            
            // Set hand joints if present
            if (has_left_hand_joints || has_right_hand_joints) {
                has_hand_joints_ = true;
                
                if (has_left_hand_joints) {
                    left_hand_joint_.SetData(left_hand_joint_values);
                    if constexpr (DEBUG_LOGGING) {
                        std::cout << "[ZMQEndpointInterface] Protocol v4: Left hand joints set: [";
                        for (int j = 0; j < 7; ++j) {
                            if (j > 0) std::cout << ", ";
                            std::cout << std::fixed << std::setprecision(4) << left_hand_joint_values[j];
                        }
                        std::cout << "]" << std::endl;
                    }
                }
                
                if (has_right_hand_joints) {
                    right_hand_joint_.SetData(right_hand_joint_values);
                    if constexpr (DEBUG_LOGGING) {
                        std::cout << "[ZMQEndpointInterface] Protocol v4: Right hand joints set: [";
                        for (int j = 0; j < 7; ++j) {
                            if (j > 0) std::cout << ", ";
                            std::cout << std::fixed << std::setprecision(4) << right_hand_joint_values[j];
                        }
                        std::cout << "]" << std::endl;
                    }
                }
            }
            
            // Return success with protocol version but no motion (token-only)
            result.protocol_version = 4;
            return result;
        }
        
        // Validate required fields based on protocol version (for motion protocols v1/v2/v3)
        // body_quat and frame_index are required for motion protocols
        if (body_quat_idx < 0) {
            std::cerr << "[ZMQEndpointInterface] Missing required field 'body_quat' (or 'body_quat_w')" << std::endl;
            return result;
        }
        
        if (frame_index_idx < 0) {
            std::cerr << "[ZMQEndpointInterface] Missing required field 'frame_index' (or 'last_smpl_global_frames')" << std::endl;
            return result;
        }
        
        if (protocol_version == 2 || protocol_version == 3) {
            // Version 2/3: require smpl_joints, smpl_pose (joint_pos/joint_vel optional for v2, required for v3)
            if (smpl_joints_idx < 0) {
                std::cerr << "[ZMQEndpointInterface] Version " << protocol_version
                          << " missing required field 'smpl_joints' " << std::endl;
                return result;
            }
            if (smpl_pose_idx < 0) {
                std::cerr << "[ZMQEndpointInterface] Version " << protocol_version
                          << " missing required field 'smpl_pose'" << std::endl;
                return result;
            }
            if (protocol_version == 3) {
                // Version 3 additionally requires joint_pos and joint_vel
                if (joint_pos_idx < 0 ) {
                    std::cerr << "[ZMQEndpointInterface] Version 3 missing required field 'joint_pos'" << std::endl;
                    return result;
                }
                if (joint_vel_idx < 0) {
                    std::cerr << "[ZMQEndpointInterface] Version 3 missing required field 'joint_vel'" << std::endl;
                    return result;
                }
            }
        } else if (protocol_version == 1) {
            // Version 1: requires joint_pos and joint_vel (smpl_joints optional)
            if (joint_pos_idx < 0 || joint_vel_idx < 0) {
                std::cerr << "[ZMQEndpointInterface] Version 1 missing required fields (joint_pos, joint_vel)" << std::endl;
                return result;
            }
        } else {
            // Protocol v4 is handled above, before body_quat/frame_index validation
            std::cerr << "[ZMQEndpointInterface] Unsupported protocol version: " << protocol_version << std::endl;
            return result;
        }
        
        // Determine num_frames and num_joints from available fields
        int num_frames = 0;
        int num_joints = 0;
        
        // Get num_frames from the primary required field for each version
        if (protocol_version == 2 || protocol_version == 3) {
            // Version 2/3: Get num_frames from smpl_joints (required)
            const auto& smpl_field = buffered_header_.fields[smpl_joints_idx];
            if (smpl_field.shape.size() < 2) {
                std::cerr << "[ZMQEndpointInterface] Invalid smpl_joints shape" << std::endl;
                return result;
            }
            int num_frames_smpl = static_cast<int>(smpl_field.shape[0]);
            if (num_frames_smpl <= 0) {
                std::cerr << "[ZMQEndpointInterface] Invalid number of frames from smpl_joints: " << num_frames_smpl << std::endl;
                return result;
            }

            // For version 3, also validate that joint_pos has consistent frame count
            if (protocol_version == 3) {
                const auto& joint_pos_field = buffered_header_.fields[joint_pos_idx];
                if (joint_pos_field.shape.size() != 2) {
                    std::cerr << "[ZMQEndpointInterface] Version 3 has invalid joint_pos shape (expected [N, num_joints])" << std::endl;
                    return result;
                }
                const auto& joint_vel_field = buffered_header_.fields[joint_vel_idx];
                if (joint_vel_field.shape.size() != 2) {
                    std::cerr << "[ZMQEndpointInterface] Version 3 has invalid joint_vel shape (expected [N, num_joints])" << std::endl;
                    return result;
                }
                int num_frames_joint = static_cast<int>(joint_pos_field.shape[0]);
                if (num_frames_joint != num_frames_smpl) {
                    std::cerr << "[ZMQEndpointInterface] Version 3 frame count mismatch between smpl_joints (" 
                              << num_frames_smpl << ") and joint_pos (" << num_frames_joint << ")" << std::endl;
                    return result;
                }
                int num_frames_joint_vel = static_cast<int>(joint_vel_field.shape[0]);
                if (num_frames_joint_vel != num_frames_smpl) {
                    std::cerr << "[ZMQEndpointInterface] Version 3 frame count mismatch between smpl_joints (" 
                              << num_frames_smpl << ") and joint_vel (" << num_frames_joint_vel << ")" << std::endl;
                    return result;
                }
            }
            num_frames = num_frames_smpl;
        } else if (protocol_version == 1) {
            // Version 1: Get num_frames from joint_pos (required)
            const auto& joint_pos_field = buffered_header_.fields[joint_pos_idx];
            if (joint_pos_field.shape.size() != 2) {
                std::cerr << "[ZMQEndpointInterface] Invalid joint_pos shape" << std::endl;
                return result;
            }
            const auto& joint_vel_field = buffered_header_.fields[joint_vel_idx];
            if (joint_vel_field.shape.size() != 2) {
                std::cerr << "[ZMQEndpointInterface] Invalid joint_vel shape" << std::endl;
                return result;
            }
            num_frames = static_cast<int>(joint_pos_field.shape[0]);
            if (num_frames != static_cast<int>(joint_vel_field.shape[0])) {
                std::cerr << "[ZMQEndpointInterface] Frame count mismatch between joint_pos and joint_vel" << std::endl;
                return result;
            }
        }
        
        if (num_frames <= 0) {
            std::cerr << "[ZMQEndpointInterface] Invalid number of frames: " << num_frames << std::endl;
            return result;
        }
        
        // Get num_joints if joint data is present
        if (joint_pos_idx >= 0 && joint_vel_idx >= 0) {
            const auto& joint_pos_field = buffered_header_.fields[joint_pos_idx];
            const auto& joint_vel_field = buffered_header_.fields[joint_vel_idx];
            
            // Validate shapes: expect [N, num_joints]
            if (joint_pos_field.shape.size() == 2 && joint_vel_field.shape.size() == 2) {
                num_joints = static_cast<int>(joint_pos_field.shape[1]);
                if (num_joints <= 0) {
                    std::cerr << "[ZMQEndpointInterface] Invalid number of joints: " << num_joints << std::endl;
                    return result;
                }
            }
        }
        
        bool needs_swap = buffered_header_.NeedsByteSwap();
        
        // ===== STEP 1: Decode all incoming data into temporary buffers =====
        
        // Decode joint positions and velocities if present
        std::vector<std::vector<double>> decoded_joint_pos;
        std::vector<std::vector<double>> decoded_joint_vel;
        bool has_joint_data = (joint_pos_idx >= 0 && joint_vel_idx >= 0 && num_joints > 0);
        
        if (has_joint_data) {
            // Decode joint positions
            decoded_joint_pos.resize(num_frames, std::vector<double>(num_joints));
            const auto& joint_pos_field = buffered_header_.fields[joint_pos_idx];
            const auto& pos_buf = buffered_buffers_[joint_pos_idx];
            if (joint_pos_field.dtype == "f32") {
                for (int frame = 0; frame < num_frames; ++frame) {
                    for (int joint = 0; joint < num_joints; ++joint) {
                        float val;
                        std::memcpy(&val, pos_buf.data() + (frame * num_joints + joint) * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        decoded_joint_pos[frame][joint] = static_cast<double>(val);
                    }
                }
            } else if (joint_pos_field.dtype == "f64") {
                for (int frame = 0; frame < num_frames; ++frame) {
                    for (int joint = 0; joint < num_joints; ++joint) {
                        double val;
                        std::memcpy(&val, pos_buf.data() + (frame * num_joints + joint) * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        decoded_joint_pos[frame][joint] = val;
                    }
                }
            }
            
            // Decode joint velocities
            decoded_joint_vel.resize(num_frames, std::vector<double>(num_joints));
            const auto& joint_vel_field = buffered_header_.fields[joint_vel_idx];
            const auto& vel_buf = buffered_buffers_[joint_vel_idx];
            if (joint_vel_field.dtype == "f32") {
                for (int frame = 0; frame < num_frames; ++frame) {
                    for (int joint = 0; joint < num_joints; ++joint) {
                        float val;
                        std::memcpy(&val, vel_buf.data() + (frame * num_joints + joint) * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        decoded_joint_vel[frame][joint] = static_cast<double>(val);
                    }
                }
            } else if (joint_vel_field.dtype == "f64") {
                for (int frame = 0; frame < num_frames; ++frame) {
                    for (int joint = 0; joint < num_joints; ++joint) {
                        double val;
                        std::memcpy(&val, vel_buf.data() + (frame * num_joints + joint) * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        decoded_joint_vel[frame][joint] = val;
                    }
                }
            }
        }
        
        // Decode body quaternions (required for both versions)
        // Support shapes: [N, num_quat_bodies, 4] or [N, 4] for single body
        const auto& quat_field = buffered_header_.fields[body_quat_idx];
        const auto& quat_buf = buffered_buffers_[body_quat_idx];
        
        // Determine number of quaternion bodies from shape
        int num_quat_bodies = 1;
        if (quat_field.shape.size() == 3) {
            num_quat_bodies = static_cast<int>(quat_field.shape[1]);
        } else if (quat_field.shape.size() == 2) {
            num_quat_bodies = 1;
        }
        
        // Decode quaternions: [frame][body][xyzw]
        std::vector<std::vector<std::array<double, 4>>> decoded_body_quat(num_frames);
        for (int frame = 0; frame < num_frames; ++frame) {
            decoded_body_quat[frame].resize(num_quat_bodies, {1.0, 0.0, 0.0, 0.0});
        }
        
        int quat_stride = num_quat_bodies * 4;
        
        if (quat_field.dtype == "f32") {
            for (int frame = 0; frame < num_frames; ++frame) {
                for (int body = 0; body < num_quat_bodies; ++body) {
                    for (int q = 0; q < 4; ++q) {
                        float val;
                        std::memcpy(&val, quat_buf.data() + (frame * quat_stride + body * 4 + q) * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        decoded_body_quat[frame][body][q] = static_cast<double>(val);
                    }
                }
            }
        } else if (quat_field.dtype == "f64") {
            for (int frame = 0; frame < num_frames; ++frame) {
                for (int body = 0; body < num_quat_bodies; ++body) {
                    for (int q = 0; q < 4; ++q) {
                        double val;
                        std::memcpy(&val, quat_buf.data() + (frame * quat_stride + body * 4 + q) * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        decoded_body_quat[frame][body][q] = val;
                    }
                }
            }
        }
        
        if constexpr (DEBUG_LOGGING) {
            std::cout << "[ZMQEndpointInterface] Decoded body quaternions: " << num_quat_bodies << " bodies per frame" << std::endl;
        }
        
        // Decode SMPL joints if present
        // Expected shape: [N, num_smpl_joints, 3] or [N, 3] for single joint
        std::vector<std::vector<std::array<double, 3>>> decoded_smpl_joints; // [frame][joint][xyz]
        int num_smpl_joints = 0;
        bool has_smpl_joints = (smpl_joints_idx >= 0);
        
        if (has_smpl_joints) {
            const auto& smpl_field = buffered_header_.fields[smpl_joints_idx];
            const auto& smpl_buf = buffered_buffers_[smpl_joints_idx];
            
            // Determine shape: [N, num_smpl_joints, 3] or [N, 3]
            if (smpl_field.shape.size() == 3) {
                num_smpl_joints = static_cast<int>(smpl_field.shape[1]);
            } else if (smpl_field.shape.size() == 2) {
                num_smpl_joints = 1;
            } else {
                std::cerr << "[ZMQEndpointInterface] Invalid smpl_joints shape dimensions: " 
                          << smpl_field.shape.size() << std::endl;
                has_smpl_joints = false; // Invalid shape, skip decoding
            }
            
            if (has_smpl_joints && num_smpl_joints > 0) {
                decoded_smpl_joints.resize(num_frames);
                
                int stride = num_smpl_joints * 3;
                
                if (smpl_field.dtype == "f32") {
                    for (int frame = 0; frame < num_frames; ++frame) {
                        decoded_smpl_joints[frame].resize(num_smpl_joints);
                        for (int joint = 0; joint < num_smpl_joints; ++joint) {
                            for (int xyz = 0; xyz < 3; ++xyz) {
                                float val;
                                std::memcpy(&val, smpl_buf.data() + (frame * stride + joint * 3 + xyz) * sizeof(float), sizeof(float));
                                if (needs_swap) val = byte_swap(val);
                                decoded_smpl_joints[frame][joint][xyz] = static_cast<double>(val);
                            }
                        }
                    }
                } else if (smpl_field.dtype == "f64") {
                    for (int frame = 0; frame < num_frames; ++frame) {
                        decoded_smpl_joints[frame].resize(num_smpl_joints);
                        for (int joint = 0; joint < num_smpl_joints; ++joint) {
                            for (int xyz = 0; xyz < 3; ++xyz) {
                                double val;
                                std::memcpy(&val, smpl_buf.data() + (frame * stride + joint * 3 + xyz) * sizeof(double), sizeof(double));
                                if (needs_swap) val = byte_swap(val);
                                decoded_smpl_joints[frame][joint][xyz] = val;
                            }
                        }
                    }
                }
                
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Decoded smpl_joints: " << num_frames 
                              << " frames, " << num_smpl_joints << " joints" << std::endl;
                }
            }
        }
        
        // Decode SMPL poses if present
        // Expected shape: [N, num_poses, 3] or [N, 3] for single pose
        std::vector<std::vector<std::array<double, 3>>> decoded_smpl_pose; // [frame][pose][xyz]
        int num_smpl_poses = 0;
        bool has_smpl_pose = (smpl_pose_idx >= 0);
        
        if (has_smpl_pose) {
            const auto& smpl_pose_field = buffered_header_.fields[smpl_pose_idx];
            const auto& smpl_pose_buf = buffered_buffers_[smpl_pose_idx];
            
            // Determine shape: [N, num_poses, 3] or [N, 3]
            if (smpl_pose_field.shape.size() == 3) {
                num_smpl_poses = static_cast<int>(smpl_pose_field.shape[1]);
            } else if (smpl_pose_field.shape.size() == 2) {
                num_smpl_poses = 1;
            } else {
                std::cerr << "[ZMQEndpointInterface] Invalid smpl_pose shape dimensions: " 
                          << smpl_pose_field.shape.size() << std::endl;
                has_smpl_pose = false; // Invalid shape, skip decoding
            }
            
            if (has_smpl_pose && num_smpl_poses > 0) {
                decoded_smpl_pose.resize(num_frames);
                
                int stride = num_smpl_poses * 3;
                
                if (smpl_pose_field.dtype == "f32") {
                    for (int frame = 0; frame < num_frames; ++frame) {
                        decoded_smpl_pose[frame].resize(num_smpl_poses);
                        for (int pose = 0; pose < num_smpl_poses; ++pose) {
                            for (int xyz = 0; xyz < 3; ++xyz) {
                                float val;
                                std::memcpy(&val, smpl_pose_buf.data() + (frame * stride + pose * 3 + xyz) * sizeof(float), sizeof(float));
                                if (needs_swap) val = byte_swap(val);
                                decoded_smpl_pose[frame][pose][xyz] = static_cast<double>(val);
                            }
                        }
                    }
                } else if (smpl_pose_field.dtype == "f64") {
                    for (int frame = 0; frame < num_frames; ++frame) {
                        decoded_smpl_pose[frame].resize(num_smpl_poses);
                        for (int pose = 0; pose < num_smpl_poses; ++pose) {
                            for (int xyz = 0; xyz < 3; ++xyz) {
                                double val;
                                std::memcpy(&val, smpl_pose_buf.data() + (frame * stride + pose * 3 + xyz) * sizeof(double), sizeof(double));
                                if (needs_swap) val = byte_swap(val);
                                decoded_smpl_pose[frame][pose][xyz] = val;
                            }
                        }
                    }
                }
                
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Decoded smpl_pose: " << num_frames 
                              << " frames, " << num_smpl_poses << " poses" << std::endl;
                }
            }
        }
        
        // Decode hand joint positions if present (7 DOF joint values)
        bool has_left_hand_joints = (left_hand_joints_idx >= 0);
        bool has_right_hand_joints = (right_hand_joints_idx >= 0);
        auto [has_left_hand, left_hand_joint_values] = GetHandPose(true);
        auto [has_right_hand, right_hand_joint_values] = GetHandPose(false);
        
        if (has_left_hand_joints) {
            const auto& left_hand_field = buffered_header_.fields[left_hand_joints_idx];
            const auto& left_hand_buf = buffered_buffers_[left_hand_joints_idx];
            
            // Validate shape: expect [7] or [1, 7]
            int num_hand_joints = 0;
            if (left_hand_field.shape.size() == 1 && left_hand_field.shape[0] == 7) {
                num_hand_joints = 7;
            } else if (left_hand_field.shape.size() == 2 && left_hand_field.shape[1] == 7) {
                num_hand_joints = 7;
            }
            
            if (num_hand_joints == 7) {
                // Decode 7 joint values
                if (left_hand_field.dtype == "f32") {
                    for (int j = 0; j < 7; ++j) {
                        float val;
                        std::memcpy(&val, left_hand_buf.data() + j * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        left_hand_joint_values[j] = static_cast<double>(val);
                    }
                } else if (left_hand_field.dtype == "f64") {
                    for (int j = 0; j < 7; ++j) {
                        double val;
                        std::memcpy(&val, left_hand_buf.data() + j * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        left_hand_joint_values[j] = val;
                    }
                }
                
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Decoded left_hand_joints: [";
                    for (int j = 0; j < 7; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(4) << left_hand_joint_values[j];
                    }
                    std::cout << "]" << std::endl;
                }
            } else {
                std::cerr << "[ZMQEndpointInterface] Invalid left_hand_joints shape" << std::endl;
                has_left_hand_joints = false;
            }
        }
        
        if (has_right_hand_joints) {
            const auto& right_hand_field = buffered_header_.fields[right_hand_joints_idx];
            const auto& right_hand_buf = buffered_buffers_[right_hand_joints_idx];
            
            // Validate shape: expect [7] or [1, 7]
            int num_hand_joints = 0;
            if (right_hand_field.shape.size() == 1 && right_hand_field.shape[0] == 7) {
                num_hand_joints = 7;
            } else if (right_hand_field.shape.size() == 2 && right_hand_field.shape[1] == 7) {
                num_hand_joints = 7;
            }
            
            if (num_hand_joints == 7) {
                // Decode 7 joint values
                if (right_hand_field.dtype == "f32") {
                    for (int j = 0; j < 7; ++j) {
                        float val;
                        std::memcpy(&val, right_hand_buf.data() + j * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        right_hand_joint_values[j] = static_cast<double>(val);
                    }
                } else if (right_hand_field.dtype == "f64") {
                    for (int j = 0; j < 7; ++j) {
                        double val;
                        std::memcpy(&val, right_hand_buf.data() + j * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        right_hand_joint_values[j] = val;
                    }
                }
                
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Decoded right_hand_joints: [";
                    for (int j = 0; j < 7; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(4) << right_hand_joint_values[j];
                    }
                    std::cout << "]" << std::endl;
                }
            } else {
                std::cerr << "[ZMQEndpointInterface] Invalid right_hand_joints shape" << std::endl;
                has_right_hand_joints = false;
            }
        }
        
        // ===== Decode VR 3-point tracking data if present =====
        // VR 3-point format:
        //   vr_position: 9 doubles (left wrist xyz, right wrist xyz, head xyz) - REQUIRED for VR mode
        //   vr_orientation: 12 doubles (left quat wxyz, right quat wxyz, head quat wxyz) - optional
        //   vr_compliance: 3 doubles (left_arm, right_arm, head compliance) - optional
        bool has_vr_position = (vr_position_idx >= 0);
        bool has_vr_orientation = (vr_orientation_idx >= 0);
        bool has_vr_compliance = (vr_compliance_idx >= 0);
        
        // Default values for VR 3-point (from InputInterface defaults)
        std::array<double, 9> vr_position_values = {
            0.0903,  0.1615, -0.2411,   // left wrist xyz
            0.1280, -0.1522, -0.2461,   // right wrist xyz
            0.0241, -0.0081,  0.4028    // head xyz
        };
        std::array<double, 12> vr_orientation_values = {
            0.7295,  0.3145,  0.5533, -0.2506,   // left quat (w,x,y,z)
            0.7320, -0.2639,  0.5395,  0.3217,   // right quat (w,x,y,z)
            0.9991,  0.011,   0.0402, -0.0002    // head quat (w,x,y,z)
        };
        std::array<double, 3> vr_compliance_values = GetVR3PointCompliance();  // Use keyboard-controlled compliance
        
        if (has_vr_position) {
            const auto& vr_pos_field = buffered_header_.fields[vr_position_idx];
            const auto& vr_pos_buf = buffered_buffers_[vr_position_idx];
            
            // Validate shape: expect [9] or [1, 9] or [3, 3]
            size_t total_elements = 1;
            for (auto dim : vr_pos_field.shape) total_elements *= dim;
            
            if (total_elements == 9) {
                if (vr_pos_field.dtype == "f32") {
                    for (int j = 0; j < 9; ++j) {
                        float val;
                        std::memcpy(&val, vr_pos_buf.data() + j * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        vr_position_values[j] = static_cast<double>(val);
                    }
                } else if (vr_pos_field.dtype == "f64") {
                    for (int j = 0; j < 9; ++j) {
                        double val;
                        std::memcpy(&val, vr_pos_buf.data() + j * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        vr_position_values[j] = val;
                    }
                }
                
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Decoded vr_position: [";
                    for (int j = 0; j < 9; ++j) {
                        if (j > 0) std::cout << ", ";
                        if (j == 3 || j == 6) std::cout << " | ";
                        std::cout << std::fixed << std::setprecision(4) << vr_position_values[j];
                    }
                    std::cout << "]" << std::endl;
                }
            } else {
                std::cerr << "[ZMQEndpointInterface] Invalid vr_position shape (expected 9 elements, got " 
                          << total_elements << ")" << std::endl;
                has_vr_position = false;
            }
        }
        
        if (has_vr_orientation) {
            const auto& vr_orient_field = buffered_header_.fields[vr_orientation_idx];
            const auto& vr_orient_buf = buffered_buffers_[vr_orientation_idx];
            
            // Validate shape: expect [12] or [1, 12] or [3, 4]
            size_t total_elements = 1;
            for (auto dim : vr_orient_field.shape) total_elements *= dim;
            
            if (total_elements == 12) {
                if (vr_orient_field.dtype == "f32") {
                    for (int j = 0; j < 12; ++j) {
                        float val;
                        std::memcpy(&val, vr_orient_buf.data() + j * sizeof(float), sizeof(float));
                        if (needs_swap) val = byte_swap(val);
                        vr_orientation_values[j] = static_cast<double>(val);
                    }
                } else if (vr_orient_field.dtype == "f64") {
                    for (int j = 0; j < 12; ++j) {
                        double val;
                        std::memcpy(&val, vr_orient_buf.data() + j * sizeof(double), sizeof(double));
                        if (needs_swap) val = byte_swap(val);
                        vr_orientation_values[j] = val;
                    }
                }
                
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Decoded vr_orientation: [";
                    for (int j = 0; j < 12; ++j) {
                        if (j > 0) std::cout << ", ";
                        if (j == 4 || j == 8) std::cout << " | ";
                        std::cout << std::fixed << std::setprecision(4) << vr_orientation_values[j];
                    }
                    std::cout << "]" << std::endl;
                }
            } else {
                std::cerr << "[ZMQEndpointInterface] Invalid vr_orientation shape (expected 12 elements, got " 
                          << total_elements << ")" << std::endl;
                has_vr_orientation = false;
            }
        }
        
        // Note: vr_compliance from ZMQ is intentionally IGNORED
        // We always use the keyboard-controlled compliance values (g/h/b/v keys)
        // This keeps compliance control consistent across all input modes
        if (has_vr_compliance) {
            if constexpr (DEBUG_LOGGING) {
                std::cout << "[ZMQEndpointInterface] vr_compliance field present but IGNORED (using keyboard-controlled values instead)" << std::endl;
            }
        }
        
        // ===== STEP 2: Decode frame indices =====
        // Note: The merger will calculate frame_step and incoming_frame_start internally
        std::vector<int64_t> frame_indices;
        
        if (frame_index_idx >= 0) {
            const auto& frame_idx_field = buffered_header_.fields[frame_index_idx];
            const auto& frame_idx_buf = buffered_buffers_[frame_index_idx];
            
            if constexpr (DEBUG_LOGGING) {
                std::cout << "[ZMQEndpointInterface] Raw message field '" << frame_idx_field.name 
                          << "' (dtype=" << frame_idx_field.dtype << ", size=" << frame_idx_buf.size() << " bytes)" << std::endl;
            }
            
            if (frame_idx_field.dtype == "i32") {
                int num_indices = frame_idx_buf.size() / sizeof(int32_t);
                frame_indices.resize(num_indices);
                
                for (int i = 0; i < num_indices; ++i) {
                    int32_t val;
                    std::memcpy(&val, frame_idx_buf.data() + i * sizeof(int32_t), sizeof(int32_t));
                    if (needs_swap) val = byte_swap(val);
                    frame_indices[i] = val;
                }
            } else if (frame_idx_field.dtype == "i64") {
                int num_indices = frame_idx_buf.size() / sizeof(int64_t);
                frame_indices.resize(num_indices);
                
                for (int i = 0; i < num_indices; ++i) {
                    int64_t val;
                    std::memcpy(&val, frame_idx_buf.data() + i * sizeof(int64_t), sizeof(int64_t));
                    if (needs_swap) val = byte_swap(val);
                    frame_indices[i] = val;
                }
            }
            
            // Print frame indices for protocol v3 (SMPL actions) — verbose only
            // (this fires on every message; see logs/teleop_latency_*.csv instead).
            if (verbose_ && protocol_version == 3 && !frame_indices.empty()) {
                if (frame_indices.size() == 1) {
                    std::cout << "[ZMQEndpointInterface] Protocol v3: Received SMPL action (single) - frame_index: "
                              << frame_indices[0] << std::endl;
                } else {
                    std::cout << "[ZMQEndpointInterface] Protocol v3: Received SMPL action (chunk) - frames: "
                              << frame_indices[0] << " to " << frame_indices.back()
                              << ", chunk_size: " << frame_indices.size() << std::endl;
                }
            }
        }

        // Optional: decode heading_increment (single scalar, f32 or f64)
        if (heading_increment_idx >= 0) {
          double heading_increment = 0.0;
          const auto& dh_buf = buffered_buffers_[heading_increment_idx];
          const auto& dh_field = buffered_header_.fields[heading_increment_idx];
          if (dh_field.dtype == "f32") {
            float val = 0.0f;
            if (dh_buf.size() >= sizeof(float)) {
              std::memcpy(&val, dh_buf.data(), sizeof(float));
              if (needs_swap) val = byte_swap(val);
              heading_increment = static_cast<double>(val);
            }
          } else { // f64 or default
            double val = 0.0;
            if (dh_buf.size() >= sizeof(double)) {
              std::memcpy(&val, dh_buf.data(), sizeof(double));
              if (needs_swap) val = byte_swap(val);
              heading_increment = val;
            }
          }

          auto current_heading_state = heading_state_buffer.GetDataWithTime().data;
          HeadingState current_state =
            current_heading_state ? *current_heading_state : HeadingState();

          // Add increment to current heading
          heading_state_buffer.SetData(
              HeadingState(
                current_state.init_base_quat,
                current_state.delta_heading + heading_increment));
        }

        // Optional: decode monotonic timestamp (single scalar, f64)
        if (timestamp_monotonic_idx >= 0) {
          double timestamp_monotonic = 0.0;
          const auto& ts_buf = buffered_buffers_[timestamp_monotonic_idx];
          const auto& ts_field = buffered_header_.fields[timestamp_monotonic_idx];
          if (ts_field.dtype == "f64") {
            double val = 0.0;
            if (ts_buf.size() >= sizeof(double)) {
              std::memcpy(&val, ts_buf.data(), sizeof(double));
              if (needs_swap) val = byte_swap(val);
              timestamp_monotonic = val;
            }
          }
          if (is_localhost_)
          {
            auto duration_monotonic = std::chrono::duration<double>(timestamp_monotonic);
            auto time_point_monotonic = std::chrono::steady_clock::time_point(
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(duration_monotonic));
            data_timestamp_ = time_point_monotonic;
          }
        }

        // ===== Decode catch_up field if present =====
        // Default: catch_up = true (use MAX_GAP_FRAMES)
        // If catch_up = false: allow infinite delays (set max_gap_frames to very large value)
        bool catch_up_enabled = true; // Default to true if field not present
        if (catch_up_idx >= 0) {
            const auto& catch_up_field = buffered_header_.fields[catch_up_idx];
            const auto& catch_up_buf = buffered_buffers_[catch_up_idx];
            
            // Decode boolean value (support bool, i32, i64, u8)
            if (catch_up_field.dtype == "bool" || catch_up_field.dtype == "u8") {
                uint8_t val = 0;
                if (catch_up_buf.size() >= sizeof(uint8_t)) {
                    std::memcpy(&val, catch_up_buf.data(), sizeof(uint8_t));
                    catch_up_enabled = (val != 0);
                }
            } else if (catch_up_field.dtype == "i32") {
                int32_t val = 0;
                if (catch_up_buf.size() >= sizeof(int32_t)) {
                    std::memcpy(&val, catch_up_buf.data(), sizeof(int32_t));
                    if (needs_swap) val = byte_swap(val);
                    catch_up_enabled = (val != 0);
                }
            } else if (catch_up_field.dtype == "i64") {
                int64_t val = 0;
                if (catch_up_buf.size() >= sizeof(int64_t)) {
                    std::memcpy(&val, catch_up_buf.data(), sizeof(int64_t));
                    if (needs_swap) val = byte_swap(val);
                    catch_up_enabled = (val != 0);
                }
            }
            
            if constexpr (DEBUG_LOGGING) {
                std::cout << "[ZMQEndpointInterface] catch_up field: " << (catch_up_enabled ? "true" : "false") << std::endl;
            }
        } else {
            if constexpr (DEBUG_LOGGING) {
                std::cout << "[ZMQEndpointInterface] catch_up field not present, using default: true" << std::endl;
            }
        }
        
        // ===== DEBUG: Print merged frame indices and decoded data =====
        if constexpr (DEBUG_LOGGING) {
            // Print first 20 frames (or all frames if fewer than 20)
            int print_frames = std::min(20, num_frames);
            
            std::cout << "[ZMQEndpointInterface] Decoded data (Version " << protocol_version << ", first " << print_frames << " frames";
            if (has_joint_data) std::cout << ", " << num_joints << " joints";
            if (has_smpl_joints) std::cout << ", " << num_smpl_joints << " smpl_joints";
            if (has_smpl_pose) std::cout << ", " << num_smpl_poses << " smpl_pose";
            std::cout << "):" << std::endl;
            
            for (int frame = 0; frame < print_frames; ++frame) {
                // Print frame index if available
                std::cout << "  Frame[" << frame << "]";
                if (frame < static_cast<int>(frame_indices.size())) {
                    std::cout << " (idx=" << frame_indices[frame] << ")";
                }
                
                // Print joint_pos and joint_vel if present
                if (has_joint_data && !decoded_joint_pos.empty() && !decoded_joint_vel.empty()) {
                    int print_joints = std::min(2, num_joints);
                    std::cout << " joint_pos: [";
                    for (int j = 0; j < print_joints; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(6) << decoded_joint_pos[frame][j];
                    }
                    std::cout << "], joint_vel: [";
                    for (int j = 0; j < print_joints; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(6) << decoded_joint_vel[frame][j];
                    }
                    std::cout << "]";
                }
                
                // Print body_quat (always present)
                std::cout << ", body_quat: [";
                int print_quat_bodies = std::min(2, static_cast<int>(decoded_body_quat[frame].size()));
                for (int b = 0; b < print_quat_bodies; ++b) {
                    if (b > 0) std::cout << "; ";
                    std::cout << "(";
                    for (int q = 0; q < 4; ++q) {
                        if (q > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(6) << decoded_body_quat[frame][b][q];
                    }
                    std::cout << ")";
                }
                std::cout << "]";
                
                // Print smpl_joints if present
                if (has_smpl_joints && frame < static_cast<int>(decoded_smpl_joints.size())) {
                    std::cout << ", smpl_joints: [";
                    int print_bodies = std::min(1, static_cast<int>(decoded_smpl_joints[frame].size()));
                    for (int b = 0; b < print_bodies; ++b) {
                        if (b > 0) std::cout << "; ";
                        std::cout << "(";
                        for (int xyz = 0; xyz < 3; ++xyz) {
                            if (xyz > 0) std::cout << ", ";
                            std::cout << std::fixed << std::setprecision(6) << decoded_smpl_joints[frame][b][xyz];
                        }
                        std::cout << ")";
                    }
                    std::cout << "]";
                }
                
                // Print smpl_pose if present
                if (has_smpl_pose && frame < static_cast<int>(decoded_smpl_pose.size())) {
                    std::cout << ", smpl_pose: [";
                    int print_poses = std::min(1, static_cast<int>(decoded_smpl_pose[frame].size()));
                    for (int p = 0; p < print_poses; ++p) {
                        if (p > 0) std::cout << "; ";
                        std::cout << "(";
                        for (int xyz = 0; xyz < 3; ++xyz) {
                            if (xyz > 0) std::cout << ", ";
                            std::cout << std::fixed << std::setprecision(6) << decoded_smpl_pose[frame][p][xyz];
                        }
                        std::cout << ")";
                    }
                    std::cout << "]";
                }
                
                std::cout << std::endl;
            }
        }
        
        // ===== STEP 3: Validate protocol version (application-specific) =====
        
        // Check protocol version before merging
        if (active_protocol_version_ == -1) {
            // First message - establish protocol version
            active_protocol_version_ = protocol_version;
            if constexpr (DEBUG_LOGGING) {
                std::cout << "[ZMQEndpointInterface] Protocol version " << active_protocol_version_ << " established" << std::endl;
            }
        } else if (active_protocol_version_ != protocol_version) {
            // Protocol version changed - this is an error
            std::cerr << "[ZMQEndpointInterface] ERROR: Protocol version changed from "
                      << active_protocol_version_ << " to " << protocol_version << std::endl;
            result.protocol_version = protocol_version;  // Signal the change to caller
            result.protocol_changed = true;
            return result;
        }
        
        // ===== STEP 4: Package decoded data and call StreamedMotionMerger =====
        
        // Prepare IncomingData structure for the merger
        StreamedMotionMerger::IncomingData incoming_data;
        incoming_data.joint_pos = std::move(decoded_joint_pos);
        incoming_data.joint_vel = std::move(decoded_joint_vel);
        incoming_data.body_quat = std::move(decoded_body_quat);
        incoming_data.smpl_joints = std::move(decoded_smpl_joints);
        incoming_data.smpl_pose = std::move(decoded_smpl_pose);
        incoming_data.frame_indices = std::move(frame_indices);
        incoming_data.protocol_version = protocol_version;
        incoming_data.catch_up_enabled = catch_up_enabled;
        incoming_data.num_frames = num_frames;
        incoming_data.num_joints = num_joints;
        incoming_data.num_quat_bodies = num_quat_bodies;
        incoming_data.num_smpl_joints = num_smpl_joints;
        incoming_data.num_smpl_poses = num_smpl_poses;
        
        // Call the reusable merger to handle sliding window logic
        auto merge_result = motion_merger_.MergeIncomingData(incoming_data, current_playback_frame);
        
        // Check for merge failure
        if (!merge_result.motion) {
            std::cerr << "[ZMQEndpointInterface] Failed to merge incoming data" << std::endl;
            return result;
        }
        
        // Convert MergeResult to DecodeResult
        if (active_protocol_version_ == 1) {
            merge_result.motion->SetEncodeMode(0);  // Protocol 1: joint-based
        } else if (active_protocol_version_ == 2 || active_protocol_version_ == 3) {
            // Protocol versions 2 and 3 both use encoder mode 2 (SMPL-based)
            merge_result.motion->SetEncodeMode(2);
        }
        result.motion = merge_result.motion;
        result.window_start = merge_result.window_start;
        result.frame_offset_adjustment = merge_result.frame_offset_adjustment;
        result.did_catchup_reset = merge_result.did_catchup_reset;
        result.frame_step = merge_result.frame_step;
        result.protocol_version = merge_result.protocol_version;
        
        // Handle hand joints: set hand joint values directly from decoded data
        if (has_left_hand_joints || has_right_hand_joints) {
            has_hand_joints_ = true;
            
            if (has_left_hand_joints) {
                left_hand_joint_.SetData(left_hand_joint_values);
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Left hand joints set: [";
                    for (int j = 0; j < 7; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(4) << left_hand_joint_values[j];
                    }
                    std::cout << "]" << std::endl;
                }
            }
            
            if (has_right_hand_joints) {
                right_hand_joint_.SetData(right_hand_joint_values);
                if constexpr (DEBUG_LOGGING) {
                    std::cout << "[ZMQEndpointInterface] Right hand joints set: [";
                    for (int j = 0; j < 7; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(4) << right_hand_joint_values[j];
                    }
                    std::cout << "]" << std::endl;
                }
            }
        }
        
        // Handle VR 3-point tracking: set buffers when vr_position is present
        // vr_position is required to enable VR mode; orientation uses default if not provided
        // compliance is ALWAYS from keyboard-controlled values (ignoring ZMQ data)
        if (has_vr_position) {
            vr_3point_position_.SetData(vr_position_values);
            vr_3point_orientation_.SetData(vr_orientation_values);
            if (has_vr_compliance) SetVR3PointCompliance(vr_compliance_values);
            has_vr_3point_control_ = true;
            
            if constexpr (DEBUG_LOGGING) {
                std::cout << "[ZMQEndpointInterface] VR 3-point tracking ENABLED:" << std::endl;
                std::cout << "  Position [L|R|H]: [";
                for (int j = 0; j < 9; ++j) {
                    if (j > 0) std::cout << ", ";
                    if (j == 3 || j == 6) std::cout << "| ";
                    std::cout << std::fixed << std::setprecision(4) << vr_position_values[j];
                }
                std::cout << "]" << std::endl;
                std::cout << "  Orientation [L|R|H]: [";
                for (int j = 0; j < 12; ++j) {
                    if (j > 0) std::cout << ", ";
                    if (j == 4 || j == 8) std::cout << "| ";
                    std::cout << std::fixed << std::setprecision(4) << vr_orientation_values[j];
                }
                std::cout << "]" << (has_vr_orientation ? "" : " (default)") << std::endl;
                if (has_vr_compliance) {
                    std::cout << "  Compliance [L,R,H]: [";
                    for (int j = 0; j < 3; ++j) {
                        if (j > 0) std::cout << ", ";
                        std::cout << std::fixed << std::setprecision(2) << vr_compliance_values[j];
                    }
                    std::cout << "] (keyboard-controlled)" << std::endl;
                }
            }
        }

        // log the decode interval and decode time
        uint64_t decode_end_time = std::chrono::steady_clock::now().time_since_epoch().count() / 1000000; // milliseconds
        if constexpr (DEBUG_LOGGING) {
            if (last_decode_time_ > 0) {
                uint64_t decode_time = decode_end_time - decode_start_time;
                uint64_t time_delta = decode_end_time - last_decode_time_;
                std::cout << "[ZMQEndpointInterface] Decode interval: " << time_delta << " ms, decode time: " << decode_time << " ms" << std::endl;
            }
        }
        last_decode_time_ = decode_end_time;

        return result;
    }
    
    /**
     * @brief ZMQ subscriber callback – invoked on the **background thread**.
     *
     * Copies the received header and buffer data into `buffered_header_` /
     * `buffered_buffers_` under `data_mutex_` and sets `has_new_data_` = true.
     * The actual decoding happens later on the main thread in handle_input().
     */
    void OnPoseDataReceived(
        const std::string& topic,
        const ZMQPackedMessageSubscriber::DecodedHeader& hdr,
        const std::vector<ZMQPackedMessageSubscriber::BufferView>& bufs) {
        
        std::lock_guard<std::mutex> lock(data_mutex_);
        
        // Print message received info
        if (verbose_ || hdr.version != 5) std::cout << "[ZMQEndpointInterface] Received ZMQ message - topic: '" << topic
                  << "', protocol_version: " << hdr.version 
                  << ", num_fields: " << hdr.fields.size() 
                  << ", total_size: " << bufs.size() << " buffers" << std::endl;
        
        // Buffer the received data for processing in handle_input (main thread)
        buffered_receive_time_ = SparseMonotonicNow();
        buffered_header_ = hdr;
        buffered_buffers_.clear();
        for (const auto& buf : bufs) {
            // Copy buffer data (BufferView is only valid during callback)
            std::vector<uint8_t> copied(static_cast<const uint8_t*>(buf.data),
                                       static_cast<const uint8_t*>(buf.data) + buf.size);
            buffered_buffers_.push_back(std::move(copied));
        }
        
        has_new_data_ = true;
        last_receive_time_ = std::chrono::steady_clock::now();
        receive_count_++;
    }
    
    // ------------------------------------------------------------------
    // Configuration
    // ------------------------------------------------------------------
    std::string host_;    ///< ZMQ server hostname.
    int port_;            ///< ZMQ server port.
    std::string topic_;   ///< ZMQ subscription topic.
    bool verbose_;        ///< Verbose logging flag.
    
    /// Background subscriber for the pose / motion topic.
    std::unique_ptr<ZMQPackedMessageSubscriber> subscriber_;
    
    struct termios old_termios_;  ///< Saved terminal state for restoration on destruction.
    
    // ------------------------------------------------------------------
    // Thread-safe data buffering (written by ZMQ subscriber thread, read by input thread)
    // ------------------------------------------------------------------
    mutable std::mutex data_mutex_;           ///< Guards the fields below.
    bool has_new_data_ = false;               ///< True when a new message is waiting to be decoded.
    ZMQPackedMessageSubscriber::DecodedHeader buffered_header_;  ///< Latest JSON header.
    std::vector<std::vector<uint8_t>> buffered_buffers_;         ///< Copied binary field data.
    
    // ------------------------------------------------------------------
    // Timing / diagnostics
    // ------------------------------------------------------------------
    bool is_localhost_ = true;         ///< True if host_ is localhost (for directly comparing timestamps)
    std::optional<std::chrono::steady_clock::time_point> data_timestamp_{};  ///< Timestamp of last received message from XR source
    std::optional<std::chrono::steady_clock::time_point> last_receive_time_{}; ///< Timestamp of last OnPoseDataReceived (ms, monotonic).
    uint64_t receive_count_ = 0;       ///< Total number of messages received.
    uint64_t last_decode_time_ = 0;    ///< Timestamp of last DecodeIntoMotionSequence call (ms).

    // ------------------------------------------------------------------
    // Teleop latency logging (per-merge CSV)
    // ------------------------------------------------------------------
    std::unique_ptr<TeleopLatencyLogger> latency_logger_;  ///< Writes logs/teleop_latency_*.csv.
    double last_log_mono_ms_ = 0.0;    ///< Monotonic time (ms) of the previous logged merge.

};

#endif // ZMQ_ENDPOINT_INTERFACE_HPP
