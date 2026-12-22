// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once

#include "input_interface.hpp"
#include "planner_keys.hpp"
#include "../control_server.hpp"
#include <fcntl.h>
#include <cstring>
#include <termios.h>

// Input-thread owner. Planner initialization never blocks operator STOP polling.
class ManagedPlannerInput : public InputInterface {
 public:
  explicit ManagedPlannerInput(std::string bind, const PlannerTuning& tuning = PlannerTuning{}) : bind_(std::move(bind)) {
    command_.Configure(tuning);
    tuning_=tuning;
    flags_ = fcntl(STDIN_FILENO, F_GETFL);
    if (flags_ >= 0) fcntl(STDIN_FILENO, F_SETFL, flags_ | O_NONBLOCK);
    terminal_ = tcgetattr(STDIN_FILENO, &saved_) == 0;
    if (terminal_) {
      auto raw = saved_;
      raw.c_lflag &= ~(ICANON | ECHO);
      tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    }
    type_ = InputType::KEYBOARD;
  }
  ~ManagedPlannerInput() override {
    if (terminal_) tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
    if (flags_ >= 0) fcntl(STDIN_FILENO, F_SETFL, flags_);
  }
  void UpdateWirelessRemote(const std::uint8_t* data, std::size_t size, bool fresh) override {
    remote_valid_ = fresh && data && size == 40;
    const std::uint16_t buttons = remote_valid_ ? data[2] | (std::uint16_t(data[3]) << 8) : 0;
    remote_edges_ = wireless_.Update(buttons, remote_valid_);
    if (remote_valid_) {
      constexpr std::size_t offsets[] = {4, 8, 12, 20}; // lx, rx, ry, ly
      for (std::size_t i = 0; i < axes_.size(); ++i) {
        float value;
        std::memcpy(&value, data + offsets[i], sizeof(value));
        if (!std::isfinite(value) || std::abs(value) > 1.f) { remote_valid_ = false; break; }
        raw_axes_[i] = std::abs(value) < .05f ? 0. : value;
        axes_[i] = .7 * axes_[i] + .3 * raw_axes_[i];
      }
    }
    if (!remote_valid_) { axes_ = {}; raw_axes_ = {}; }
  }
  void update() override {
    keys_.clear();
    char ch;
    while (keys_.size() < 128 && ReadStdinChar(ch)) keys_ += ch;
  }
  void handle_input(MotionDataReader& reader, std::shared_ptr<const MotionSequence>& motion,
      int& frame, OperatorState& op, bool& reheading, DataBuffer<HeadingState>&,
      bool has_planner, PlannerState& planner, DataBuffer<MovementState>& movement,
      std::mutex& mutex, bool&) override {
    try {
      if (!server_) server_ = std::make_unique<anchor::ControlServer>(bind_);
      auto& control = server_->Control();
      auto& protocol = server_->Protocol();
      const auto now = anchor::ControlSteadyNow();
      const auto phase = static_cast<anchor::ControlPhase>(op.control_phase.load());
      protocol.BeginCycle();
      const bool requested = control.RequestedRun();
      control.Observe(phase, op.policy_tick.load(), planner.enabled && planner.initialized, now);
      const bool permitted = op.start_permitted.load();
      if (permitted_ && *permitted_ != permitted) control.Cancel("readiness_changed");
      permitted_ = permitted;
      if (!permitted || !has_planner || CheckAndClearSafetyReset()) {
        control.Cancel("planner_not_ready");
        protocol.BlockStartThisCycle();
      }
      if (requested && !control.RequestedRun()) protocol.BlockStartThisCycle();
      if ((remote_mode_ && requested && !remote_valid_) || (remote_edges_.start && !remote_valid_)) {
        control.Cancel("remote_input_lost");
        protocol.BlockStartThisCycle();
      }
      // Stop/pause have priority over every start or movement in the same batch.
      if (op.stop || remote_edges_.stop || keys_.find_first_of("xX") != std::string::npos)
        protocol.LocalAction(anchor::ControlAction::Stop, now);
      else if (remote_edges_.pause || keys_.find_first_of("oO") != std::string::npos ||
               (keys_.find_first_of("\r\n") != std::string::npos && requested))
        protocol.LocalAction(anchor::ControlAction::Pause, now);
      else if (remote_edges_.start || keys_.find_first_of("]\r\n") != std::string::npos)
        protocol.LocalAction(anchor::ControlAction::Start, now);
      server_->Poll();
      if (!requested && control.RequestedRun()) {
        // The first START prepares standing, as in teleop; a later START runs the source.
        prepare_only_ = phase != anchor::ControlPhase::Policy;
        command_.Reset();
        remote_yaw_.Reset(); remote_time_=now;
        yaw_ = 0.; speed_ = .3; mode_ = 1; direction_ = {0., 0., 0.};
        remote_mode_ = remote_edges_.start;
        remote_neutral_ = false;
        axes_ = {};
        if (remote_mode_) mode_ = 1;
      }
      remote_edges_ = {};
      const bool enable = control.StreamEnabled() && !prepare_only_;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (planner.enabled != enable) {
          planner.enabled = enable;
          planner.initialized = false;
          op.play = false;
          direction_ = {0., 0., 0.};
          if (!enable) {
            motion = reader.GetMotionShared(reader.current_motion_index_);
            frame = 0;
            reheading = true;
            sparse_human_exit_hold_requested_ = true;
          }
        }
        if (enable && planner.initialized && motion && motion->name == "planner_motion") op.play = true;
      }
      if (enable) {
        command_.Feed(keys_, now);
        if (!remote_mode_) {
          yaw_ = command_.yaw;
          direction_ = command_.direction;
        }
        speed_ = command_.speed;
        mode_ = command_.mode;
      } else {
        command_.Reset();
        remote_yaw_.Reset(); remote_time_=now;
        direction_ = {0., 0., 0.};
      }
      if (enable && remote_mode_ && remote_valid_) {
        // Match inherited GamepadManager: left stick in eight directions,
        // relative to facing; right stick adjusts yaw with the same sign/gain.
        const bool neutral = std::all_of(raw_axes_.begin(), raw_axes_.end(), [](double v) { return v == 0.; });
        if (neutral) remote_neutral_ = true;
        direction_ = {0., 0., 0.};
        if (remote_neutral_) {
          if(tuning_.command_yaw_limits) {
            const double dt=now-remote_time_;
            const bool moving=raw_axes_[0]!=0. || raw_axes_[3]!=0.;
            const double limit=!moving && tuning_.command_inplace_yaw_rate_rad_s>0.
                ? tuning_.command_inplace_yaw_rate_rad_s : tuning_.command_yaw_rate_rad_s;
            if(dt>0. && dt<=.05)
              yaw_+=remote_yaw_.Step(keys_.find_first_of("rR` ")!=std::string::npos?0.:-raw_axes_[1],dt,limit,tuning_.command_yaw_acceleration_rad_s2);
            else remote_yaw_.Reset();
          } else if (std::abs(axes_[1]) > .05 || std::abs(axes_[2]) > .05) yaw_ -= .02 * axes_[1];
          if (raw_axes_[0] != 0. || raw_axes_[3] != 0.) {
            const double bin = M_PI / 4.;
            const double angle = std::round(std::atan2(axes_[3], axes_[0]) / bin) * bin - M_PI / 2. + yaw_;
            direction_ = {std::cos(angle), std::sin(angle), 0.};
          }
        }
        if (keys_.find_first_of("rR` ") != std::string::npos) direction_ = {0., 0., 0.};
      }
      remote_time_=now;
      const bool moving = direction_[0] != 0 || direction_[1] != 0;
      movement.SetData(MovementState(moving ? mode_ : 0, direction_,
          {std::cos(yaw_), std::sin(yaw_), 0.}, moving ? speed_ : -1., -1.));
      op.start = control.StartPolicyRequested();
      if (control.Stopped()) op.stop = true;
    } catch (const std::exception& e) {
      std::cerr << "[Managed planner] " << e.what() << std::endl;
      op.stop = true;
      op.start = false;
    }
  }
 private:
  PlannerKeys command_;
  PlannerTuning tuning_;
  PlannerYawCommand remote_yaw_;
  double remote_time_=0.;
  std::string bind_, keys_;
  std::unique_ptr<anchor::ControlServer> server_;
  std::optional<bool> permitted_;
  anchor::WirelessControlEdges wireless_{anchor::WirelessControlEdges::kR2, anchor::WirelessControlEdges::kL1};
  anchor::WirelessControlEdges::Edges remote_edges_;
  std::array<double, 4> axes_{}, raw_axes_{};
  bool remote_valid_ = false, remote_mode_ = false, remote_neutral_ = false;
  bool terminal_ = false, prepare_only_ = true;
  termios saved_{};
  int flags_ = -1, mode_ = 0;
  double yaw_ = 0., speed_ = .3;
  std::array<double, 3> direction_{0., 0., 0.};
};
