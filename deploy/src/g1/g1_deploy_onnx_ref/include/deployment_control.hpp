// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#ifndef ANCHOR_DEPLOYMENT_CONTROL_HPP
#define ANCHOR_DEPLOYMENT_CONTROL_HPP

#include <cstdint>
#include <string>

namespace anchor {

enum class ControlAction { Start, Pause, Eof, Stop, Prepare, SwitchMode, TogglePause, ArmOffline, DisarmOffline };
enum class ControlPhase { Init = 0, Ready = 1, Policy = 2, Stopped = 3 };
enum class DeploymentState { Init, Ready, Preparing, WaitSource, Tracking, Standing, Stopped };

struct ControlResult {
    bool accepted;
    std::string reason;
};

// Input-thread owned. Time and successful-policy count are supplied by the caller,
// so preparation and timeout behavior can be tested without DDS or inference.
class DeploymentControl {
public:
    static constexpr std::uint64_t kPreparationTicks = 50;
    static constexpr double kSourceWaitSeconds = 2.0;

    void EnableModeSwitching() { switching_ = true; planner_selected_ = true; }
    bool ModeSwitching() const { return switching_; }
    bool PlannerSelected() const { return switching_ && planner_selected_; }
    std::uint64_t ModeEpoch() const { return mode_epoch_; }

    void RequirePreparedStart(bool enabled) { require_prepared_start_ = enabled; }
    void RequireOfflineSelection(bool enabled) { offline_selection_required_ = enabled; }
    bool OfflineSelectionRequired() const { return offline_selection_required_; }
    bool OfflineArmed() const { return offline_armed_; }
    bool OfflineSelectionReady() const {
        return offline_selection_required_ && phase_ == ControlPhase::Policy &&
            state_ == DeploymentState::Standing && !requested_run_ &&
            (!offline_settling_ || (policy_tick_ >= offline_selection_tick_ &&
                                   policy_tick_ - offline_selection_tick_ >= kPreparationTicks));
    }

    void Observe(ControlPhase phase, std::uint64_t policy_tick, bool source_ready, double now) {
        phase_ = phase;
        policy_tick_ = policy_tick;
        if (state_ == DeploymentState::Stopped) return;
        if (phase == ControlPhase::Stopped) {
            Request(ControlAction::Stop, now);
            return;
        }
        if (!requested_run_) {
            source_ready_ = false;
            SetState(IdleState());
            return;
        }
        if (phase == ControlPhase::Init) {
            Cancel("control_not_ready");
            return;
        }
        if (phase != ControlPhase::Policy) {
            if (state_ != DeploymentState::Preparing) Cancel("control_left_policy");
            return;
        }
        if (state_ == DeploymentState::Preparing && policy_tick >= start_tick_ &&
            policy_tick - start_tick_ >= kPreparationTicks) {
            if (prepare_only_) {
                Cancel("preparation_complete");
                return;  // Live input must never turn automatic preparation into tracking.
            }
            wait_started_ = now;
            SetState(DeploymentState::WaitSource);
            return;  // Only a subsequent observation may report a newly received window.
        }
        if (state_ == DeploymentState::WaitSource) {
            if (now - wait_started_ >= kSourceWaitSeconds) {
                Cancel("source_wait_timeout");
            } else if (source_ready) {
                source_ready_ = true;
                SetState(DeploymentState::Tracking);
            }
        } else if (state_ == DeploymentState::Tracking && !source_ready) {
            Cancel("source_lost");
        }
    }

    ControlResult Request(ControlAction action, double /*now*/) {
        if (action == ControlAction::Stop) {
            requested_run_ = false;
            prepare_only_ = false;
            source_ready_ = false;
            SetState(DeploymentState::Stopped);
            return {true, "stop_requested"};
        }
        if (state_ == DeploymentState::Stopped) return {false, "stopped"};
        if (action == ControlAction::DisarmOffline) {
            if (!offline_selection_required_) return {false, "not_offline"};
            if (phase_ != ControlPhase::Policy) return {false, "standing_required"};
            offline_armed_ = false;
            offline_settling_ = true;
            offline_selection_tick_ = policy_tick_;
            Cancel("motion_selection");
            return {true, "motion_selection"};
        }
        if (action == ControlAction::ArmOffline) {
            if (!offline_selection_required_) return {false, "not_offline"};
            if (phase_ != ControlPhase::Policy || state_ != DeploymentState::Standing || requested_run_)
                return {false, "standing_required"};
            if (!OfflineSelectionReady()) return {false, "standing_settling"};
            if (!offline_armed_) { offline_armed_ = true; ++revision_; }
            return {true, "offline_ready"};
        }
        if (action == ControlAction::SwitchMode || action == ControlAction::TogglePause) {
            if (!switching_) return {false, "mode_switching_disabled"};
            if (phase_ != ControlPhase::Policy ||
                (prepare_only_ && action == ControlAction::SwitchMode))
                return {false, "prepare_required"};
            if (action == ControlAction::TogglePause && requested_run_)
                return Request(ControlAction::Pause, 0.);
            if (action == ControlAction::SwitchMode) {
                planner_selected_ = !planner_selected_;
                ++mode_epoch_;
                Cancel("mode_changed");
            }
            return Request(ControlAction::Start, 0.);
        }
        if (action == ControlAction::Pause || action == ControlAction::Eof) {
            Cancel(action == ControlAction::Eof ? "eof" : "pause_requested");
            return {true, last_reason_};
        }
        if (phase_ == ControlPhase::Init) return {false, "not_ready"};
        if (phase_ != ControlPhase::Ready && phase_ != ControlPhase::Policy)
            return {false, "not_ready"};
        if (action == ControlAction::Start && require_prepared_start_ && phase_ == ControlPhase::Ready)
            return {false, "prepare_required"};
        if (action == ControlAction::Start && offline_selection_required_ && !offline_armed_)
            return {false, "offline_not_ready"};
        if (action == ControlAction::Prepare && phase_ == ControlPhase::Policy &&
            state_ == DeploymentState::Standing && !requested_run_)
            return {true, "already_standing"};
        if (requested_run_) return {true, "already_requested"};
        requested_run_ = true;
        // The selected input is only a destination for a later start or switch.
        prepare_only_ = action == ControlAction::Prepare;
        source_ready_ = false;
        start_tick_ = policy_tick_;
        last_reason_ = prepare_only_ ? "prepare_requested" : "start_requested";
        SetState(DeploymentState::Preparing);
        return {true, last_reason_};
    }

    void Cancel(const std::string& reason) {
        if (state_ == DeploymentState::Stopped) return;
        requested_run_ = false;
        prepare_only_ = false;
        source_ready_ = false;
        last_reason_ = reason;
        // Even an already-standing PAUSE revokes a previously issued START ticket.
        ++revision_;
        SetState(IdleState());
    }

    bool RequestedRun() const { return requested_run_; }
    bool SourceReady() const { return source_ready_; }
    bool StreamEnabled() const {
        return requested_run_ && (state_ == DeploymentState::WaitSource ||
                                  state_ == DeploymentState::Tracking);
    }
    bool StartPolicyRequested() const { return requested_run_ && phase_ == ControlPhase::Ready; }
    bool Stopped() const { return state_ == DeploymentState::Stopped; }
    std::uint64_t Revision() const { return revision_; }
    DeploymentState State() const { return state_; }
    const std::string& LastReason() const { return last_reason_; }
    const char* StateName() const {
        switch (state_) {
            case DeploymentState::Init: return "INIT";
            case DeploymentState::Ready: return "READY";
            case DeploymentState::Preparing: return "PREPARING";
            case DeploymentState::WaitSource: return "WAIT_SOURCE";
            case DeploymentState::Tracking: return "TRACKING";
            case DeploymentState::Standing: return "STANDING";
            case DeploymentState::Stopped: return "STOPPED";
        }
        return "STOPPED";
    }

private:
    DeploymentState IdleState() const {
        if (phase_ == ControlPhase::Ready) return DeploymentState::Ready;
        if (phase_ == ControlPhase::Policy) return DeploymentState::Standing;
        return DeploymentState::Init;
    }
    void SetState(DeploymentState next) {
        if (state_ != next) { state_ = next; ++revision_; }
    }
    ControlPhase phase_ = ControlPhase::Init;
    DeploymentState state_ = DeploymentState::Init;
    std::uint64_t policy_tick_ = 0, start_tick_ = 0, revision_ = 0;
    double wait_started_ = 0;
    bool requested_run_ = false, source_ready_ = false, prepare_only_ = false;
    bool require_prepared_start_ = false;
    bool offline_selection_required_ = false, offline_armed_ = false;
    bool offline_settling_ = false;
    std::uint64_t offline_selection_tick_ = 0;
    bool switching_ = false, planner_selected_ = true;
    std::uint64_t mode_epoch_ = 0;
    std::string last_reason_ = "initializing";
};

// The 40-byte Unitree packet exposes button levels, not a remote clock. Freshness
// here only means the enclosing LowState is recent. Reconnection never creates a
// START edge from a held button. Pause/stop remain available before start arming.
class WirelessControlEdges {
public:
    static constexpr std::uint16_t kStart = 1u << 2;
    static constexpr std::uint16_t kStop = 1u << 3;
    static constexpr std::uint16_t kPause = 1u << 8;
    static constexpr std::uint16_t kR2 = 1u << 4;
    static constexpr std::uint16_t kL1 = 1u << 1;
    explicit WirelessControlEdges(std::uint16_t start = kStart, std::uint16_t pause = kPause)
        : start_(start), pause_(pause) {}
    struct Edges { bool start = false, pause = false, stop = false; };
    Edges Update(std::uint16_t buttons, bool fresh) {
        if (!fresh) { initialized_ = false; armed_ = false; previous_ = 0; return {}; }
        const auto rising = static_cast<std::uint16_t>(buttons & ~previous_);
        Edges result;
        result.stop = (rising & kStop) != 0;
        result.pause = !result.stop && (rising & pause_) != 0;
        result.start = initialized_ && armed_ && !result.stop && !result.pause &&
                       (buttons & (pause_ | kStop)) == 0 && (rising & start_) != 0;
        if ((buttons & (start_ | pause_ | kStop)) == 0) armed_ = true;
        initialized_ = true;
        previous_ = buttons;
        return result;
    }
private:
    std::uint16_t start_, pause_;
    std::uint16_t previous_ = 0;
    bool initialized_ = false, armed_ = false;
};

}  // namespace anchor
#endif
