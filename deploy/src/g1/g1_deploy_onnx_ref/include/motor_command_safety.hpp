// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once

#include "robot_parameters.hpp"
#include <chrono>
#include <csignal>
#include <cstring>
#include <stdexcept>
#include <string>

// This boundary has no DDS/CUDA dependencies so the actual writer decisions and
// takeover handshake can be exercised without a robot or a GPU.
namespace motor_safety {
using Clock = std::chrono::steady_clock;
inline constexpr auto kCommandTtl = std::chrono::milliseconds(100); // Five 50 Hz ticks.
inline constexpr auto kLowStateTtl = std::chrono::milliseconds(2000); // Existing Sonic limit.
inline constexpr auto kShutdownDamping = std::chrono::milliseconds(200);
inline constexpr int kTakeoverReleaseAttempts = 3;

inline bool Fresh(bool present, Clock::duration age, Clock::duration limit) {
  return present && age >= Clock::duration::zero() && age <= limit;
}

inline bool Finite(const MotorCommand& command) {
  // Inspect IEEE-754 bits so this guard also survives future fast-math builds.
  static_assert(sizeof(float) == sizeof(std::uint32_t));
  for (const auto* values : {&command.q_target, &command.dq_target,
                            &command.kp, &command.kd, &command.tau_ff}) {
    for (float value : *values) {
      std::uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      if ((bits & 0x7f800000U) == 0x7f800000U) return false;
    }
  }
  return true;
}

inline MotorCommand DampingCommand() {
  MotorCommand command;
  command.kd.fill(8.0f); // Preserve the existing shutdown gain and zero targets.
  return command;
}

enum class Decision { Silent, Apply, Damp };
struct Result {
  Decision decision;
  const char* reason;
};

class WriterWatchdog {
 public:
  Result Evaluate(bool ownership, bool stop, const MotorCommand* command,
                  Clock::duration command_age, bool low_state_present,
                  Clock::duration low_state_age) {
    if (!ownership) return {Decision::Silent, "ownership_not_confirmed"};
    if (fault_) return {Decision::Damp, fault_};
    if (stop) fault_ = "stop_requested";
    else if (!Fresh(low_state_present, low_state_age, kLowStateTtl)) fault_ = "low_state_stale";
    else if (!Fresh(command != nullptr, command_age, kCommandTtl)) fault_ = "command_stale";
    else if (!Finite(*command)) fault_ = "command_nonfinite";
    return fault_ ? Result{Decision::Damp, fault_} : Result{Decision::Apply, "fresh"};
  }
 private:
  const char* fault_ = nullptr; // Writer thread only; no recovery after a fault.
};

struct TakeoverResult {
  bool confirmed = false;
  const char* error = "";
  int rpc_code = 0;
};

// A timeout/failure after ReleaseMode (even a successful ReleaseMode) leaves the
// physical owner unknown. Only a successful empty CheckMode confirms ownership;
// otherwise the writer stays silent, without assuming the old service is active.
template <class Check, class Release, class Cancelled, class Pause>
TakeoverResult ConfirmTakeover(Check check, Release release, Cancelled cancelled, Pause pause) {
  for (int attempt = 0; attempt <= kTakeoverReleaseAttempts; ++attempt) {
    if (cancelled()) return {false, "cancelled", 0};
    std::string form, name;
    const int check_code = check(form, name);
    if (check_code != 0) return {false, "CheckMode failed", check_code};
    if (name.empty()) return {true, "", 0};
    if (cancelled()) return {false, "cancelled", 0};
    if (attempt == kTakeoverReleaseAttempts) break;
    const int release_code = release();
    if (release_code != 0) return {false, "ReleaseMode failed", release_code};
    pause();
  }
  return {false, "mode remained active after bounded release attempts", 0};
}

inline std::atomic<int> shutdown_signal{0};
static_assert(std::atomic<int>::is_always_lock_free,
              "Signal handler requires lock-free atomic storage");
inline void SignalHandler(int signal) noexcept { shutdown_signal.store(signal, std::memory_order_relaxed); }
inline bool ShutdownRequested() noexcept { return shutdown_signal.load(std::memory_order_relaxed) != 0; }

inline bool BeginStop(OperatorState& state, std::atomic<bool>& started) {
  state.stop = true;
  state.control_phase = 3;
  return !started.exchange(true);
}

class SignalHandlers {
 public:
  SignalHandlers() {
    struct sigaction action{};
    action.sa_handler = SignalHandler;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &old_int_) != 0)
      throw std::runtime_error("Cannot install SIGINT handler");
    if (sigaction(SIGTERM, &action, &old_term_) != 0) {
      sigaction(SIGINT, &old_int_, nullptr);
      throw std::runtime_error("Cannot install SIGTERM handler");
    }
  }
  ~SignalHandlers() {
    sigaction(SIGINT, &old_int_, nullptr);
    sigaction(SIGTERM, &old_term_, nullptr);
  }
  SignalHandlers(const SignalHandlers&) = delete;
  SignalHandlers& operator=(const SignalHandlers&) = delete;
 private:
  struct sigaction old_int_{}, old_term_{};
};
} // namespace motor_safety
