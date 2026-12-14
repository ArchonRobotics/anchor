// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#include "motor_command_safety.hpp"
#include <mutex>
#include "utils.hpp"
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

#define CHECK(expression) do { if (!(expression)) throw std::runtime_error(#expression); } while (false)
using namespace std::chrono_literals;
using motor_safety::Decision;
using motor_safety::WriterWatchdog;

static void TestWriterBoundaries() {
  MotorCommand command;
  command.kp.fill(40.0f);
  command.kd.fill(1.0f);
  WriterWatchdog writer;
  CHECK(writer.Evaluate(false, true, nullptr, 1s, false, 1s).decision == Decision::Silent);
  CHECK(writer.Evaluate(true, false, &command, 100ms, true, 2000ms).decision == Decision::Apply);
  CHECK(writer.Evaluate(true, false, &command, 100ms + 1ns, true, 0ms).decision == Decision::Damp);
  CHECK(writer.Evaluate(true, false, &command, 0ms, true, 0ms).decision == Decision::Damp);
  for (auto age : {-1ns, 2000ms + 1ns}) {
    WriterWatchdog stale_state;
    CHECK(stale_state.Evaluate(true, false, &command, 0ms, true, age).decision == Decision::Damp);
  }
  WriterWatchdog absent_state, absent_command, stopped;
  CHECK(absent_state.Evaluate(true, false, &command, 0ms, false, 0ms).decision == Decision::Damp);
  CHECK(absent_command.Evaluate(true, false, nullptr, 0ms, true, 0ms).decision == Decision::Damp);
  CHECK(stopped.Evaluate(true, true, &command, 0ms, true, 0ms).decision == Decision::Damp);
  CHECK(stopped.Evaluate(true, false, &command, 0ms, true, 0ms).decision == Decision::Damp);

  for (int field = 0; field != 5; ++field) {
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
      auto invalid = command;
      std::array<float, G1_NUM_MOTOR>* fields[] = {
          &invalid.q_target, &invalid.dq_target, &invalid.kp, &invalid.kd, &invalid.tau_ff};
      fields[field]->at(17) = bad;
      WriterWatchdog finite_guard;
      CHECK(finite_guard.Evaluate(true, false, &invalid, 0ms, true, 0ms).decision == Decision::Damp);
    }
  }
  const auto damping = motor_safety::DampingCommand();
  for (int i = 0; i < G1_NUM_MOTOR; ++i) {
    CHECK(damping.q_target[i] == 0 && damping.dq_target[i] == 0);
    CHECK(damping.kp[i] == 0 && damping.tau_ff[i] == 0 && damping.kd[i] == 8);
  }
}

static void TestInitFreshnessAndWaitRenewal() {
  CHECK(!motor_safety::Fresh(false, 0ms, motor_safety::kLowStateTtl));
  CHECK(motor_safety::Fresh(true, 2000ms, motor_safety::kLowStateTtl));
  CHECK(!motor_safety::Fresh(true, 2000ms + 1ns, motor_safety::kLowStateTtl));
  DataBuffer<MotorCommand> commands;
  MotorCommand standing;
  standing.q_target[2] = 0.25f;
  commands.SetData(standing);
  const auto first = commands.GetDataWithTime();
  WriterWatchdog writer;
  // Exercise the same DataBuffer read/renew used by WAIT, without sleeping.
  for (int i = 0; i < 100; ++i) {
    const auto checked = commands.GetDataWithTime();
    commands.SetData(*checked.data);
    const auto renewed = commands.GetDataWithTime();
    CHECK(renewed.timestamp >= first.timestamp);
    CHECK(renewed.data->q_target == standing.q_target);
    CHECK(writer.Evaluate(true, false, renewed.data.get(), 20ms, true, 20ms).decision == Decision::Apply);
  }
  // A blocked control/WAIT worker cannot renew the timestamp for the writer.
  CHECK(writer.Evaluate(true, false, first.data.get(), 101ms, true, 1ms).decision == Decision::Damp);
}

static void TestTakeover() {
  int queries = 0, releases = 0, pauses = 0;
  auto active_then_empty = [&](std::string&, std::string& name) {
    name = ++queries == 1 ? "sport" : ""; return 0;
  };
  auto release = [&] { ++releases; return 0; };
  auto pause = [&] { ++pauses; };
  auto no_cancel = [] { return false; };
  CHECK(motor_safety::ConfirmTakeover(active_then_empty, release, no_cancel, pause).confirmed);
  CHECK(queries == 2 && releases == 1 && pauses == 1);

  releases = 0;
  const auto check_failure = motor_safety::ConfirmTakeover(
      [](std::string&, std::string&) { return 11; }, release, no_cancel, pause);
  CHECK(!check_failure.confirmed && check_failure.rpc_code == 11 && releases == 0);
  auto always_active = [](std::string&, std::string& name) { name = "sport"; return 0; };
  const auto release_failure = motor_safety::ConfirmTakeover(
      always_active, [] { return 22; }, no_cancel, pause);
  CHECK(!release_failure.confirmed && release_failure.rpc_code == 22);
  releases = 0;
  CHECK(!motor_safety::ConfirmTakeover(always_active, release, no_cancel, pause).confirmed);
  CHECK(releases == motor_safety::kTakeoverReleaseAttempts);
  queries = releases = 0;
  CHECK(!motor_safety::ConfirmTakeover(active_then_empty, release, [] { return true; }, pause).confirmed);
  CHECK(queries == 0 && releases == 0);
  // A failed post-release query must not be mistaken for the empty mode string.
  queries = 0;
  CHECK(!motor_safety::ConfirmTakeover([&](std::string&, std::string& name) {
    name = "sport"; return ++queries == 1 ? 0 : 33;
  }, release, no_cancel, pause).confirmed);

  WriterWatchdog writer;
  CHECK(writer.Evaluate(check_failure.confirmed, true, nullptr, 0ms, false, 0ms).decision == Decision::Silent);
}

static void TestSignalsAndIndependentWriter() {
  OperatorState state;
  state.control_phase = 2;
  std::atomic<bool> stopped{false};
  CHECK(motor_safety::BeginStop(state, stopped));
  CHECK(state.stop.load() && state.control_phase.load() == 3);
  CHECK(!motor_safety::BeginStop(state, stopped));
  motor_safety::SignalHandlers signals;
  for (int signal : {SIGINT, SIGTERM}) {
    motor_safety::shutdown_signal.store(0);
    CHECK(!motor_safety::ShutdownRequested());
    CHECK(std::raise(signal) == 0);
    CHECK(motor_safety::ShutdownRequested());
    WriterWatchdog writer;
    MotorCommand command;
    CHECK(writer.Evaluate(true, motor_safety::ShutdownRequested(), &command, 0ms, true, 0ms).decision == Decision::Damp);
  }
  motor_safety::shutdown_signal.store(0);
  std::atomic<bool> control_blocked{true};
  std::atomic<int> damp_count{0};
  std::thread blocked_control([&] { while (control_blocked.load()) std::this_thread::yield(); });
  std::thread independent_writer([&] {
    WriterWatchdog writer;
    MotorCommand command;
    for (int i = 0; i < 100; ++i)
      if (writer.Evaluate(true, false, &command, 101ms, true, 0ms).decision == Decision::Damp) ++damp_count;
  });
  independent_writer.join();
  const int attempts_while_blocked = damp_count.load();
  control_blocked = false;
  blocked_control.join();
  CHECK(attempts_while_blocked == 100);
}

int main() {
  try {
    TestWriterBoundaries();
    TestInitFreshnessAndWaitRenewal();
    TestTakeover();
    TestSignalsAndIndependentWriter();
    std::cout << "motor_command_safety PASS (no DDS/GPU/hardware)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "motor_command_safety FAIL: " << error.what() << '\n';
    return 1;
  }
}
