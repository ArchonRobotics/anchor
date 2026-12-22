// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "input_interface/managed_planner.hpp"
#include <cassert>
#include <filesystem>
#include <limits>
#include <thread>

int main() {
 for(bool bounded:{false,true}) {
  const auto address = "ipc:///tmp/anchor-planner-test-" + std::to_string(getpid());
  {
    PlannerTuning tuning; tuning.command_yaw_limits=bounded;
    tuning.command_yaw_rate_rad_s=.2; tuning.command_inplace_yaw_rate_rad_s=.6;
    ManagedPlannerInput input(address,tuning);
    MotionDataReader reader;
    auto standing = std::make_shared<MotionSequence>();
    standing->name = "stand";
    reader.motions.push_back(standing);
    std::shared_ptr<const MotionSequence> current = standing;
    OperatorState op;
    PlannerState planner;
    DataBuffer<HeadingState> heading;
    DataBuffer<MovementState> movement;
    std::mutex mutex;
    int frame = 0;
    bool reheading = false, report = false;
    auto tick = [&](const std::string& keys = "") {
      for (char ch : keys) input.PushStdinChar(ch);
      input.update();
      input.handle_input(reader, current, frame, op, reheading, heading,
                         true, planner, movement, mutex, report);
    };
    op.control_phase = 1;
    op.start_permitted = true;
    tick("]");
    assert(op.start && !planner.enabled);
    op.control_phase = 2;
    op.policy_tick = 50;
    tick(); tick();
    assert(!planner.enabled); // First START only prepares policy standing.
    tick("o");
    tick("\n");
    op.policy_tick = 100;
    tick(); tick();
    assert(planner.enabled && !planner.initialized);
    auto start = anchor::ControlSteadyNow();
    tick("o]"); // PAUSE beats START, including during slow planner initialization.
    assert(anchor::ControlSteadyNow() - start < .1);
    assert(!planner.enabled && !op.start && input.ConsumeSparseHumanExitHoldRequest());
    tick("]"); op.policy_tick = 150; tick(); tick();
    planner.initialized = true;
    auto generated = std::make_shared<MotionSequence>(); generated->name = "planner_motion";
    current = generated;
    tick("1a");
    assert(op.play && movement.GetDataWithTime().data->locomotion_mode == 1);
    assert(movement.GetDataWithTime().data->movement_direction[1] == 1);
    tick("D");
    assert(movement.GetDataWithTime().data->movement_direction[0] == 0);
    assert(movement.GetDataWithTime().data->movement_direction[1] == -1);
    tick(",");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    tick(); // A held key advances the same 100 Hz stick filter as the remote.
    assert(movement.GetDataWithTime().data->movement_direction[0] > .99);
    assert(movement.GetDataWithTime().data->facing_direction[1] > 0);
    tick("q"); // Pure rotation must clear the previous comma's translation now.
    assert(movement.GetDataWithTime().data->locomotion_mode == 0);
    assert((movement.GetDataWithTime().data->movement_direction == std::array<double,3>{}));
    tick("We");
    assert(movement.GetDataWithTime().data->locomotion_mode == 0);
    tick("rW");
    assert(movement.GetDataWithTime().data->locomotion_mode == 0);
    tick("w");
    std::this_thread::sleep_for(std::chrono::milliseconds(510));
    tick();
    assert(movement.GetDataWithTime().data->locomotion_mode == 0);
    // Decode real Unitree packet offsets, not synthetic keyboard aliases.
    auto remote = [&](std::uint16_t buttons, float lx = 0, float ly = 0, float rx = 0, bool fresh = true) {
      std::array<std::uint8_t, 40> packet{};
      packet[2] = buttons & 255; packet[3] = buttons >> 8;
      std::memcpy(packet.data() + 4, &lx, sizeof(lx));
      std::memcpy(packet.data() + 8, &rx, sizeof(rx));
      std::memcpy(packet.data() + 20, &ly, sizeof(ly));
      input.UpdateWirelessRemote(packet.data(), packet.size(), fresh);
      tick();
    };
    using E = anchor::WirelessControlEdges;
    tick("o");
    remote(E::kR2); // Held during first connection must not start.
    assert(!planner.enabled);
    remote(0); remote(E::kR2);
    op.policy_tick += 50; tick(); tick();
    assert(planner.enabled);
    planner.initialized = true; current = generated;
    remote(0); // Neutral sticks arm this run.
    for (int i = 0; i < 20; ++i) remote(0, 0, 1);
    assert(movement.GetDataWithTime().data->locomotion_mode == 1);
    assert(movement.GetDataWithTime().data->movement_direction[0] > .99);
    for (int i = 0; i < 20; ++i) remote(0, -1, 0);
    assert(movement.GetDataWithTime().data->movement_direction[1] > .99);
    for (int i = 0; i < 20; ++i) remote(0, 1, 0);
    assert(movement.GetDataWithTime().data->movement_direction[1] < -.99);
    for (int i = 0; i < 20; ++i) remote(0, 0, -1);
    assert(movement.GetDataWithTime().data->movement_direction[0] < -.99);
    remote(0);
    assert(movement.GetDataWithTime().data->locomotion_mode == 0);
    remote(0, 0, 0, 1);
    assert(movement.GetDataWithTime().data->facing_direction[1] < 0);
    remote(E::kL1 | E::kR2);
    assert(!planner.enabled && !op.start && input.ConsumeSparseHumanExitHoldRequest());
    remote(E::kR2); // Releasing L1 while R2 stays held is not another START.
    assert(!planner.enabled);
    remote(0); remote(E::kR2);
    op.policy_tick += 50; tick(); tick();
    assert(planner.enabled);
    remote(0, 0, 0, 0, false);
    assert(!planner.enabled && input.ConsumeSparseHumanExitHoldRequest());
    remote(E::kR2); assert(!planner.enabled); // Reconnect while held.
    remote(0); remote(E::kR2);
    op.policy_tick += 50; tick(); tick();
    assert(planner.enabled);
    remote(0, std::numeric_limits<float>::quiet_NaN());
    assert(!planner.enabled && input.ConsumeSparseHumanExitHoldRequest());
    tick("x]\n");
    assert(op.stop && !op.start && !planner.enabled);
    tick("]");
    assert(op.stop && !planner.enabled); // STOP is latched.
  }
  std::filesystem::remove(address.substr(6));
 }
}
