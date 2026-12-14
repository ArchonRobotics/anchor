// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// CPU-only history contract: startup holds the first measured state, as IsaacLab does.
#include <cassert>
#include <cmath>
#include <iostream>
#include <span>
#include "math_utils.hpp"
#include "state_logger.hpp"

namespace {
void LogSample(StateLogger& logger, double value) {
  const double half_angle = .15 * value;
  const std::array<double, 4> quat{std::cos(half_angle), std::sin(half_angle), 0., 0.};
  const std::array<double, 3> angular{value, -2. * value, 3. * value};
  std::array<double, 29> q{}, dq{}, action{};
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = value + .01 * i;
    dq[i] = -value - .02 * i;
    action[i] = .5 * value + .03 * i;
  }
  std::span<double> empty;
  logger.LogFullState(quat, angular, {}, quat, angular, {},
      std::span(q), std::span(dq), std::span(action), empty, empty, empty, -1.,
      empty, empty, empty, empty, empty, empty);
}

void CheckSample(const StateLogger::Entry& entry, double value) {
  assert(entry.base_ang_vel == (std::array<double, 3>{value, -2. * value, 3. * value}));
  assert(entry.base_quat == (std::array<double, 4>{std::cos(.15 * value), std::sin(.15 * value), 0., 0.}));
  assert(entry.body_q.size() == 29 && entry.body_dq.size() == 29 && entry.last_action.size() == 29);
  for (size_t i = 0; i < 29; ++i) {
    assert(std::abs(entry.body_q[i] - (value + .01 * i)) < 1e-12);
    assert(std::abs(entry.body_dq[i] - (-value - .02 * i)) < 1e-12);
    assert(std::abs(entry.last_action[i] - (.5 * value + .03 * i)) < 1e-12);
  }
  // A physical tilted IMU must retain its measured gravity in every startup slot.
  const auto gravity = quat_rotate_d(quat_conjugate_d(entry.base_quat), {0., 0., -1.});
  assert(std::abs(gravity[0]) < 1e-12);
  assert(std::abs(gravity[1] + std::sin(.3 * value)) < 1e-12);
  assert(std::abs(gravity[2] + std::cos(.3 * value)) < 1e-12);
}

void CheckOrder(const std::vector<StateLogger::Entry>& entries,
                std::initializer_list<double> values) {
  assert(entries.size() == values.size());
  size_t i = 0;
  for (double value : values) CheckSample(entries[i++], value);
}
}

int main() {
  StateLogger logger("", 4, 29, 29, .02, false);
  // Empty history keeps its existing sentinel contract and does not create records.
  for (const auto& empty : {logger.GetLatest(10, false), logger.GetLatest(10, .02, false),
                            logger.GetLatest(10, .031, false)}) {
    assert(empty.size() == 10);
    for (const auto& e : empty) {
      assert(e.base_quat == (std::array<double, 4>{}));
      assert(e.body_q == std::vector<double>(29, 0.));
    }
  }
  assert(logger.size() == 0);
  assert(logger.GetLatest(0).empty() && logger.GetLatest(0, .02).empty());
  LogSample(logger, 1.);
  for (const auto& first : {logger.GetLatest(10, false), logger.GetLatest(10, .02, false),
                            logger.GetLatest(10, .031, false)}) {
    for (const auto& e : first) CheckSample(e, 1.);
  }
  assert(logger.size() == 1); // Padding must not invent logged control ticks.
  LogSample(logger, 2.);
  CheckOrder(logger.GetLatest(4, false), {1., 1., 1., 2.});
  CheckOrder(logger.GetLatest(4), {2., 1., 1., 1.});
  CheckOrder(logger.GetLatest(4, 0., false), {1., 1., 1., 2.});
  LogSample(logger, 3.);
  LogSample(logger, 4.);
  CheckOrder(logger.GetLatest(4, false), {1., 2., 3., 4.});
  CheckOrder(logger.GetLatest(4, .02, false), {1., 2., 3., 4.});
  // A stride can skip the oldest sample; missing lags still clamp to that sample.
  CheckOrder(logger.GetLatest(4, .04, false), {1., 1., 2., 4.});
  CheckOrder(logger.GetLatest(4, .04, true), {4., 2., 1., 1.});
  LogSample(logger, 5.); // Ring wrap: oldest available is now sample 2.
  CheckOrder(logger.GetLatest(5, false), {2., 2., 3., 4., 5.});
  CheckOrder(logger.GetLatest(4, .04, false), {2., 2., 3., 5.});
  assert(logger.size() == 4);

  // Force timestamp sampling, with requested lags older than all real records.
  StateLogger timed("", 4, 29, 29, 0., false);
  LogSample(timed, 1.);
  LogSample(timed, 2.);
  LogSample(timed, 3.);
  const auto real = timed.GetLatest(3, false);
  const double interval = std::chrono::duration<double>(real.back().timestamp - real.front().timestamp).count() + 1.;
  CheckOrder(timed.GetLatest(4, interval, false), {1., 1., 1., 3.});
  CheckOrder(timed.GetLatest(4, interval, true), {3., 1., 1., 1.});
  CheckOrder(timed.GetLatest(1, interval), {3.});
  assert(timed.size() == 3);
  std::cout << "StateLogger startup measurements/gravity, order, stride, timestamps and ring wrap passed\n";
}
