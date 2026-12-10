// Copyright (c) 2026 Archon Robotics. See NOTICE.
#pragma once
#include <algorithm>
#include <cmath>

// Match the standalone Unitree right-stick path: 0.05 input dead zone,
// 0.7/0.3 filtering at 100 Hz, then 0.02 radians per filtered full-stick tick.
// Positive intent turns left. This integrates the requested facing, not the
// robot's angular velocity; MotionBricks retains its own turn-rate limit.
class PlannerTurnInput {
 public:
  void Reset() { filtered_ = 0.; }
  double Step(double intent, double dt) {
    // Never catch up a stalled input clock with a large heading jump.
    if (!std::isfinite(intent) || !std::isfinite(dt) || dt <= 0. || dt > .05) {
      Reset();
      return 0.;
    }
    intent = std::clamp(intent, -1., 1.);
    if (std::abs(intent) < .05) intent = 0.;
    double delta = 0.;
    // Substeps reproduce the 100 Hz reference at slower polling rates too.
    while (dt > 1e-12) {
      const double step = std::min(dt, .01);
      const double retained = std::pow(.7, step / .01);
      filtered_ = retained * filtered_ + (1. - retained) * intent;
      if (std::abs(filtered_) > .05) delta += 2. * filtered_ * step;
      dt -= step;
    }
    return delta;
  }
 private:
  double filtered_ = 0.;
};
