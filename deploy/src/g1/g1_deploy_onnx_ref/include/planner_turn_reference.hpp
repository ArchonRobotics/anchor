// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>

namespace anchor {
// Sample the facing command on the planner clock, independently of inference.
// Unwrap before averaging: crossing +/-pi must not reverse the turn. A short
// history tolerates keyboard packets; stale heading input stops extrapolation.
class PlannerTurnCommand {
 public:
  void Reset() { *this = PlannerTurnCommand{}; }
  void Update(double yaw, double dt, double limit) {
    if (!std::isfinite(yaw) || !std::isfinite(dt) || dt<=0 || dt>.5 ||
        !std::isfinite(limit) || limit<=0) { Reset(); return; }
    time_+=dt; since_plan_+=dt;
    if (history_.empty()) {
      last_yaw_=yaw; history_.push_back({time_,0}); return;
    }
    const double change=std::remainder(yaw-last_yaw_,2*M_PI);
    last_yaw_=yaw; unwrapped_+=change;
    if (std::abs(change)>1e-5) last_change_=time_;
    history_.push_back({time_,unwrapped_});
    while (history_.size()>2 && time_-history_[1][0]>=.4-1e-6) history_.pop_front();
    const double duration=time_-history_.front()[0];
    const double target=time_-last_change_>.35 ? 0. :
        std::clamp((unwrapped_-history_.front()[1])/duration,-limit,limit);
    rate_=target==0 ? 0. : rate_+std::clamp(target-rate_,-2.*dt,2.*dt);
  }
  double Rate() const { return rate_; }
  bool Active() const { return std::abs(rate_)>.05; }
  bool Replan(bool requested, bool urgent, double interval) const {
    if (urgent) return true;
    if (Active()) return since_plan_+1e-6>=interval;
    return requested || planned_turn_; // replace the extrapolated tail on stop
  }
  void Applied() { since_plan_=0; planned_turn_=Active(); }
 private:
  double time_=0, last_change_=-1, last_yaw_=0, unwrapped_=0, rate_=0, since_plan_=0;
  bool planned_turn_=false;
  std::deque<std::array<double,2>> history_;
};

// Integral of a constant body-frame velocity and yaw rate. vx/vy are the
// world velocity at t=0; retaining the zero-rate branch preserves straight
// commands exactly. Four evaluations encode both end pose AND end velocity.
inline std::array<double,2> TurnDisplacement(double vx,double vy,double omega,double t) {
  if (std::abs(omega)<1e-6) return {vx*t,vy*t};
  const double a=std::sin(omega*t)/omega;
  const double b=2*std::pow(std::sin(.5*omega*t),2)/omega;
  return {a*vx-b*vy,b*vx+a*vy};
}
} // namespace anchor
