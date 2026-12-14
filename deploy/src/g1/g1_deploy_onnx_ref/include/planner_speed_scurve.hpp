// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace anchor {
// A finite-duration velocity transition with continuous acceleration and jerk.
// Retarget from the evaluated v/a/j, not from the last requested speed. The
// integral supplies root waypoints; gait phase uses the same speed function.
// This enforces continuity, not a global bound on acceleration or jerk.
class PlannerSpeedSCurve {
 public:
  void Set(double velocity,double acceleration,double jerk,double target,double duration) {
    if(!std::isfinite(velocity)||!std::isfinite(acceleration)||!std::isfinite(jerk)||
       !std::isfinite(target)||!std::isfinite(duration)||duration<.1||duration>2.)
      throw std::invalid_argument("Invalid velocity S-curve state");
    duration_=duration;target_=target;
    // Coefficients in normalized time u=t/T avoid large powers of 1/T.
    const double a=acceleration*duration,b=.5*jerk*duration*duration;
    const double delta=target-velocity-a-b,vel=-a-2*b,acc=-2*b;
    coefficients_={velocity,a,b,10*delta-4*vel+.5*acc,
                   -15*delta+7*vel-acc,6*delta-3*vel+.5*acc};
  }
  double Speed(double t) const {return Evaluate(t,0);}
  double Acceleration(double t) const {return Evaluate(t,1);}
  double Jerk(double t) const {return Evaluate(t,2);}
  double Distance(double t) const {
    const double u=std::clamp(t/duration_,0.,1.);double value=0.,power=u;
    for(int k=0;k<6;++k){value+=coefficients_[k]*power/(k+1);power*=u;}
    return duration_*value+std::max(0.,t-duration_)*target_;
  }
 private:
  double Evaluate(double t,int derivative) const {
    if(t>=duration_)return derivative==0?target_:0.;
    const double u=std::clamp(t/duration_,0.,1.);double value=0.;
    for(int k=5;k>=derivative;--k){double factor=1.;for(int j=0;j<derivative;++j)factor*=k-j;value=value*u+factor*coefficients_[k];}
    return value/std::pow(duration_,derivative);
  }
  std::array<double,6> coefficients_{};
  double duration_=1.,target_=0.;
};
} // namespace anchor
