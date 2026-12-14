// Copyright (c) 2026 Archon Robotics. See NOTICE.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

// Pico-only planar command shaping. Output is body-frame m/s, not measured
// velocity. STOP, input loss, gait IDLE and mode changes must call Reset().
class PlannerTranslationInput {
 public:
  using Vec = std::array<double,2>;
  void Reset() { *this = PlannerTranslationInput{}; }
  const char* Phase() const {
    return hold_ > 0. ? "settle" : braking_ ? "brake" : active_ ? "move" : "neutral";
  }
  Vec Step(double lateral, double forward, double preset, double dt) {
    if (!std::isfinite(lateral) || !std::isfinite(forward) ||
        !std::isfinite(preset) || preset <= 0. || preset > .5 ||
        !std::isfinite(dt) || dt <= 0. || dt > .05) {
      Reset(); return {};
    }
    const Vec raw{std::clamp(forward,-1.,1.),-std::clamp(lateral,-1.,1.)};
    const double retained=std::pow(.7,dt/.01);
    for(int i=0;i<2;++i) filtered_[i]=retained*filtered_[i]+(1.-retained)*raw[i];
    const double raw_norm=Norm(raw);
    if(active_ ? raw_norm<=.10 : raw_norm>=.15) active_=!active_;
    Vec target{};
    if(active_ && Norm(filtered_)>1e-9) {
      const double angle=std::atan2(filtered_[1],filtered_[0]);
      constexpr double bin_width=M_PI/4.;
      // Keep the selected 45-degree bin until 7.5 degrees past its boundary.
      if(bin_==99 || std::abs(std::remainder(angle-bin_*bin_width,2*M_PI))>M_PI/6.)
        bin_=static_cast<int>(std::round(angle/bin_width));
      target={preset*std::cos(bin_*bin_width),preset*std::sin(bin_*bin_width)};
    } else if(!active_) bin_=99;

    const double speed=Norm(velocity_), target_speed=Norm(target);
    // Detect the operator's large change before axis filtering can turn it
    // into a sequence of smaller diagonal requests that evade braking.
    const bool raw_reversal=active_ && raw_norm>=.15 &&
        velocity_[0]*raw[0]+velocity_[1]*raw[1] < .5*speed*raw_norm;
    const bool target_reversal=target_speed>1e-9 &&
        velocity_[0]*target[0]+velocity_[1]*target[1] < .5*speed*target_speed;
    if(speed>1e-9 && (raw_reversal || target_reversal))
      braking_=true;
    if(hold_>0.) {
      hold_=std::max(0.,hold_-dt);
      velocity_={};
    } else {
      if(braking_) target={};
      // At 0.5 m/s, braking takes 0.5 s. Large direction changes always
      // reach zero, dwell, then use the latest intent (no queued motion).
      const Vec delta{target[0]-velocity_[0],target[1]-velocity_[1]};
      const double distance=Norm(delta), step=1.*dt; // 1 m/s^2
      if(distance<=step) velocity_=target;
      else for(int i=0;i<2;++i) velocity_[i]+=delta[i]*step/distance;
      if(speed>1e-9 && Norm(velocity_)<=1e-9) {
        velocity_={}; braking_=false; hold_=.20;
      }
    }
    // Do not continuously replace a 160ms blend with a new 100ms plan.
    // Publish nonzero ramp samples at 5 Hz; reaching zero takes priority.
    publish_elapsed_+=dt;
    if((Norm(velocity_)<=1e-9 && Norm(output_)>1e-9) || publish_elapsed_>=.20-1e-9) {
      output_=velocity_; publish_elapsed_=0.;
    }
    return output_;
  }
 private:
  static double Norm(const Vec& v) { return std::hypot(v[0],v[1]); }
  Vec filtered_{},velocity_{},output_{};
  bool active_=false,braking_=false;
  int bin_=99;
  double hold_=0.,publish_elapsed_=0.;
};
