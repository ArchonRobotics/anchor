// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

// Timing/interpolation outside the frozen ONNX and the policy's temporal contract.
struct PlannerTuning {
  double replan_interval_s = 1.;
  int blend_frames = 8;
  bool idle_stand_hold = false;
  bool heading_lead_bleed = false;
  bool command_yaw_limits = false; // Opt in to bounded input; legacy public profiles keep stick parity.
  int idle_blend_frames = 0; // 0 uses blend_frames; otherwise IDLE transitions only.
  int look_ahead_frames = 2;
  std::string blend_curve = "linear";
  std::string interpolation = "linear";
  double command_acceleration_mps2 = 0.; // 0 disables the managed walk-command ramp.
  bool ramp_voluntary_stop = false; // Opt-in: smoother braking can increase stopping distance.
  bool keyboard_latched = false; // Opt-in: one direction key persists until R/PAUSE/STOP.
  double command_yaw_rate_rad_s = .25;
  double command_yaw_acceleration_rad_s2 = .5;
  double command_inplace_yaw_rate_rad_s = 0.; // 0 inherits the moving-turn limit.
  double idle_foot_max_correction_m = 0.; // 0 disables sparse IDLE stance correction.
  double noncross_sole_margin_m = 0.; // 0 disables full-motion foot IK projection.
  bool noncross_pairwise = false; // Constrain sole-to-sole gap without fixing feet to pelvis halves.

  nlohmann::json Json() const {
    return {{"replan_interval_s",replan_interval_s},{"blend_frames",blend_frames},{"idle_blend_frames",idle_blend_frames},
      {"look_ahead_frames",look_ahead_frames},{"blend_curve",blend_curve},{"interpolation",interpolation},
      {"command_acceleration_mps2",command_acceleration_mps2},{"ramp_voluntary_stop",ramp_voluntary_stop},
      {"keyboard_latched",keyboard_latched},
      {"idle_stand_hold",idle_stand_hold},{"heading_lead_bleed",heading_lead_bleed},
      {"command_yaw_limits",command_yaw_limits},
      {"command_yaw_rate_rad_s",command_yaw_rate_rad_s},
      {"command_inplace_yaw_rate_rad_s",command_inplace_yaw_rate_rad_s},
      {"command_yaw_acceleration_rad_s2",command_yaw_acceleration_rad_s2},
      {"idle_foot_max_correction_m",idle_foot_max_correction_m},
      {"noncross_sole_margin_m",noncross_sole_margin_m},{"noncross_pairwise",noncross_pairwise}};
  }
  static PlannerTuning Load(const std::string& path) {
    PlannerTuning result;
    if (path.empty()) return result;
    std::ifstream stream(path);
    if (!stream) throw std::invalid_argument("Cannot open planner tuning: " + path);
    const auto j = nlohmann::json::parse(stream);
    if (!j.is_object()) throw std::invalid_argument("Planner tuning must be an object");
    const auto defaults = result.Json();
    for (auto it=j.begin(); it!=j.end(); ++it)
      if (!defaults.contains(it.key())) throw std::invalid_argument("Unknown planner tuning: " + it.key());
    result.replan_interval_s=j.value("replan_interval_s",result.replan_interval_s);
    for (const auto* key : {"blend_frames", "idle_blend_frames", "look_ahead_frames"})
      if (j.contains(key) && !j[key].is_number_integer()) throw std::invalid_argument(std::string(key)+" must be an integer");
    result.blend_frames=j.value("blend_frames",result.blend_frames);
    result.idle_blend_frames=j.value("idle_blend_frames",result.idle_blend_frames);
    result.look_ahead_frames=j.value("look_ahead_frames",result.look_ahead_frames);
    result.blend_curve=j.value("blend_curve",result.blend_curve);
    result.interpolation=j.value("interpolation",result.interpolation);
    result.command_acceleration_mps2=j.value("command_acceleration_mps2",result.command_acceleration_mps2);
    result.ramp_voluntary_stop=j.value("ramp_voluntary_stop",result.ramp_voluntary_stop);
    result.keyboard_latched=j.value("keyboard_latched",result.keyboard_latched);
    result.idle_stand_hold=j.value("idle_stand_hold",result.idle_stand_hold);
    result.heading_lead_bleed=j.value("heading_lead_bleed",result.heading_lead_bleed);
    result.command_yaw_limits=j.value("command_yaw_limits",result.command_yaw_limits);
    result.command_yaw_rate_rad_s=j.value("command_yaw_rate_rad_s",result.command_yaw_rate_rad_s);
    result.command_inplace_yaw_rate_rad_s=j.value("command_inplace_yaw_rate_rad_s",result.command_inplace_yaw_rate_rad_s);
    result.command_yaw_acceleration_rad_s2=j.value("command_yaw_acceleration_rad_s2",result.command_yaw_acceleration_rad_s2);
    result.idle_foot_max_correction_m=j.value("idle_foot_max_correction_m",result.idle_foot_max_correction_m);
    result.noncross_sole_margin_m=j.value("noncross_sole_margin_m",result.noncross_sole_margin_m);
    result.noncross_pairwise=j.value("noncross_pairwise",result.noncross_pairwise);
    if (!std::isfinite(result.replan_interval_s) || result.replan_interval_s < .2 || result.replan_interval_s > 1. ||
        std::abs(result.replan_interval_s*10-std::round(result.replan_interval_s*10)) > 1e-6 ||
        result.blend_frames < 1 || result.blend_frames > 20 || result.look_ahead_frames < 0 || result.look_ahead_frames > 5 ||
        result.idle_blend_frames < 0 || result.idle_blend_frames > 30 ||
        (result.blend_curve!="linear" && result.blend_curve!="quintic") ||
        (result.interpolation!="linear" && result.interpolation!="cubic") ||
        !std::isfinite(result.command_acceleration_mps2) ||
        !std::isfinite(result.command_yaw_rate_rad_s) || result.command_yaw_rate_rad_s<.1 || result.command_yaw_rate_rad_s>.8 ||
        !std::isfinite(result.command_inplace_yaw_rate_rad_s) ||
        (result.command_inplace_yaw_rate_rad_s!=0. && (result.command_inplace_yaw_rate_rad_s<.1 || result.command_inplace_yaw_rate_rad_s>.8)) ||
        !std::isfinite(result.command_yaw_acceleration_rad_s2) || result.command_yaw_acceleration_rad_s2<.1 || result.command_yaw_acceleration_rad_s2>2. ||
        !std::isfinite(result.idle_foot_max_correction_m) ||
        !std::isfinite(result.noncross_sole_margin_m) ||
        (result.noncross_sole_margin_m!=0. && (result.noncross_sole_margin_m<.02 || result.noncross_sole_margin_m>.12)) ||
        (result.idle_foot_max_correction_m!=0. && (result.idle_foot_max_correction_m<.02 || result.idle_foot_max_correction_m>.15)) ||
        (result.command_acceleration_mps2!=0. && (result.command_acceleration_mps2<.25 || result.command_acceleration_mps2>3.)))
      throw std::invalid_argument("Invalid planner tuning: interval .2..1 in .1s steps, blend 1..20, idle blend 0..30, look-ahead 0..5, linear/quintic blend, linear/cubic interpolation, command acceleration 0 or .25..3 m/s^2, yaw rate .1...8 rad/s, inplace yaw rate 0 or .1...8 rad/s, yaw acceleration .1..2 rad/s^2, idle foot correction 0 or .02...15 m, noncross sole margin 0 or .02...12 m");
    return result;
  }
  int BlendFrames(bool idle) const {
    return idle && idle_blend_frames>0 ? idle_blend_frames : blend_frames;
  }
  double Blend(double t) const {
    t=std::clamp(t,0.,1.);
    return blend_curve=="quintic" ? t*t*t*(10.+t*(-15.+6.*t)) : t;
  }
  // Monotone Hermite interpolation: no scalar overshoot at foot/joint extrema.
  // Uniform 30Hz sample spacing; tangents are expressed per input frame.
  double Interpolate(double prev, double a, double b, double next, double t) const {
    if (interpolation=="linear") return a+(b-a)*t;
    auto slope=[](double x,double y) { return x*y<=0. ? 0. : 2.*x*y/(x+y); };
    const double m0=slope(a-prev,b-a), m1=slope(b-a,next-b), t2=t*t, t3=t2*t;
    return (2*t3-3*t2+1)*a+(t3-2*t2+t)*m0+(-2*t3+3*t2)*b+(t3-t2)*m1;
  }
};

// Integrate turn intent on elapsed input time, never on key count or loop count.
// No queued target angle: releasing/stopping cancels further heading changes.
class PlannerYawCommand {
 public:
  void Reset() { rate_=0.; }
  double Step(double intent,double dt,double max_rate,double acceleration) {
    if (!std::isfinite(intent) || !std::isfinite(dt) || dt<=0. || intent==0.) {
      Reset(); return 0.;
    }
    dt=std::min(dt,.05); // A stalled input thread must not catch up in one jump.
    const double previous=rate_;
    const double target=std::clamp(intent,-1.,1.)*max_rate;
    rate_+=std::clamp(target-rate_,-acceleration*dt,acceleration*dt);
    return .5*(previous+rate_)*dt;
  }
  double Rate() const { return rate_; }
 private:
  double rate_=0.;
};

// Bounded planar slew, including direction reversals, without overshoot.
// Shapes voluntary slow/fast walk commands; callers reset on safety/timeout.
class PlannerVelocityRamp {
 public:
  void Reset() { velocity_ = {}; braking_ = false; }
  std::array<double, 2> Step(std::array<double, 2> target, double dt, double acceleration) {
    const double speed=std::hypot(velocity_[0],velocity_[1]);
    const double target_speed=std::hypot(target[0],target[1]);
    // Large heading changes settle the old step before starting the new one.
    // Avoid asking the generator for a different diagonal gait every 100ms.
    if (speed>.1 && target_speed>.1 &&
        velocity_[0]*target[0]+velocity_[1]*target[1] < .5*speed*target_speed)
      braking_=true;
    if (braking_) target={0.,0.};
    const double dx=target[0]-velocity_[0], dy=target[1]-velocity_[1];
    const double distance=std::hypot(dx,dy);
    const double step=acceleration*std::clamp(dt,0.,.05);
    if (distance<=step) velocity_=target;
    else if (distance>0.) {
      velocity_[0]+=dx*step/distance;
      velocity_[1]+=dy*step/distance;
    }
    if (std::hypot(velocity_[0],velocity_[1])<1e-9) braking_=false;
    return velocity_;
  }
 private:
  std::array<double, 2> velocity_{};
  bool braking_ = false;
};
