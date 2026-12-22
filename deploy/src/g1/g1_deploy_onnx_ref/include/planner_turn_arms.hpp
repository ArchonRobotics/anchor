// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace anchor {
// Optional reference guidance, before the tracking policy. Keep free turning
// legs/root, but prevent the neural turn branch from inventing raised arms.
class PlannerTurnArms {
 public:
  void Configure(const nlohmann::json& settings) {
    enabled_=false; locomotion_=false;
    if(!settings.contains("turning_arm_reference"))return;
    const auto& c=settings.at("turning_arm_reference");
    locomotion_=c.value("during_locomotion",false);
    blend_s_=c.at("blend_s").get<double>();
    const auto& angles=c.at("joint_angles_rad");
    if(!std::isfinite(blend_s_) || blend_s_<.3 || blend_s_>2. ||
       !angles.is_array() || angles.size()!=14)
      throw std::runtime_error("Invalid turning arm reference");
    for(int j=0;j<14;++j) {
      target_[j]=angles[j].get<float>();
      if(!std::isfinite(target_[j]) || std::abs(target_[j])>1.5f)
        throw std::runtime_error("Invalid turning arm angle");
    }
    enabled_=true;
  }
  bool Applies(int mode,double turn_rate) const {
    return enabled_ && mode>=0 && mode<=2 && (locomotion_ || turn_rate!=0.);
  }
  void Guide(float* output,const float* context,double future) const {
    if(!enabled_)return;
    const double u=std::clamp(future/blend_s_,0.,1.);
    const double w=u*u*(3.-2.*u);
    // Hardware-order arms are coordinates 22..35 in both XYZW and WXYZ.
    // Start exactly at the current reference on every replan.
    for(int j=0;j<14;++j)
      output[22+j]=context[22+j]+w*(target_[j]-context[22+j]);
  }
 private:
  bool enabled_=false,locomotion_=false;
  double blend_s_=.6;
  std::array<float,14> target_{};
};
} // namespace anchor
