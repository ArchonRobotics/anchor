// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_tuning.hpp"
#include <cassert>
#include <filesystem>
#include <unistd.h>
int main() {
  PlannerTuning p;
  assert(p.BlendFrames(true)==8 && p.BlendFrames(false)==8);
  p.idle_blend_frames=20;
  assert(p.BlendFrames(true)==20 && p.BlendFrames(false)==8);
  assert(p.Blend(.3)==.3);
  p.blend_curve="quintic";
  assert(p.Blend(-1)==0 && p.Blend(2)==1 && std::abs(p.Blend(.5)-.5)<1e-12);
  // Zero endpoint velocity prevents a blend-weight jump at either seam.
  assert(p.Blend(1e-5)/1e-5 < 1e-7);
  p.interpolation="cubic";
  for (const auto& v : {std::array<double,4>{0,1,2,3}, {0,1,1,0}, {0,1,0,-1}, {-100,0,1,100}})
    for (int i=0;i<=100;++i) {
      double x=p.Interpolate(v[0],v[1],v[2],v[3],i/100.);
      assert(x>=std::min(v[1],v[2])-1e-12 && x<=std::max(v[1],v[2])+1e-12);
    }
  const double eps=1e-5;
  double vl=(p.Interpolate(0,1,2,4,1)-p.Interpolate(0,1,2,4,1-eps))/eps;
  double vr=(p.Interpolate(1,2,4,5,eps)-p.Interpolate(1,2,4,5,0))/eps;
  assert(std::abs(vl-vr)<1e-4);
  PlannerVelocityRamp ramp;
  for (double acceleration : {.25, .5, 1.}) {
    ramp.Reset();
    std::array<double,2> previous{};
    for (const auto target : {std::array<double,2>{0.,.5}, {0.,-.5}, {.5,0.}, {0.,0.}}) {
      for (int i=0;i<240;++i) {
        const auto value=ramp.Step(target,.02,acceleration);
        assert(std::hypot(value[0]-previous[0],value[1]-previous[1])<=.02*acceleration+1e-9);
        previous=value;
      }
      assert(previous==target);
    }
  }
  ramp.Step({1.,0.},.05,1.); ramp.Reset();
  assert((ramp.Step({0.,0.},.02,1.)==std::array<double,2>({0.,0.})));
  // Facing follows elapsed time, not keyboard repeat count or polling frequency.
  for (double dt : {.01,.02,.05}) for (double sign : {-1.,1.}) {
    PlannerYawCommand yaw;
    double angle=0.,previous=0.;
    for (int i=0;i<std::lround(1./dt);++i) {
      angle+=yaw.Step(sign,dt,.25,.5);
      assert(std::abs(yaw.Rate())<=.25+1e-12);
      assert(std::abs(yaw.Rate()-previous)<=.5*dt+1e-12);
      previous=yaw.Rate();
    }
    assert(std::abs(angle-sign*.1875)<1e-12);
    for (int i=0;i<std::lround(1./dt);++i) {
      yaw.Step(-sign,dt,.25,.5);
      assert(std::abs(yaw.Rate()-previous)<=.5*dt+1e-12);
      previous=yaw.Rate();
    }
    assert(std::abs(yaw.Rate()+sign*.25)<1e-12);
    assert(yaw.Step(0.,dt,.25,.5)==0. && yaw.Rate()==0.); // No queued turn after release.
    assert(std::abs(yaw.Step(sign,10.,.25,.5))<=.25*.05); // No catch-up jump after a stall.
    yaw.Reset(); assert(yaw.Rate()==0.);
  }
  const auto path=std::filesystem::temp_directory_path()/ ("anchor-tuning-"+std::to_string(getpid())+".json");
  for (const auto& j : {nlohmann::json{{"blend_frames",1.5}}, {{"replan_interval_s",.25}},
                       {{"look_ahead_frames",-1}}, {{"blend_curve","bad"}}, {{"typo",1}},
                       {{"idle_stand_hold",1}}, {{"heading_lead_bleed",1}}, {{"command_yaw_limits",1}}, {{"ramp_voluntary_stop",1}}, {{"keyboard_latched",1}}, {{"noncross_pairwise",1}}, {{"command_acceleration_mps2",.24}}, {{"idle_blend_frames",31}},
                       {{"idle_blend_frames",1.5}}, {{"idle_foot_max_correction_m",.01}},
                       {{"idle_foot_max_correction_m",.16}}, {{"command_yaw_rate_rad_s",0.}},
                       {{"command_inplace_yaw_rate_rad_s",-.1}}, {{"command_inplace_yaw_rate_rad_s",.09}},
                       {{"command_inplace_yaw_rate_rad_s",.81}}, {{"command_yaw_rate_rad_s",.81}}, {{"command_yaw_acceleration_rad_s2",.09}},
                       {{"command_yaw_acceleration_rad_s2",2.1}}}) {
    std::ofstream(path)<<j.dump(); bool rejected=false;
    try { PlannerTuning::Load(path.string()); } catch (const std::exception&) {rejected=true;}
    assert(rejected);
  }
  p.idle_stand_hold=true; p.heading_lead_bleed=true; p.command_yaw_limits=true;
  std::ofstream(path)<<p.Json().dump();
  assert(PlannerTuning::Load(path.string()).Json()==p.Json());
  for (double acceleration : {.25, .5, 1., 3.}) {
    std::ofstream(path)<<nlohmann::json{{"command_acceleration_mps2",acceleration}}.dump();
    assert(PlannerTuning::Load(path.string()).command_acceleration_mps2==acceleration);
  }
  assert(PlannerTuning{}.command_inplace_yaw_rate_rad_s==0.);
  p.command_inplace_yaw_rate_rad_s=.4;
  std::ofstream(path)<<p.Json().dump();
  assert(PlannerTuning::Load(path.string()).command_inplace_yaw_rate_rad_s==.4);
  assert(!PlannerTuning{}.ramp_voluntary_stop);
  assert(!PlannerTuning{}.keyboard_latched);
  std::ofstream(path)<<nlohmann::json{{"keyboard_latched",true}}.dump();
  assert(PlannerTuning::Load(path.string()).keyboard_latched);
  for (bool stop : {false, true}) {
    std::ofstream(path)<<nlohmann::json{{"ramp_voluntary_stop",stop}}.dump();
    assert(PlannerTuning::Load(path.string()).ramp_voluntary_stop==stop);
  }
  std::filesystem::remove(path);
}
