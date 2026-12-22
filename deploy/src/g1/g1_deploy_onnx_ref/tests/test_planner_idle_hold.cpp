// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_idle_hold.hpp"
#include "policy_parameters.hpp"
#include <cassert>
#include <iostream>
#include <limits>

int main(int argc,char** argv) {
  assert(argc==2); RobotFK fk(argv[1]);
  SparseRobotLinkIndices links{fk.FindNodeIndex("pelvis"),fk.FindNodeIndex("left_wrist_yaw_link"),
    fk.FindNodeIndex("right_wrist_yaw_link"),fk.FindNodeIndex("left_ankle_roll_link"),fk.FindNodeIndex("right_ankle_roll_link")};
  std::array<double,29> joints{};
  for (int i=0;i<29;++i) joints[i]=default_angles[mujoco_to_isaaclab[i]];
  SparseHumanWindow canonical;
  assert(BuildSparseRobotHoldWindow(fk,{0.,0.,0.},{1.,0.,0.,0.},joints,links,canonical));
  auto displaced=joints; displaced[0]+=.07;
  const auto yaw=euler_z_to_quat_d(.6);
  PlannerStandMeasurement measurement;
  assert(measurement.Update(fk,links,yaw,displaced,.02) && measurement.speed==0.);
  const auto measured=measurement.window;
  auto live=measured;
  for (int f=1;f<5;++f) live.positions[f*5][0]+=.02*f;
  PlannerIdleHold hold;
  SparseHumanWindow target;
  auto step=[&](bool idle,double speed=0.,double tilt=0.) {
    target=live;
    assert(hold.Apply(target,{1.,0.,0.,0.},measured,canonical,idle,speed,tilt));
  };
  step(true);
  for (int f=1;f<5;++f) for (int p=0;p<5;++p) for (int a=0;a<3;++a)
    assert(std::abs(target.positions[f*5+p][a]-measured.positions[5+p][a])<1e-12);
  for (int i=0;i<50;++i) step(true);
  assert(std::string(hold.Name())=="IDLE_HOLD");
  const auto settled=target;
  // Measured pitch sway must not move the stand target or remove tracking error.
  const std::array<double,4> pitch{std::cos(.01),0.,std::sin(.01),0.};
  assert(measurement.Update(fk,links,quat_mul_d(yaw,pitch),displaced,.02));
  assert(measurement.speed>0.);
  target=live;
  assert(hold.Apply(target,{1.,0.,0.,0.},measurement.window,canonical,true,measurement.speed,measurement.tilt));
  assert(target.positions==settled.positions && target.orientations==settled.orientations);
  for (int f=1;f<5;++f) assert((target.positions[f*5]==std::array<double,3>{0.,0.,0.}));
  std::vector<double> observation;
  assert(BuildSparseObservationV1(fk,target,{1.,0.,0.,0.},quat_mul_d(yaw,pitch),displaced,links,observation));
  double error=0.; for (int i=60;i<108;++i) error+=std::abs(observation[i]); assert(error>.01);
  step(false); assert(target.positions==settled.positions);
  for (int i=0;i<10;++i) step(false);
  assert(std::string(hold.Name())=="TRACKING");
  assert(target.positions[20][0]>target.positions[5][0]);
  for (int i=0;i<20;++i) step(true,.2);
  assert(!hold.Holding());
  for (int i=0;i<20;++i) step(true,0.,.3);
  assert(!hold.Holding());
  for (int i=0;i<20;++i) step(false);
  assert(!hold.Holding());
  for (int i=0;i<4;++i) step(true);
  assert(!hold.Holding()); step(true); assert(hold.Holding());
  for (int i=0;i<12;++i) step(true);
  assert(std::string(hold.Name())=="IDLE_HOLD");
  hold.Reset(); step(true); assert(target.positions[8]==measured.positions[8]);
  step(false); assert(std::string(hold.Name())=="BLENDING");
  assert(!hold.Apply(target,{1.,0.,0.,0.},measured,canonical,true,
                     std::numeric_limits<double>::quiet_NaN(),0.));
  measurement.Reset(); assert(measurement.Update(fk,links,yaw,joints,.02) && measurement.speed==0.);
  for (double sign:{-1.,1.}) {
    PlannerHeadingLead heading;
    const auto robot=euler_z_to_quat_d(sign*(M_PI-.1));
    const auto reference=euler_z_to_quat_d(sign*(M_PI+.9));
    auto alignment=heading.Apply({1.,0.,0.,0.},reference,robot,.02);
    double lead=std::remainder(calc_heading_d(quat_mul_d(alignment,reference))-calc_heading_d(robot),2.*M_PI);
    assert(std::abs(lead-sign*M_PI/6.*std::exp(-.01))<1e-12);
    for (int i=0;i<99;++i) alignment=heading.Apply({1.,0.,0.,0.},reference,robot,.02);
    lead=std::remainder(calc_heading_d(quat_mul_d(alignment,reference))-calc_heading_d(robot),2.*M_PI);
    assert(std::abs(lead-sign*M_PI/6.*std::exp(-1.))<1e-10);
    heading.Reset(); alignment=heading.Apply(robot,{1.,0.,0.,0.},robot,.02);
    assert(std::abs(std::remainder(calc_heading_d(alignment)-calc_heading_d(robot),2.*M_PI))<1e-12);
  }
  std::cout<<"PASS: measured entry, pelvis-relative hold, stable stop gate, restart, heading cap/decay\n";
}
