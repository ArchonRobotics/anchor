// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_reference_cycle.hpp"
#include <cassert>
#include <iostream>
using J=nlohmann::json;
std::array<float,36> context(double yaw=0,double x=1,double y=2) {
 std::array<float,36> p{};p[0]=x;p[1]=y;p[2]=.78;p[5]=std::sin(yaw/2);p[6]=std::cos(yaw/2);p[8]=.1;return p;
}
std::array<float,36> output(double yaw=0) {auto p=context(yaw);p[3]=p[6];p[4]=p[5]=0;p[6]=std::sin(yaw/2);return p;}
double yaw(const std::array<float,36>& p) {Eigen::Quaterniond q(p[3],p[4],p[5],p[6]);auto f=q*Eigen::Vector3d::UnitX();return std::atan2(f.y(),f.x());}
int main() {
 J c; c["nominal_yaw_rate_rad_s"]=1.;c["qpos_xyzw"]=J::array();c["root_phase_xy_yaw"]=J::array();
 for(int f=0;f<30;++f) {
  auto p=context(0,0,0);double phase=2*M_PI*f/30.;p[7]=.2*std::sin(phase);p[8]=.1*std::cos(phase);c["qpos_xyzw"].push_back(p);
  c["root_phase_xy_yaw"].push_back(std::array<double,3>{.02*std::sin(phase),.03*std::cos(phase),.1*std::sin(phase)});
 }
 J settings;settings["inplace_turn_cycles"]={{"pose_prior_weight",1.},{"guide_root_xy_phase",true},{"guide_root_yaw_phase",true},{"left",c},{"right",c}};
 anchor::PlannerReferenceCycle a;a.Configure(settings);auto ctx=context(3.13);assert(a.Prepare(1.,ctx.data()));
 auto p=output(3.13);auto unchanged=p;a.RootGuide(p.data(),0);assert(p==unchanged);
 a.RootGuide(p.data(),1.);assert(std::abs(std::remainder(yaw(p)-4.13,2*M_PI))<1e-6);assert(std::abs(p[2]-.78)<1e-6);
 // Predict a future pose, then advance the command clock/replan. The same
 // physical timestamp must still give the same root; context changes cannot
 // rematch or reanchor an already active source cycle.
 auto future=output(3.13);a.RootGuide(future.data(),.6);
 a.Advance(1.,.1);auto other=context(-1.,99.,99.);a.Prepare(1.,other.data());auto later=output(3.13);a.RootGuide(later.data(),.5);
 for(int j=0;j<7;++j)assert(std::abs(future[j]-later[j])<2e-6);
 // Periodic boundary has continuous pose with no position/yaw reset.
 anchor::PlannerReferenceCycle b;b.Configure(settings);b.Prepare(1.,ctx.data());auto before=output(3.13),after=before;b.RootGuide(before.data(),1.-1e-5);b.RootGuide(after.data(),1.+1e-5);
 assert(std::hypot(after[0]-before[0],after[1]-before[1])<1e-5);assert(std::abs(std::remainder(yaw(after)-yaw(before),2*M_PI))<1e-4);
 // SE2 equivariance: turning the initial context rotates/translates the path.
 anchor::PlannerReferenceCycle local;local.Configure(settings);auto z=context(0,0,0);local.Prepare(1,z.data());auto lp=output();local.RootGuide(lp.data(),.6);
 Eigen::Vector2d v(lp[0],lp[1]);Eigen::Rotation2Dd rot(3.13);Eigen::Vector2d expected=Eigen::Vector2d(1,2)+rot*v;
 assert(std::hypot(future[0]-expected.x(),future[1]-expected.y())<1e-6);
 // Source xy/yaw guidance is opt-in; old profiles remain bitwise untouched.
 auto disabled=settings;disabled["inplace_turn_cycles"]["guide_root_xy_phase"]=false;disabled["inplace_turn_cycles"]["guide_root_yaw_phase"]=false;anchor::PlannerReferenceCycle no;no.Configure(disabled);no.Prepare(1,z.data());p=output();unchanged=p;no.RootGuide(p.data(),.6);assert(p==unchanged);
 // Reset/reversal reanchors exactly at its new context, invalid profiles fail.
 a.Advance(0,.1);a.Prepare(-1,other.data());p=output(-1);p[0]=99;p[1]=99;unchanged=p;a.RootGuide(p.data(),0);assert(p==unchanged);
 auto bad=settings;bad["inplace_turn_cycles"]["left"]["root_phase_xy_yaw"][0][0]=1.;bool thrown=false;try{anchor::PlannerReferenceCycle q;q.Configure(bad);}catch(const std::runtime_error&){thrown=true;}assert(thrown);
 std::cout<<"PASS root phase clock continuity, SE2 equivariance, wrap continuity, exact context, optional behavior and bounds\n";
}
