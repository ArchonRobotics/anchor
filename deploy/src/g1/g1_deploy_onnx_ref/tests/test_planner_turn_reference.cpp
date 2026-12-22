// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_turn_reference.hpp"
#include "planner_turn_arms.hpp"
#include <cassert>
#include <limits>
#include <vector>
int main() {
  using anchor::TurnDisplacement;
  for (double w : {-.8,-.5,.5,.8}) {
    auto full=TurnDisplacement(.5,0,w,2*M_PI/std::abs(w));
    assert(std::hypot(full[0],full[1])<1e-12);
    const double t=.7,h=1e-5;
    auto a=TurnDisplacement(.5,.2,w,t-h),b=TurnDisplacement(.5,.2,w,t+h);
    assert(std::abs(std::hypot(b[0]-a[0],b[1]-a[1])/(2*h)-std::hypot(.5,.2))<1e-8);
    auto r=TurnDisplacement(-.2,.5,w,t),p=TurnDisplacement(.5,.2,w,t);
    assert(std::abs(r[0]+p[1])<1e-12 && std::abs(r[1]-p[0])<1e-12);
  }
  // Terminal arc tangent and facing must agree even with no heading lead.
  for(double w : {-.8,.8}) {
    const double horizon=1.1,h=1e-5;
    const double vx=.5*std::cos(-w*horizon),vy=.5*std::sin(-w*horizon);
    const auto a=TurnDisplacement(vx,vy,w,horizon-h);
    const auto b=TurnDisplacement(vx,vy,w,horizon+h);
    assert(std::abs((b[0]-a[0])/(2*h)-.5)<1e-8);
    assert(std::abs((b[1]-a[1])/(2*h))<1e-8);
  }
  auto straight=TurnDisplacement(.5,-.3,0,1.1);
  assert(straight[0]==.5*1.1 && straight[1]==-.3*1.1);
  anchor::PlannerTurnCommand c;
  for (int sign : {-1,1}) {
    c.Reset();
    // Packetized heading crosses +/-pi without changing the rotation sign.
    for (int tick=0;tick<60;++tick) {
      c.Update(std::remainder(sign*(3.+(tick/2)*.1),2*M_PI),.1,.8);
      if (tick>6) assert(std::abs(c.Rate()-sign*.5)<1e-8);
    }
    assert(c.Active()); c.Applied();
    assert(!c.Replan(true,false,.4)); assert(c.Replan(false,true,.4));
    for(int tick=0;tick<5;++tick)c.Update(sign*(3.+29*.1),.1,.8);
    assert(!c.Active() && c.Rate()==0 && c.Replan(false,false,.4));
    c.Applied(); assert(!c.Replan(false,false,.4));
  }
  c.Reset();
  c.Update(0,.1,.8);
  for (int tick=1;tick<=12;++tick) c.Update(tick*.2,.1,.8);
  assert(std::abs(c.Rate()-.8)<1e-8); // bounded despite large heading steps
  c.Applied();
  for(int tick=1;tick<=4;++tick) {
    c.Update((12+tick)*.2,.1,.8);
    assert(c.Replan(true,false,.4)==(tick==4));
  }
  c.Reset();
  for (int tick=0;tick<20;++tick) c.Update(.5,.1,.8);
  assert(!c.Active() && !c.Replan(false,false,.4));
  assert(c.Replan(true,false,.4)); // straight commands keep their old behavior
  c.Update(std::numeric_limits<double>::quiet_NaN(),.1,.8);
  assert(!c.Active());
  // Turning arms never touch root, waist or legs; old profiles stay unchanged.
  anchor::PlannerTurnArms arms;
  std::array<float,36> output{},context{};
  output.fill(1.2f); context.fill(.1f);
  const auto original=output;
  arms.Guide(output.data(),context.data(),1.);
  assert(output==original);
  nlohmann::json arm_settings={{"turning_arm_reference",{
      {"blend_s",.6},{"joint_angles_rad",std::vector<float>(14,.35f)}}}};
  arms.Configure(arm_settings);
  assert(arms.Applies(0,.2) && !arms.Applies(1,0.));
  arm_settings["turning_arm_reference"]["during_locomotion"]=true;
  arms.Configure(arm_settings);
  for(int mode:{0,1,2})assert(arms.Applies(mode,0.));
  assert(!arms.Applies(3,.2));
  for(double t:{0.,.1,.3,.6,1.}) {
    output=original;arms.Guide(output.data(),context.data(),t);
    for(int j=0;j<22;++j)assert(output[j]==original[j]);
    for(int j=22;j<36;++j) {
      assert(output[j]>=context[j] && output[j]<=.350001f);
      if(t==0.)assert(output[j]==context[j]);
      if(t>=.6)assert(std::abs(output[j]-.35f)<1e-6);
    }
  }
  for(auto bad: {nlohmann::json(0.),nlohmann::json(3.),nlohmann::json("bad")}) {
    auto invalid=arm_settings;invalid["turning_arm_reference"]["blend_s"]=bad;
    bool threw=false;try{arms.Configure(invalid);}catch(const std::exception&){threw=true;}
    assert(threw);
  }
  arms.Configure(nlohmann::json::object());
  output=original;arms.Guide(output.data(),context.data(),1.);assert(output==original);
}
