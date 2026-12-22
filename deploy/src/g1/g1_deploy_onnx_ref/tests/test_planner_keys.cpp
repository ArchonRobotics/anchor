#include "input_interface/planner_keys.hpp"
#include "planner_turn_reference.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

static double Delta(double a, double b) { return std::remainder(a-b,2*M_PI); }
static void Near(double a,double b) { assert(std::abs(a-b)<1e-9); }

int main() {
  PlannerTuning t; t.command_inplace_yaw_rate_rad_s=.4;
  PlannerKeys k; k.Configure(t);
  assert(k.Movement().locomotion_mode==0);
  // Pico shaping is integrated without changing keyboard or Unitree mapping.
  k.Reset();
  for(int tick=0;tick<=100;++tick) k.FeedAxes(0.,1.,0.,2,tick*.01,true);
  Near(k.Movement().movement_speed,.5);
  k.FeedAxes(0.,-1.,0.,2,1.01,true);
  assert(k.Movement().movement_direction[0]>=0.);
  bool zero=false,reverse=false;
  for(int tick=102;tick<=300;++tick) {
    k.FeedAxes(0.,-1.,0.,2,tick*.01,true);
    if(k.Movement().locomotion_mode==0) zero=true;
    if(k.Movement().movement_direction[0]<0.) {assert(zero);reverse=true;}
  }
  assert(reverse);Near(k.Movement().movement_speed,.5);
  k.FeedAxes(0.,-1.,0.,0,3.01,true);
  assert(k.Movement().locomotion_mode==0); // Explicit IDLE cancels immediately.
  k.Reset();k.FeedAxes(0.,0.,0.,2,3.02,true);
  assert(k.Movement().locomotion_mode==0); // No resumed braking tail.
  k.Reset();
  k.Feed("w",1.); assert(k.Movement().locomotion_mode==1 && k.speed==.3);
  k.Feed("00",1.1); assert(k.speed==.5);
  k.Feed("0",1.2); assert(k.speed==.5);
  k.Feed("999",1.3); assert(k.speed==.3);
  k.Feed("2w",1.4); assert(k.speed==.5);
  k.Feed("",2.); assert(k.Movement().locomotion_mode==0);

  // Compare real input classes with the unchanged standalone Unitree formula.
  // Cover both signs, both gait speeds, moving/inplace and the planner limiter.
  for(double sign : {-1.,1.}) for(int gait : {1,2}) for(bool moving : {false,true}) {
    PlannerKeys keyboard, pico;
    keyboard.Configure(t); pico.Configure(t);
    const char key=moving ? (sign>0?',':'.') : (sign>0?'q':'e');
    keyboard.Feed(std::string(1,char('0'+gait))+key,0.);
    pico.FeedAxes(0.,moving?1.:0.,-sign,gait,0.);
    double unitree_axis=0.,unitree_yaw=0.;
    anchor::PlannerTurnCommand measured;
    measured.Update(0.,.1,.8);
    for(int tick=1;tick<=400;++tick) {
      unitree_axis=.7*unitree_axis+.3*sign;
      if(std::abs(unitree_axis)>.05) unitree_yaw+=.02*unitree_axis;
      keyboard.Feed(std::string(1,key),tick*.01);
      pico.FeedAxes(0.,moving?1.:0.,-sign,gait,tick*.01);
      Near(Delta(keyboard.yaw,unitree_yaw),0.);
      Near(Delta(pico.yaw,unitree_yaw),0.);
      Near(Delta(pico.yaw,keyboard.yaw),0.);
      assert(keyboard.Movement().locomotion_mode==(moving?gait:0));
      if(moving) {
        Near(keyboard.direction[0],std::cos(keyboard.yaw));
        Near(keyboard.direction[1],std::sin(keyboard.yaw));
      }
      if(tick%10==0) measured.Update(pico.yaw,.1,.8);
    }
    Near(measured.Rate(),sign*.8);
  }

  // The current profile bounds both keyboard and axis input while keeping
  // the public mapping. Compare to an independent acceleration integral.
  PlannerTuning bounded;
  bounded.command_yaw_limits=true;
  bounded.command_yaw_rate_rad_s=.2;
  bounded.command_inplace_yaw_rate_rad_s=.6;
  for(double sign:{-1.,1.}) for(bool moving:{false,true}) {
    PlannerKeys keys,axes; keys.Configure(bounded); axes.Configure(bounded);
    const char key=moving?(sign>0?',':'.'):(sign>0?'q':'e');
    keys.Feed(std::string(1,key),0.);axes.FeedAxes(0.,moving?1.:0.,-sign,1,0.);
    double expected=0.,rate=0.;
    for(int tick=1;tick<=200;++tick) {
      const double next=std::min(moving?.2:.6,rate+.5*.01);
      expected+=sign*(rate+next)*.005;rate=next;
      keys.Feed(std::string(1,key),tick*.01);
      axes.FeedAxes(0.,moving?1.:0.,-sign,1,tick*.01);
      Near(Delta(keys.yaw,expected),0.);Near(Delta(axes.yaw,expected),0.);
    }
    const double yaw=keys.yaw;
    keys.Feed("",2.51);Near(keys.yaw,yaw);
    keys.Feed("r",2.52);Near(keys.yaw,yaw);
    axes.FeedAxes(0.,0.,0.,0,2.01);Near(Delta(axes.yaw,expected),0.);
    keys.Reset();keys.Feed("q",0.);keys.Feed("q",.01);
    Near(keys.yaw,.000025);
    keys.Feed("q",1.);Near(keys.yaw,.000025); // No stalled-clock catch-up.
  }

  // Q/E are pure rotation immediately after any translation, including a
  // combined terminal batch; no 500ms carry-over from the old direction.
  for(char move : std::string("wWasSdD,.")) for(char turn : std::string("qQeE")) {
    k.Configure(t); k.Feed(std::string("100")+move,0.);
    k.Feed(std::string(1,turn),.01);
    assert(k.Movement().locomotion_mode==0);
    assert((k.direction==std::array<double,3>{}));
    k.Configure(t); k.Feed(std::string(1,move)+turn,0.);
    assert(k.Movement().locomotion_mode==0);
    // A later explicit translation is allowed and cancels keyboard turning.
    const double heading=k.yaw;
    k.Feed("W",.01); Near(k.yaw,heading);
    assert(k.Movement().locomotion_mode==1);
  }

  for(char key : std::string("aAdD")) {
    k.Configure(t);
    const double side=(key=='a'||key=='A')?1.:-1.;
    for(int tick=0;tick<=50;++tick) {
      k.Feed(std::string(1,key),tick*.02);
      Near(k.yaw,0.); Near(k.direction[0],0.); Near(k.direction[1],side);
    }
    k.Feed("",1.51); assert(k.Movement().locomotion_mode==0);
  }
  // Timeout/IDLE/STOP/reset cancel turn intent and cannot leave a filter tail.
  for(const std::string stop : {"r", "R", "`", " ", "r,.", "rQW"}) {
    k.Reset(); k.Feed("q",0.);
    for(int tick=1;tick<=20;++tick) k.Feed("q",tick*.01);
    const double heading=k.yaw;
    k.Feed(stop,.21); Near(k.yaw,heading);
    assert(k.Movement().locomotion_mode==0);
    k.Feed("",.22); Near(k.yaw,heading);
  }
  k.Reset(); k.Feed("q",0.); k.Feed("q",.01);
  double heading=k.yaw;
  k.Feed("",.52); Near(k.yaw,heading);
  k.Feed("",.53); Near(k.yaw,heading);
  k.Reset(); Near(k.yaw,0.); assert(k.Movement().locomotion_mode==0);
  k.FeedAxes(0.,1.,1.,0,0.); assert(k.Movement().locomotion_mode==0);
  k.FeedAxes(0.,1.,0.,1,.01); Near(k.direction[0],1.); Near(k.direction[1],0.);
  k.FeedAxes(1.,0.,0.,2,.02); Near(k.direction[0],0.); Near(k.direction[1],-1.);
  k.FeedAxes(0.,0.,1.,2,.03); heading=k.yaw;
  k.FeedAxes(0.,0.,1.,0,.04); Near(k.yaw,heading);
  assert(k.Movement().locomotion_mode==0);
  std::cout<<"PASS Unitree/Pico/keyboard turn parity, planner 0.8 limit, immediate Q/E, speed presets, watchdog, stop and reset\n";
}
