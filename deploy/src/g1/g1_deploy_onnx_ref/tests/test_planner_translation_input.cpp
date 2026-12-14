#include "input_interface/planner_translation_input.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <string>

using Vec=PlannerTranslationInput::Vec;
static double Norm(Vec v) { return std::hypot(v[0],v[1]); }
static void Near(double a,double b) { assert(std::abs(a-b)<1e-8); }
int main() {
  for(double dt : {.01,.02}) for(int axis : {0,1}) for(double sign : {-1.,1.}) {
    PlannerTranslationInput p;
    auto feed=[&](double value) { return p.Step(axis==1?-value:0.,axis==0?value:0.,.5,dt); };
    Vec v{};
    for(int i=0;i<int(1./dt);++i) v=feed(sign);
    Near(v[axis],sign*.5); Near(v[1-axis],0.);
    double first_zero=-1.,first_reverse=-1.;
    Vec previous=v; double previous_change=0.;
    for(int i=1;i<=int(2./dt);++i) {
      const double now=i*dt;v=feed(-sign);
      Near(v[1-axis],0.);assert(Norm(v)<=.5+1e-9);
      if(v!=previous) {
        assert(Norm({v[0]-previous[0],v[1]-previous[1]})<=now-previous_change+1e-8);
        previous_change=now;previous=v;
      }
      if(Norm(v)<1e-9 && first_zero<0.) first_zero=now;
      if(sign*v[axis]<-1e-9 && first_reverse<0.) first_reverse=now;
    }
    assert(first_zero>=.45 && first_zero<.65);
    assert(first_reverse-first_zero>=.20-1e-8);
    Near(v[axis],-sign*.5);
    p.Reset();Near(Norm(p.Step(0.,0.,.5,dt)),0.);
  }
  // Nonzero output changes are separated by at least 200 ms, including
  // irregular control intervals. This leaves a 160 ms trajectory blend room.
  for(double preset : {.3,.5}) {
    PlannerTranslationInput q; Vec last{}; double time=0.,last_change=0.;
    for(int i=0;i<300;++i) {
      const double dt=i%2?.008:.012;time+=dt;
      const auto next=q.Step(0.,i<100?1.:-1.,preset,dt);
      if(next!=last) {
        if(Norm(next)>1e-9)assert(time-last_change>=.20-1e-8);
        last_change=time;last=next;
      }
    }
    Near(last[0],-preset);
  }
  // Neutral cannot erase reversal history while still decelerating.
  PlannerTranslationInput p;
  for(int i=0;i<100;++i)p.Step(0.,1.,.5,.01);
  p.Step(0.,0.,.5,.01);
  auto v=p.Step(0.,-1.,.5,.01);assert(v[0]>=0.);
  bool saw_zero=false,saw_negative=false;
  for(int i=0;i<160;++i) {
    v=p.Step(0.,-1.,.5,.01);
    if(Norm(v)<1e-9)saw_zero=true;
    if(v[0]<0.) {assert(saw_zero);saw_negative=true;}
  }
  assert(saw_negative);
  // A 90-degree request brakes along the old direction before starting anew.
  p.Reset();for(int i=0;i<100;++i)p.Step(0.,1.,.5,.01);
  saw_zero=false;
  for(int i=0;i<200;++i) {
    v=p.Step(-1.,0.,.5,.01);
    if(Norm(v)<1e-9)saw_zero=true;
    if(v[1]>.01)assert(saw_zero);
  }
  Near(v[0],0.);Near(v[1],.5);
  // No output chatter near a direction-bin boundary or neutral threshold.
  p.Reset();for(int i=0;i<100;++i)p.Step(0.,1.,.5,.01);
  for(int i=0;i<200;++i) {
    double angle=(i%2?24.:21.)*M_PI/180.;
    v=p.Step(-std::sin(angle),std::cos(angle),.5,.01);
    Near(v[0],.5);Near(v[1],0.);
  }
  p.Reset();for(int i=0;i<100;++i)Near(Norm(p.Step(0.,.14,.5,.01)),0.);
  for(int i=0;i<100;++i)p.Step(0.,.16,.5,.01);
  for(int i=0;i<100;++i)Near(p.Step(0.,.12,.5,.01)[0],.5);
  for(int i=0;i<100;++i)v=p.Step(0.,.09,.5,.01);
  Near(Norm(v),0.);
  // Changing intent while settling uses the latest intent, never a queue.
  p.Reset();for(int i=0;i<100;++i)p.Step(0.,1.,.5,.01);
  for(int i=0;i<100 && std::string(p.Phase())!="settle";++i)p.Step(0.,-1.,.5,.01);
  assert(std::string(p.Phase())=="settle");
  for(int i=0;i<120;++i) {v=p.Step(0.,0.,.5,.01);Near(Norm(v),0.);}
  for(double bad_dt : {0.,-.01,.1,std::numeric_limits<double>::quiet_NaN()}) {
    for(int i=0;i<100;++i)p.Step(0.,1.,.5,.01);
    Near(Norm(p.Step(0.,1.,.5,bad_dt)),0.);
    Near(Norm(p.Step(0.,0.,.5,.01)),0.);
  }
  std::cout<<"PASS forward/back and lateral reversals, zero dwell, neutral crossing, 90-degree switch, direction/neutral hysteresis, no queued motion, reset\n";
}
