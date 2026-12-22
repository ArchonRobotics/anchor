// Shared Planner keyboard commands for standalone and live-input sessions.
// Copyright (c) 2026 Archon Robotics. See NOTICE.
#pragma once
#include "../locomotion_planner.hpp"
#include "../planner_tuning.hpp"
#include "planner_turn_input.hpp"
#include "planner_translation_input.hpp"
#include <string>

class PlannerKeys {
 public:
  void Configure(const PlannerTuning& tuning) {
    tuning_=tuning;
    Reset();
  }
  void Reset() {
    mode=1; speed=.3; yaw=0.; last_move=-1.; direction={0.,0.,0.};
    speed_index_=0; local_direction_={0.,0.}; last_turn_=-1.; turn_=0.; last_time_=-1.;
    yaw_command_.Reset();
    bounded_yaw_.Reset();
    translation_command_.Reset();
  }
  void Feed(const std::string& keys, double now) {
    const double dt=last_time_>=0. ? now-last_time_ : 0.;
    for(char ch:keys) {
      if(ch=='1'||ch=='2') mode=ch-'0';
      if(mode==1 && ch=='9') speed_index_=std::max(0,speed_index_-1);
      if(mode==1 && ch=='0') speed_index_=std::min(2,speed_index_+1);
      if(ch=='q'||ch=='Q'||ch==',') {turn_=1.;last_turn_=now;}
      if(ch=='e'||ch=='E'||ch=='.') {turn_=-1.;last_turn_=now;}
      if(ch=='w'||ch=='W'||ch=='s'||ch=='S'||ch=='a'||ch=='A'||ch=='d'||ch=='D') turn_=0.;
      switch(ch) {
        case 'q':case 'Q':case 'e':case 'E':
          local_direction_={0.,0.};last_move=-1.;break;
        case 'w':case 'W':case ',':case '.':local_direction_={1.,0.};last_move=now;break;
        case 's':case 'S':local_direction_={-1.,0.};last_move=now;break;
        case 'a':case 'A':local_direction_={0.,1.};last_move=now;break;
        case 'd':case 'D':local_direction_={0.,-1.};last_move=now;break;
      }
    }
    const bool stop=keys.find_first_of("rR` ")!=std::string::npos;
    if(now-last_move>.5 || stop) local_direction_={0.,0.};
    if(stop) turn_=0.;
    const double turn=now-last_turn_<=.5 && !stop ? turn_ : 0.;
    // Explicit cancel and the keyboard lease expire without a filtered tail.
    if(turn==0.) yaw_command_.Reset();
    yaw=std::remainder(yaw+Turn(turn,dt,local_direction_[0]!=0. || local_direction_[1]!=0.),2*M_PI);
    const double c=std::cos(yaw),s=std::sin(yaw);
    direction={c*local_direction_[0]-s*local_direction_[1],s*local_direction_[0]+c*local_direction_[1],0.};
    speed=mode==1 ? kSpeeds[speed_index_] : .5;
    last_time_=now;
  }
  void FeedAxes(double lateral, double forward, double turn, int gait, double now,
                bool pico_translation = false) {
    const double dt=last_time_>=0. ? now-last_time_ : 0.;
    mode=gait; speed=gait==2?.5:.3;
    const double norm=std::hypot(lateral,forward);
    const bool moving=gait!=0 && norm>.1;
    const double desired_turn=gait? -turn:0.;
    if(gait==0) yaw_command_.Reset();
    yaw=std::remainder(yaw+Turn(desired_turn,dt,moving),2*M_PI);
    const double c=std::cos(yaw),s=std::sin(yaw);
    direction=moving?std::array<double,3>{(c*forward+s*lateral)/norm,(s*forward-c*lateral)/norm,0.}:std::array<double,3>{};
    if(pico_translation && gait!=0) {
      const auto v=translation_command_.Step(lateral,forward,speed,dt);
      speed=std::hypot(v[0],v[1]);
      direction=speed>1e-9?std::array<double,3>{(c*v[0]-s*v[1])/speed,(s*v[0]+c*v[1])/speed,0.}:std::array<double,3>{};
    } else translation_command_.Reset();
    last_time_=now;
  }
  MovementState Movement() const {
    const bool moving=direction[0]!=0. || direction[1]!=0.;
    return MovementState(moving?mode:0,direction,{std::cos(yaw),std::sin(yaw),0.},moving?speed:-1.,-1.);
  }
  int mode=1; double speed=.3,yaw=0.,last_move=-1.;
  const char* TranslationPhase() const { return translation_command_.Phase(); }
  std::array<double,3> direction{0.,0.,0.};
 private:
  double Turn(double intent,double dt,bool moving) {
    if(!tuning_.command_yaw_limits) return yaw_command_.Step(intent,dt);
    if(!std::isfinite(dt) || dt<=0. || dt>.05) { bounded_yaw_.Reset(); return 0.; }
    const double limit=!moving && tuning_.command_inplace_yaw_rate_rad_s>0.
        ? tuning_.command_inplace_yaw_rate_rad_s : tuning_.command_yaw_rate_rad_s;
    return bounded_yaw_.Step(std::abs(intent)<.05?0.:intent,dt,limit,tuning_.command_yaw_acceleration_rad_s2);
  }
  PlannerTuning tuning_;
  PlannerYawCommand bounded_yaw_;
  static constexpr double kSpeeds[3]={.3,.4,.5};
  int speed_index_=0;
  double last_time_=-1.,last_turn_=-1.,turn_=0.;
  std::array<double,2> local_direction_{};
  PlannerTurnInput yaw_command_;
  PlannerTranslationInput translation_command_;
};
