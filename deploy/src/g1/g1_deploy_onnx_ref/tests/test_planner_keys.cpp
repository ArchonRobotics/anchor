#include "input_interface/planner_keys.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
int main() {
 PlannerTuning t;t.command_inplace_yaw_rate_rad_s=.4;PlannerKeys k;k.Configure(t);
 assert(k.Movement().locomotion_mode==0);
 k.Feed("w",1.);assert(k.Movement().locomotion_mode==1 && k.speed==.3);
 k.Feed("00",1.1);assert(k.speed==.5);k.Feed("0",1.2);assert(k.speed==.5);
 k.Feed("999",1.3);assert(k.speed==.3);k.Feed("2w",1.4);assert(k.speed==.5);
 k.Feed("",2.);assert(k.Movement().locomotion_mode==0);
 k.Configure(t);k.Feed("q",0.);double prev=0.;
 for(int i=1;i<=100;i++){k.Feed("q",i*.02);assert(std::abs(k.yaw-prev)<=.4*.02+1e-12);prev=k.yaw;assert(k.Movement().locomotion_mode==0);}
 assert(k.yaw>.5 && k.yaw<.81);k.Feed("r",2.02);
 for(int i=102;i<160;i++)k.Feed("",i*.02);
 double stopped=k.yaw;k.Feed("",4.);assert(std::abs(k.yaw-stopped)<1e-12);
 // Lateral motion must keep its heading and work in both letter cases.
 for(char key : std::string("aAdD")) {
   k.Configure(t);
   const double side=(key=='a'||key=='A')?1.:-1.;
   for(int i=0;i<=50;i++) {
     k.Feed(std::string(1,key),i*.02);
     assert(k.Movement().locomotion_mode==1 && k.yaw==0.);
     assert(k.direction[0]==0. && k.direction[1]==side);
   }
   k.Feed("",1.51);assert(k.Movement().locomotion_mode==0);
 }
 // Comma/period turn while moving along the current facing direction.
 for(char key : std::string(",.")) {
   k.Configure(t);prev=0.;
   const double sign=key==','?1.:-1.;
   for(int i=0;i<=100;i++) {
     k.Feed(std::string(1,key),i*.02);
     assert(sign*(k.yaw-prev)>=-1e-12 && std::abs(k.yaw-prev)<=.25*.02+1e-12);
     prev=k.yaw;
     assert(k.Movement().locomotion_mode==1);
     assert(std::abs(k.direction[0]-std::cos(k.yaw))<1e-12);
     assert(std::abs(k.direction[1]-std::sin(k.yaw))<1e-12);
   }
   assert(sign*k.yaw>.4);
   // Switching to strafe cancels the held turn after its deceleration.
   for(int i=101;i<=150;i++) k.Feed("a",i*.02);
   stopped=k.yaw;k.Feed("A",3.02);assert(std::abs(k.yaw-stopped)<1e-12);
   assert(std::abs(k.direction[0]+std::sin(k.yaw))<1e-12);
   assert(std::abs(k.direction[1]-std::cos(k.yaw))<1e-12);
   k.Feed("r,.",3.04);assert(k.Movement().locomotion_mode==0);
 }
 k.Reset();assert(k.yaw==0. && k.Movement().locomotion_mode==0);
 k.FeedAxes(0.,1.,0.,0,0.);assert(k.Movement().locomotion_mode==0);
 k.FeedAxes(0.,1.,0.,1,.02);assert(k.Movement().locomotion_mode==1 && k.speed==.3);
 assert(k.direction[0]==1. && k.direction[1]==0.);
 k.FeedAxes(1.,0.,0.,2,.04);assert(k.Movement().locomotion_mode==2 && k.speed==.5);
 assert(k.direction[0]==0. && k.direction[1]==-1.);
 k.Reset();k.FeedAxes(0.,0.,1.,1,0.);prev=0.;
 for(int i=1;i<=100;i++){k.FeedAxes(0.,0.,1.,1,i*.02);assert(k.yaw<=prev && std::abs(k.yaw-prev)<=.4*.02+1e-12);prev=k.yaw;}
 for(int i=101;i<=150;i++)k.FeedAxes(0.,0.,0.,1,i*.02);
 stopped=k.yaw;k.FeedAxes(0.,0.,0.,1,3.02);assert(std::abs(k.yaw-stopped)<1e-12);
 std::cout<<"PASS WASD strafing, comma/period moving turns, speed presets, watchdog, stop and reset\n";
}
