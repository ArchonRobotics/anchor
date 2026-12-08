// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_translation_cycle.hpp"
#include <cassert>
#include <iostream>
using J=nlohmann::json;
int main(){J clip;clip["nominal_speed_mps"]=.3;clip["qpos_xyzw"]=J::array();for(int f=0;f<30;++f){std::array<float,36> p{};p[0]=.02*std::sin(2*M_PI*f/30);p[2]=.78;p[6]=1;p[7]=.2*std::sin(2*M_PI*f/30);p[8]=.1*std::cos(2*M_PI*f/30);clip["qpos_xyzw"].push_back(p);}J config;config["lateral_reference_cycles"]={{"pose_prior_weight",1.},{"speed_ramp_s",.35},{"left",clip},{"right",clip}};anchor::PlannerTranslationCycle c;c.Configure(config);std::array<float,36> ctx{};ctx[2]=.78;ctx[6]=1;ctx[8]=.1;assert(c.Prepare({0,.3},0,ctx.data(),{0,0},true));
 auto a=ctx;c.Condition(a.data(),0);for(int j=0;j<36;++j)assert(std::abs(a[j]-ctx[j])<1e-6);
 auto before=ctx;c.Condition(before.data(),.8);c.Advance(.1);auto bogus=ctx;bogus[7]=99;bogus[0]=99;c.Prepare({0,.3},0,bogus.data(),{0,0},true);auto after=ctx;c.Condition(after.data(),.7);for(int j=0;j<36;++j)assert(std::abs(before[j]-after[j])<2e-6);
 // A speed change preserves path position, orientation, gait phase and initial velocity.
 for(int i=0;i<5;++i)c.Advance(.1);auto now=ctx,next=ctx;c.Condition(now.data(),0);c.Condition(next.data(),.0001);c.Prepare({0,.5},0,ctx.data(),{0,0},true);auto changed=ctx,later=ctx;c.Condition(changed.data(),0);c.Condition(later.data(),.0001);for(int j=0;j<36;++j){assert(std::abs(now[j]-changed[j])<2e-6);assert(std::abs((next[j]-now[j])-(later[j]-changed[j]))<2e-6);}
 auto out=ctx;out[3]=1;out[6]=0;auto exact=out;c.Guide(out.data(),0);assert(out==exact);
 assert(!c.Prepare({.3,0},0,ctx.data(),{0,0},true));bool threw=false;try{c.Sample(0);}catch(const std::logic_error&){threw=true;}assert(threw);
 assert(c.Prepare({0,-.3},0,ctx.data(),{0,0},true));c.Condition(a.data(),1);assert(a[1]<-.2);
 assert(!c.Prepare({0,.3},0,ctx.data(),{0,0},false));assert(!c.Prepare({0,.8},0,ctx.data(),{0,0},true));
 auto bad=config;bad["lateral_reference_cycles"]["left"]["qpos_xyzw"][0][0]=1;threw=false;try{anchor::PlannerTranslationCycle b;b.Configure(bad);}catch(const std::runtime_error&){threw=true;}assert(threw);
 // Full four-direction profile, all axes and rotated world headings.
 auto full=config;full["lateral_reference_cycles"]["forward"]=clip;full["lateral_reference_cycles"]["backward"]=clip;
 anchor::PlannerTranslationCycle all;all.Configure(full);
 for(const auto& v:std::array<Eigen::Vector2d,4>{{{.3,0},{-.3,0},{0,.3},{0,-.3}}}){
  all.Reset();assert(all.Prepare(v,0,ctx.data(),{0,0},true));auto start=ctx,end=ctx;all.Condition(start.data(),0);all.Condition(end.data(),1);
  assert(Eigen::Vector2d(end[0]-start[0],end[1]-start[1]).dot(v.normalized())>.2);
 }
 all.Reset();assert(all.Prepare({0,.3},M_PI/2,ctx.data(),{0,0},true));all.Condition(a.data(),1);assert(a[1]>.2);
 assert(!all.Prepare({.2,.2},0,ctx.data(),{0,0},true));

 // Speed-dependent stride must not jump pose or phase when crossing banks.
 auto adaptive=full;auto slow=clip;slow["nominal_speed_mps"]=.2;
 for(auto& pose:slow["qpos_xyzw"]){pose[0]=pose[0].get<double>()*.65;pose[7]=pose[7].get<double>()*.65;}
 adaptive["lateral_reference_cycles"]["slow_forward"]=slow;
 anchor::PlannerTranslationCycle gait;gait.Configure(adaptive);assert(gait.Prepare({.3,0},0,ctx.data(),{0,0},true));
 for(int i=0;i<8;++i)gait.Advance(.1);
 auto p0=ctx,p1=ctx,p2=ctx,p3=ctx;gait.Condition(p0.data(),0);gait.Condition(p1.data(),.0001);
 gait.Prepare({.5,0},0,ctx.data(),{0,0},true);gait.Condition(p2.data(),0);gait.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 auto future=ctx;gait.Condition(future.data(),.9);gait.Advance(.1);gait.Prepare({.5,0},0,bogus.data(),{0,0},true);gait.Condition(p2.data(),.8);
 for(int j=0;j<36;++j)assert(std::abs(future[j]-p2[j])<2e-6);

 // Reversing the speed adjustment during its ramp preserves pose velocity too.
 gait.Condition(p0.data(),0);gait.Condition(p1.data(),.0001);gait.Prepare({.3,0},0,ctx.data(),{0,0},true);gait.Condition(p2.data(),0);gait.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 auto invalid=adaptive;invalid["lateral_reference_cycles"]["slow_forward"]["qpos_xyzw"].erase(0);threw=false;
 try{anchor::PlannerTranslationCycle test;test.Configure(invalid);}catch(const std::runtime_error&){threw=true;}assert(threw);
 // Entry mismatch fades on a separate clock, including a speed change mid-start.
 auto starting=adaptive;
 starting["lateral_reference_cycles"]["startup_pose_blend_s"]=.65;
 starting["lateral_reference_cycles"]["start_phase_indices"]={{"forward",{0,15}}};
 anchor::PlannerTranslationCycle entry;entry.Configure(starting);
 auto offset=ctx;offset[2]=.81;offset[7]=-.1;offset[10]=.3;
 const Eigen::Quaterniond rot(Eigen::AngleAxisd(.12,Eigen::Vector3d::UnitX()));
 offset[3]=rot.x();offset[6]=rot.w();
 assert(entry.Prepare({.3,0},0,offset.data(),{0,0},true));
 entry.Condition(p0.data(),0);
 for(int j=0;j<36;++j)assert(std::abs(p0[j]-offset[j])<2e-6);
 entry.Condition(p1.data(),1e-4);
 for(int j=2;j<36;++j)assert(std::abs(p1[j]-p0[j])<2e-6);
 entry.Condition(future.data(),.5);entry.Advance(.1);
 entry.Prepare({.3,0},0,bogus.data(),{0,0},true);entry.Condition(p2.data(),.4);
 for(int j=0;j<36;++j)assert(std::abs(p2[j]-future[j])<2e-6);
 entry.Condition(p0.data(),0);entry.Condition(p1.data(),.0001);
 entry.Prepare({.5,0},0,bogus.data(),{0,0},true);
 entry.Condition(p2.data(),0);entry.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 for(int i=0;i<8;++i)entry.Advance(.1);
 auto settled=entry.Sample(0);entry.Condition(p0.data(),0);
 for(int j=2;j<36;++j)assert(std::abs(p0[j]-settled[j])<2e-6);
 auto invalid_start=starting;invalid_start["lateral_reference_cycles"]["start_phase_indices"]["forward"]={30};
 threw=false;try{anchor::PlannerTranslationCycle test;test.Configure(invalid_start);}catch(const std::runtime_error&){threw=true;}assert(threw);
 // Different slow/fast entry phases apply only when starting, not on speed changes.
 auto phase_banks=full;
 phase_banks["lateral_reference_cycles"]["start_phase_indices"]={{"forward",{15}}};
 phase_banks["lateral_reference_cycles"]["slow_start_phase_indices"]={{"forward",{0}}};
 anchor::PlannerTranslationCycle phase_test;phase_test.Configure(phase_banks);
 phase_test.Prepare({.3,0},0,ctx.data(),{0,0},true);
 assert(std::abs(phase_test.Sample(0)[8]-.1)<1e-6);
 phase_test.Condition(p0.data(),0);
 phase_test.Prepare({.5,0},0,ctx.data(),{0,0},true);phase_test.Condition(p1.data(),0);
 for(int j=0;j<36;++j)assert(std::abs(p0[j]-p1[j])<2e-6);
 phase_test.Reset();phase_test.Prepare({.5,0},0,ctx.data(),{0,0},true);
 assert(std::abs(phase_test.Sample(0)[8]+.1)<1e-6);
 auto bad_slow=phase_banks;bad_slow["lateral_reference_cycles"]["slow_start_phase_indices"]["forward"]={-1};
 threw=false;try{anchor::PlannerTranslationCycle test;test.Configure(bad_slow);}catch(const std::runtime_error&){threw=true;}assert(threw);
 // Fast-only entry correction must leave slow entry behavior alone.
 auto fast_only=starting;fast_only["lateral_reference_cycles"]["startup_min_speed_mps"]=.4;
 fast_only["lateral_reference_cycles"]["slow_speed_ramp_s"]=.35;
 fast_only["lateral_reference_cycles"]["speed_ramp_s"]=.65;
 anchor::PlannerTranslationCycle fast_entry;fast_entry.Configure(fast_only);
 fast_entry.Prepare({.3,0},0,offset.data(),{0,0},true);fast_entry.Condition(p0.data(),0);
 assert(std::abs(p0[2]-.78)<1e-6);
 fast_entry.Advance(.1);fast_entry.Condition(p0.data(),0);fast_entry.Condition(p1.data(),.0001);
 fast_entry.Prepare({.5,0},0,offset.data(),{0,0},true);fast_entry.Condition(p2.data(),0);fast_entry.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 fast_entry.Reset();fast_entry.Prepare({.5,0},0,offset.data(),{0,0},true);fast_entry.Condition(p0.data(),0);
 for(int j=0;j<36;++j)assert(std::abs(p0[j]-offset[j])<2e-6);
 // Critical spring: closed-form speed integral and continuity on retargeting.
 auto spring=fast_only;spring["lateral_reference_cycles"]["fast_speed_spring_damping"]=5*std::log(2.);
 // Remove oscillatory root offset to compare against the analytic integral.
 for(auto& pose:spring["lateral_reference_cycles"]["forward"]["qpos_xyzw"])pose[0]=0.;
 for(auto& pose:spring["lateral_reference_cycles"]["slow_forward"]["qpos_xyzw"])pose[0]=0.;
 anchor::PlannerTranslationCycle spring_entry;spring_entry.Configure(spring);
 spring_entry.Prepare({.5,0},0,ctx.data(),{0,0},true);
 const double y=2.5*std::log(2.);double previous=0;
 for(double t=.1;t<4;t+=.1){spring_entry.Condition(p0.data(),t);const double expected=.5*t-.5*(1-std::exp(-y*t))/y-.5*(1-(1+y*t)*std::exp(-y*t))/y;assert(std::abs(p0[0]-expected)<2e-6);assert(p0[0]>=previous);previous=p0[0];}
 spring_entry.Advance(.2);spring_entry.Condition(p0.data(),0);spring_entry.Condition(p1.data(),.0001);
 spring_entry.Prepare({.45,0},0,ctx.data(),{0,0},true);spring_entry.Condition(p2.data(),0);spring_entry.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 // A delayed planner callback advances by delivered policy ticks only.
 anchor::PlannerTranslationCycle tick_clock,direct_clock;tick_clock.Configure(full);direct_clock.Configure(full);
 tick_clock.Prepare({.3,0},0,ctx.data(),{0,0},true);direct_clock.Prepare({.3,0},0,ctx.data(),{0,0},true);
 tick_clock.AdvanceToTick(100,.02);tick_clock.AdvanceToTick(104,.02);tick_clock.AdvanceToTick(104,.02);direct_clock.Advance(.08);
 tick_clock.Condition(p0.data(),.3);direct_clock.Condition(p1.data(),.3);
 for(int j=0;j<36;++j)assert(std::abs(p0[j]-p1[j])<2e-6);
 tick_clock.AdvanceToTick(102,.02);threw=false;try{tick_clock.Sample(0);}catch(const std::logic_error&){threw=true;}assert(threw);
 // Once settled, replanning must not leak a different neural pose back into
 // the same timestamp of the measured reference. Check the entire new prefix.
 auto continuous=full;continuous["lateral_reference_cycles"]["persistent_cycle_guidance"]=true;
 anchor::PlannerTranslationCycle continuous_cycle;continuous_cycle.Configure(continuous);
 continuous_cycle.Prepare({.3,0},0,ctx.data(),{0,0},true);
 out=ctx;out[3]=1;out[6]=0;exact=out;continuous_cycle.Guide(out.data(),0);assert(out==exact);
 for(int i=0;i<8;++i)continuous_cycle.Advance(.1);
 std::array<anchor::PlannerTranslationCycle::Pose,6> old_prefix;
 for(int i=0;i<6;++i){old_prefix[i]=exact;continuous_cycle.Guide(old_prefix[i].data(),.1+i/30.);}
 continuous_cycle.Advance(.1);continuous_cycle.Prepare({.3,0},0,bogus.data(),{0,0},true);
 for(int i=0;i<6;++i){auto generated=exact;generated[0]=10;generated[7]=2;continuous_cycle.Guide(generated.data(),i/30.);
   for(int j=0;j<36;++j)assert(std::abs(generated[j]-old_prefix[i][j])<3e-6);}
 continuous_cycle.Reset();continuous_cycle.Prepare({.3,0},0,ctx.data(),{0,0},true);
 out=exact;continuous_cycle.Guide(out.data(),0);assert(out==exact);
 // The integrated profile enables persistence only for fore/aft motion.
 // Check both signs and preserve the existing lateral prefix at each replan.
 auto foreaft_only=full;foreaft_only["lateral_reference_cycles"]["persistent_fore_aft_guidance"]=true;
 for(const auto& v:std::array<Eigen::Vector2d,4>{{{.3,0},{-.3,0},{0,.3},{0,-.3}}}) {
   anchor::PlannerTranslationCycle selective,legacy;
   selective.Configure(foreaft_only);legacy.Configure(full);
   selective.Prepare(v,0,ctx.data(),{0,0},true);legacy.Prepare(v,0,ctx.data(),{0,0},true);
   for(int i=0;i<8;++i){selective.Advance(.1);legacy.Advance(.1);}
   auto guided=exact,old=exact;guided[7]=old[7]=99;
   selective.Guide(guided.data(),0);legacy.Guide(old.data(),0);
   if(v.x()!=0)assert(std::abs(guided[7])<1. && old[7]==99);
   else assert(guided==old);
 }
 // Cubic samples keep a shared velocity at EVERY source knot, including wrap,
 // and cannot overshoot the two adjacent source values.
 auto cubic=full;cubic["lateral_reference_cycles"]["cycle_interpolation"]="cubic";
 anchor::PlannerTranslationCycle smooth;smooth.Configure(cubic);
 smooth.Prepare({.3,0},0,ctx.data(),{.3,0},true);
 for(int i=1;i<=30;++i){const double t=i/30.,eps=1e-4;
   auto l=smooth.Sample(t-eps),m=smooth.Sample(t),r=smooth.Sample(t+eps);
   for(int j:{0,7,8})assert(std::abs((r[j]-m[j])/eps-(m[j]-l[j])/eps)<.04);
   auto mid=smooth.Sample(t+1./60.),end=smooth.Sample(t+1./30.);
   for(int j:{0,7,8})assert(mid[j]>=std::min(m[j],end[j])-1e-6 && mid[j]<=std::max(m[j],end[j])+1e-6);
 }
 // The all-speed command spring retains acceleration when a command crosses
 // the old 0.4 m/s threshold. Unchanged commands/replans retain their curve.
 auto allspring=adaptive;allspring["lateral_reference_cycles"]["command_spring_damping"]=12.;
 anchor::PlannerTranslationCycle spring_all;spring_all.Configure(allspring);
 spring_all.Prepare({.3,0},0,ctx.data(),{0,0},true);spring_all.Advance(.2);
 spring_all.Condition(p0.data(),0);spring_all.Condition(p1.data(),.0001);
 spring_all.Prepare({.5,0},0,ctx.data(),{0,0},true);spring_all.Condition(p2.data(),0);spring_all.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 spring_all.Condition(future.data(),.6);spring_all.Advance(.1);spring_all.Prepare({.5,0},0,bogus.data(),{0,0},true);spring_all.Condition(p0.data(),.5);
 for(int j=0;j<36;++j)assert(std::abs(future[j]-p0[j])<2e-6);
 // Finite-duration speed shaping: retarget v/a/j rather than restarting the
 // curve. Check derivatives independently with differences and integration.
 anchor::PlannerSpeedSCurve sc;
 sc.Set(.2,.1,-.2,.6,.8);
 assert(std::abs(sc.Speed(0)-.2)<1e-12 && std::abs(sc.Acceleration(0)-.1)<1e-12 && std::abs(sc.Jerk(0)+.2)<1e-12);
 assert(sc.Speed(.8)==.6 && sc.Acceleration(.8)==0 && sc.Jerk(.8)==0);
 double integral=0;
 for(int i=0;i<1200;++i){const double t=(i+.5)*.001;integral+=.001*sc.Speed(t);
   if(t<.79){const double h=1e-5;
     assert(std::abs((sc.Distance(t+h)-sc.Distance(t-h))/(2*h)-sc.Speed(t))<1e-7);
     assert(std::abs((sc.Speed(t+h)-sc.Speed(t-h))/(2*h)-sc.Acceleration(t))<1e-7);
     assert(std::abs((sc.Acceleration(t+h)-sc.Acceleration(t-h))/(2*h)-sc.Jerk(t))<1e-6);
   }
 }
 assert(std::abs(integral-sc.Distance(1.2))<1e-7);
 for(int i=0;i<100;++i){const double v=sc.Speed(.1),a=sc.Acceleration(.1),j=sc.Jerk(.1);
   sc.Set(v,a,j,i%2?.2:.6,.8);assert(std::abs(sc.Speed(0)-v)<1e-12);assert(std::abs(sc.Acceleration(0)-a)<1e-12);assert(std::abs(sc.Jerk(0)-j)<1e-12);
   assert(sc.Speed(.1)>0 && sc.Speed(.1)<.8);
 }
 auto quintic=adaptive;quintic["lateral_reference_cycles"]["fore_aft_speed_ramp_curve"]="quintic";
 anchor::PlannerTranslationCycle qc;qc.Configure(quintic);qc.Prepare({.3,0},0,ctx.data(),{0,0},true);qc.Advance(.2);
 qc.Condition(p0.data(),0);qc.Condition(p1.data(),.0001);qc.Prepare({.5,0},0,ctx.data(),{0,0},true);qc.Condition(p2.data(),0);qc.Condition(p3.data(),.0001);
 for(int j=0;j<36;++j){assert(std::abs(p0[j]-p2[j])<2e-6);assert(std::abs((p1[j]-p0[j])-(p3[j]-p2[j]))<2e-6);}
 qc.Condition(future.data(),.6);qc.Advance(.1);qc.Prepare({.5,0},0,bogus.data(),{0,0},true);qc.Condition(p0.data(),.5);
 for(int j=0;j<36;++j)assert(std::abs(future[j]-p0[j])<2e-6);
 // Fore/aft shaping must leave lateral trajectories identical to the default.
 anchor::PlannerTranslationCycle lateral_old,lateral_new;lateral_old.Configure(adaptive);lateral_new.Configure(quintic);
 for(auto* c:{&lateral_old,&lateral_new})c->Prepare({0,.3},0,ctx.data(),{0,0},true);
 for(double t=0;t<2;t+=.01){lateral_old.Condition(p0.data(),t);lateral_new.Condition(p1.data(),t);for(int j=0;j<36;++j)assert(p0[j]==p1[j]);}
 std::cout<<"PASS context, phase/replan/speed continuity, persistent guidance, periodic cubic, S-curve, spring integral, delivered-tick clock, fallback and bounds\n";
}
