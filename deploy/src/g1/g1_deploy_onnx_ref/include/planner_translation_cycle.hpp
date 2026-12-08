// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
// Experimental measured cardinal reference cycles; optional per-profile guidance.
#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>
#include "planner_progress_retiming.hpp"
#include "planner_sonic_root_spring.hpp"
#include "planner_speed_scurve.hpp"
namespace anchor {
class PlannerTranslationCycle {
 public:
  using Pose=std::array<float,36>;
  void Configure(const nlohmann::json& settings) {
    if(!settings.contains("lateral_reference_cycles"))return;
    const auto& c=settings.at("lateral_reference_cycles");weight_=c.at("pose_prior_weight").get<double>();ramp_=c.value("speed_ramp_s",.35);
    startup_blend_=c.value("startup_pose_blend_s",0.);
    persistent_guidance_=c.value("persistent_cycle_guidance",false);
    persistent_fore_aft_guidance_=c.value("persistent_fore_aft_guidance",false);
    cubic_cycle_=c.value("cycle_interpolation",std::string("linear"))=="cubic";
    if(c.value("cycle_interpolation",std::string("linear"))!="linear" && !cubic_cycle_)
      throw std::runtime_error("Invalid cycle interpolation");
    command_spring_damping_=c.value("command_spring_damping",0.);
    const auto curve=c.value("fore_aft_speed_ramp_curve",std::string("cubic"));
    if(curve!="cubic" && curve!="quintic")throw std::runtime_error("Invalid speed ramp curve");
    quintic_speed_=curve=="quintic";
    if(!std::isfinite(command_spring_damping_) || (command_spring_damping_!=0 &&
       (command_spring_damping_<.5 || command_spring_damping_>30)))
      throw std::runtime_error("Invalid continuous command spring damping");
    spring_damping_=c.value("fast_speed_spring_damping",0.);
    if(quintic_speed_ && (command_spring_damping_>0 || spring_damping_>0 ||
       (settings.contains("sonic_root_spring") && settings["sonic_root_spring"].value("enabled",false))))
      throw std::runtime_error("Choose one root velocity/position smoothing method");
    if(!std::isfinite(spring_damping_) || (spring_damping_!=0 && (spring_damping_<.5 || spring_damping_>30)))
      throw std::runtime_error("Invalid root speed spring damping");
    startup_min_speed_=c.value("startup_min_speed_mps",0.);
    configured_ramp_=ramp_;slow_ramp_=c.value("slow_speed_ramp_s",ramp_);
    if(!std::isfinite(startup_min_speed_) || startup_min_speed_<0 || startup_min_speed_>.6 ||
       !std::isfinite(slow_ramp_) || slow_ramp_<.1 || slow_ramp_>1)throw std::runtime_error("Invalid speed-dependent startup settings");
    if(!std::isfinite(startup_blend_) || startup_blend_<0 || startup_blend_>1.5)throw std::runtime_error("Invalid startup pose blend");
    if(!std::isfinite(weight_) || weight_<0 || weight_>1 || !std::isfinite(ramp_) || ramp_<.1 || ramp_>1)throw std::runtime_error("Invalid translation cycle settings");
    const char* names[]={"left","right","forward","backward","slow_left","slow_right","slow_forward","slow_backward"};
    for(int k=0;k<8;++k) {
      if(k>=2 && !c.contains(names[k]))continue;
      const auto& clip=c.at(names[k]);nominal_[k]=clip.at("nominal_speed_mps").get<double>();
      if(!std::isfinite(nominal_[k]) || nominal_[k]<.1 || nominal_[k]>.8)throw std::runtime_error("Invalid translation cycle nominal speed");
      const auto& rows=clip.at("qpos_xyzw");if(!rows.is_array() || rows.size()<8 || rows.size()>240)throw std::runtime_error("Invalid translation cycle length");
      for(const auto& row:rows) {
        if(!row.is_array() || row.size()!=36)throw std::runtime_error("Invalid translation cycle shape");Pose p{};
        for(int j=0;j<36;++j) {p[j]=row[j].get<float>();if(!std::isfinite(p[j]))throw std::runtime_error("Nonfinite translation cycle");}
        if(std::hypot(p[0],p[1])>.15 || p[2]<.65 || p[2]>.85 || std::abs(Eigen::Quaterniond(p[6],p[3],p[4],p[5]).norm()-1)>1e-3)throw std::runtime_error("Translation cycle pose out of bounds");
        clips_[k].push_back(p);
      }
    }
    for(int k=0;k<4;++k)if(!clips_[k+4].empty() && clips_[k+4].size()!=clips_[k].size())throw std::runtime_error("Slow/fast cycle phases must correspond");
    for(const auto* key:{"start_phase_indices","slow_start_phase_indices"}) {
      if(!c.contains(key))continue;
      auto& bank=std::string(key)=="slow_start_phase_indices"?slow_start_phases_:start_phases_;
      for(int k=0;k<4;++k) {
        if(!c[key].contains(names[k]))continue;
        const auto& indices=c[key][names[k]];
        if(!indices.is_array() || indices.empty())throw std::runtime_error("Empty startup phase candidates");
        for(const auto& index:indices) {
          if(!index.is_number_integer())throw std::runtime_error("Invalid startup phase index");
          const int i=index.get<int>();
          if(i<0 || i>=int(clips_[k].size()))throw std::runtime_error("Startup phase outside cycle");
          bank[k].push_back(i);
        }
      }
    }
    enabled_=true;
  }
  void Reset(){sonic_active_=false;reference_tick_valid_=false;startup_active_=false;startup_elapsed_=0;side_=-1;elapsed_=0;phase0_=0;initial_=0;initial_acceleration_=0;speed_=0;}
  void Advance(double dt) {if(side_<0)return;if(!std::isfinite(dt)||dt<=0||dt>.5){Reset();return;}elapsed_+=dt;startup_elapsed_+=dt;}
  void AdvanceToTick(std::uint64_t tick,double control_dt) {
    if(reference_tick_valid_ && tick!=reference_tick_) {
      if(tick<reference_tick_ || !std::isfinite(control_dt) || control_dt<=0)Reset();
      else Advance((tick-reference_tick_)*control_dt);
    }
    reference_tick_=tick;reference_tick_valid_=true;
  }
  // Context and stored source use XYZW. Restrict this experiment to cardinal
  // translation; turning/diagonal commands retain the existing planner.
  bool Prepare(const Eigen::Vector2d& velocity,double heading,const float* context,
               const Eigen::Vector2d& initial_velocity,bool allowed,
               const PlannerSonicRootSpring* root_spring=nullptr) {
    const double speed=velocity.norm();const Eigen::Vector2d local=Rotate(-heading,velocity);
    if(!enabled_ || !allowed || !velocity.allFinite() || !std::isfinite(heading) || speed<.2-1e-6 || speed>.6+1e-6) {Reset();return false;}
    int side=-1;
    if(std::abs(local.y())>2*std::abs(local.x()))side=local.y()>0?0:1;
    else if(std::abs(local.x())>2*std::abs(local.y()))side=local.x()>0?2:3;
    if(side<0 || clips_[side].empty()){Reset();return false;}
    const Eigen::Vector2d axis=velocity/speed;
    const bool fresh=side_!=side || (axis-axis_).norm()>1e-5 || std::abs(std::remainder(heading-heading_,2*M_PI))>1e-5;
    const double previous_phase=side_>=0?Phase(elapsed_):0.;
    if(fresh) {
      sonic_active_=false;
      startup_elapsed_=0;startup_active_=speed>=startup_min_speed_;ramp_=speed<.4?slow_ramp_:configured_ramp_;side_=side;heading_=heading;axis_=axis;elapsed_=0;speed_=speed;initial_=std::clamp(initial_velocity.dot(axis),0.,.8);initial_acceleration_=0;
      if(QuinticSpeed())speed_curve_.Set(initial_,0.,0.,speed_,ramp_);
      double best=std::numeric_limits<double>::infinity();
      const auto& phases=speed<.4 && !slow_start_phases_[side].empty()?slow_start_phases_[side]:start_phases_[side];
      for(size_t i=0;i<clips_[side].size();++i) {
        if(startup_active_ && !phases.empty() && std::find(phases.begin(),phases.end(),int(i))==phases.end())continue;
        const auto candidate=Source(double(i),0);
        double error=0;
        for(int j=7;j<19;++j)error+=std::pow(candidate[j]-context[j],2);
        if(error<best){best=error;phase0_=i;}
      }
      const auto p=Sample(0);origin_=Eigen::Vector2d(context[0],context[1])-Rotate(heading_,Eigen::Vector2d(p[0],p[1]));
      // Fade the mismatch from the input context posture, once per movement.
      // This clock must survive replans and speed changes, unlike elapsed_.
      const auto entry=RawWorld(0);
      for(int j=0;j<36;++j)startup_offset_[j]=context[j]-entry[j];
      startup_rotation_=Eigen::Quaterniond(context[6],context[3],context[4],context[5])*
          Eigen::Quaterniond(entry[6],entry[3],entry[4],entry[5]).conjugate();
    } else if(std::abs(speed-speed_)>1e-6) {
      // Preserve both the path position and phase across a speed change.
      const double distance=Distance(elapsed_);
      const double v=SpeedAt(elapsed_),acceleration=AccelerationAt(elapsed_);
      const double jerk=QuinticSpeed()?speed_curve_.Jerk(elapsed_):0.;
      origin_+=axis_*distance;phase0_=Phase(elapsed_);elapsed_=0;initial_=v;initial_acceleration_=acceleration;speed_=speed;ramp_=speed<.4?slow_ramp_:configured_ramp_;
      if(QuinticSpeed())speed_curve_.Set(initial_,initial_acceleration_,jerk,speed_,ramp_);
    }
    if(root_spring) {
      // Replanning changes the root curve, not the accumulated gait phase.
      sonic_phase0_=fresh?phase0_:previous_phase;sonic_time_origin_=elapsed_;
      sonic_path_=*root_spring;sonic_active_=true;
    }
    return true;
  }
  Pose Sample(double future) const {
    if(side_<0)throw std::logic_error("Inactive translation cycle");
    return Source(Phase(elapsed_+future),elapsed_+future);
  }

  void Condition(float* target,double future) const {
    const auto p=World(future);std::copy(p.begin(),p.end(),target);
  }
  void Guide(float* output,double future) const {
    // A settled measured cycle is one continuous trajectory. Restarting this
    // fade on every neural replan reintroduces the in-betweening transient.
    // Keep the initial entry fade, but advance it on the movement clock.
    const double guide_time=future+((persistent_guidance_ || (persistent_fore_aft_guidance_ && side_>=2))?startup_elapsed_:0.);
    const double u=std::clamp(guide_time/(5./30.),0.,1.),w=weight_*u*u*(3-2*u);if(w==0)return;
    const auto p=World(future);
    for(int j=0;j<3;++j)output[j]+=w*(p[j]-output[j]);
    for(int j=7;j<36;++j)output[j]+=w*(p[j]-output[j]);
    const Eigen::Quaterniond current(output[3],output[4],output[5],output[6]),desired(p[6],p[3],p[4],p[5]);const auto q=current.slerp(w,desired).normalized();output[3]=q.w();output[4]=q.x();output[5]=q.y();output[6]=q.z();
  }
 private:
  static Eigen::Vector2d Rotate(double yaw,const Eigen::Vector2d& p){return {std::cos(yaw)*p.x()-std::sin(yaw)*p.y(),std::sin(yaw)*p.x()+std::cos(yaw)*p.y()};}
  bool QuinticSpeed() const {return quintic_speed_ && side_>=2;}
  double Distance(double time) const {
    if(QuinticSpeed())return speed_curve_.Distance(time);
    if(SpringActive()) {
      const double y=SpringDamping()/2, t=std::max(0.,time),e=std::exp(-y*t);
      const double j0=initial_-speed_,j1=initial_acceleration_+y*j0;
      return speed_*t+j0*(-std::expm1(-y*t))/y+j1*(1-(1+y*t)*e)/(y*y);
    }
    const double t=std::clamp(time,0.,ramp_),delta=speed_-initial_;
    const double b=3*delta/(ramp_*ramp_)-2*initial_acceleration_/ramp_,c=-2*delta/(ramp_*ramp_*ramp_)+initial_acceleration_/(ramp_*ramp_);
    return initial_*t+.5*initial_acceleration_*t*t+b*t*t*t/3+c*t*t*t*t/4+std::max(0.,time-ramp_)*speed_;
  }
  static Pose Blend(const Pose& a,const Pose& b,double w) {
    Pose p{};for(int j=0;j<36;++j)p[j]=(1-w)*a[j]+w*b[j];
    const auto q=Eigen::Quaterniond(a[6],a[3],a[4],a[5]).slerp(w,Eigen::Quaterniond(b[6],b[3],b[4],b[5])).normalized();
    p[3]=q.x();p[4]=q.y();p[5]=q.z();p[6]=q.w();return p;
  }
  double SpringDamping() const {return command_spring_damping_>0?command_spring_damping_:spring_damping_;}
  bool SpringActive() const {return command_spring_damping_>0 || (spring_damping_>0 && speed_>=.4);}
  // SONIC's critically damped primitive, applied to root speed here so the
  // measured gait's phase can use the same integrated distance as the root.
  // This is a velocity-space adaptation, not SONIC's full keyframe generator.
  double SpeedAt(double time) const {
    if(QuinticSpeed())return speed_curve_.Speed(time);
    if(sonic_active_)return sonic_path_.Velocity(time-sonic_time_origin_).norm();
    if(SpringActive()) {const double y=SpringDamping()/2,t=std::max(0.,time),j0=initial_-speed_;return speed_+(j0+(initial_acceleration_+y*j0)*t)*std::exp(-y*t);}
    const double u=std::clamp(time/ramp_,0.,1.);return initial_+(speed_-initial_)*u*u*(3-2*u)+initial_acceleration_*ramp_*u*(1-u)*(1-u);
  }
  double AccelerationAt(double time) const {
    if(QuinticSpeed())return speed_curve_.Acceleration(time);
    if(SpringActive()) {const double y=SpringDamping()/2,t=std::max(0.,time);return (initial_acceleration_-y*(initial_acceleration_+y*(initial_-speed_))*t)*std::exp(-y*t);}
    if(time>=ramp_)return 0.;const double u=std::clamp(time/ramp_,0.,1.);return 6*(speed_-initial_)*u*(1-u)/ramp_+initial_acceleration_*(1-u)*(1-3*u);
  }
  double FastWeight(double time) const {if(clips_[side_+4].empty())return 1.;const double u=std::clamp((SpeedAt(time)-.3)/.2,0.,1.);return u*u*(3-2*u);}
  double PhaseRate(double time) const {const double w=FastWeight(time);return 30*SpeedAt(time)/(w*nominal_[side_]+(1-w)*nominal_[side_+4]);}
  double Phase(double time) const {
    if(sonic_active_) {
      const double duration=std::max(0.,time-sonic_time_origin_);
      const int n=std::max(2,2*int(std::ceil(duration*60.)));
      const double h=duration/n;double integral=PhaseRate(sonic_time_origin_)+PhaseRate(time);
      for(int i=1;i<n;++i)integral+=(i%2?4:2)*PhaseRate(sonic_time_origin_+i*h);
      const double p=std::fmod(sonic_phase0_+integral*h/3,double(clips_[side_].size()));
      return p<0?p+clips_[side_].size():p;
    }
    double advance=0;
    if(clips_[side_+4].empty())advance=30*Distance(time)/nominal_[side_];
    else {
      // Integrate only the bounded ramp. Afterwards the frequency is constant.
      const double duration=SpringActive()?32./SpringDamping():ramp_;
      const int n=SpringActive()?96:32;
      const double end=std::clamp(time,0.,duration),h=end/n;double integral=PhaseRate(0)+PhaseRate(end);
      for(int i=1;i<n;++i)integral+=(i%2?4:2)*PhaseRate(i*h);
      advance=integral*h/3+std::max(0.,time-duration)*PhaseRate(duration);
    }
    double p=std::fmod(phase0_+advance,double(clips_[side_].size()));return p<0?p+clips_[side_].size():p;
  }
  Pose ClipSample(const std::vector<Pose>& clip,double phase) const {
    const size_t a=size_t(phase),b=(a+1)%clip.size();const double t=phase-a;
    auto p=Blend(clip[a],clip[b],t);
    if(cubic_cycle_) {
      // Periodic, shape-preserving Hermite slopes share one tangent at each
      // knot, including the wrap. Root/quaternion conventions stay unchanged.
      const auto& prev=clip[(a+clip.size()-1)%clip.size()];const auto& next=clip[(b+1)%clip.size()];
      const auto slope=[](double x,double y){return x*y<=0?0.:2*x*y/(x+y);};
      const double t2=t*t,t3=t2*t;
      for(int j=0;j<36;++j)if(j<3 || j>=7) {
        const double x=clip[a][j],y=clip[b][j],m0=slope(x-prev[j],y-x),m1=slope(y-x,next[j]-y);
        p[j]=(2*t3-3*t2+1)*x+(t3-2*t2+t)*m0+(-2*t3+3*t2)*y+(t3-t2)*m1;
      }
    }
    return p;
  }
  Pose Source(double phase,double time) const {
    const auto high=ClipSample(clips_[side_],phase);
    if(clips_[side_+4].empty())return high;
    return Blend(ClipSample(clips_[side_+4],phase),high,FastWeight(time));
  }
  Pose RawWorld(double future) const {auto p=Sample(future);const Eigen::Vector2d xy=origin_+axis_*Distance(elapsed_+future)+Rotate(heading_,Eigen::Vector2d(p[0],p[1]));p[0]=xy.x();p[1]=xy.y();const auto q=(Eigen::Quaterniond(Eigen::AngleAxisd(heading_,Eigen::Vector3d::UnitZ()))*Eigen::Quaterniond(p[6],p[3],p[4],p[5])).normalized();p[3]=q.x();p[4]=q.y();p[5]=q.z();p[6]=q.w();return p;}
  Pose World(double future) const {
    auto p=RawWorld(future);
    if(!startup_active_ || startup_blend_<=0) {
      if(sonic_active_)sonic_path_.Apply(p.data(),elapsed_-sonic_time_origin_+future,false);
      return p;
    }
    const double u=std::clamp((startup_elapsed_+future)/startup_blend_,0.,1.);
    const double remaining=1-u*u*u*(10+u*(-15+6*u));
    for(int j=0;j<3;++j)p[j]+=remaining*startup_offset_[j];
    for(int j=7;j<36;++j)p[j]+=remaining*startup_offset_[j];
    const auto q=(Eigen::Quaterniond::Identity().slerp(remaining,startup_rotation_)*
        Eigen::Quaterniond(p[6],p[3],p[4],p[5])).normalized();
    p[3]=q.x();p[4]=q.y();p[5]=q.z();p[6]=q.w();
    if(sonic_active_)sonic_path_.Apply(p.data(),elapsed_-sonic_time_origin_+future,false);
    return p;
  }
  double startup_blend_=0,startup_elapsed_=0,startup_min_speed_=0,configured_ramp_=.35,slow_ramp_=.35,spring_damping_=0;
  bool sonic_active_=false;
  double sonic_phase0_=0,sonic_time_origin_=0;
  PlannerSonicRootSpring sonic_path_;
  bool startup_active_=false,persistent_guidance_=false,cubic_cycle_=false;
  double command_spring_damping_=0;
  bool quintic_speed_=false,persistent_fore_aft_guidance_=false;
  PlannerSpeedSCurve speed_curve_;
  std::uint64_t reference_tick_=0;
  bool reference_tick_valid_=false;
  Pose startup_offset_{};
  Eigen::Quaterniond startup_rotation_=Eigen::Quaterniond::Identity();
  std::array<std::vector<int>,4> start_phases_,slow_start_phases_;
  bool enabled_=false;int side_=-1;double weight_=0,ramp_=.35,elapsed_=0,phase0_=0,speed_=0,initial_=0,initial_acceleration_=0,heading_=0;
  Eigen::Vector2d origin_=Eigen::Vector2d::Zero(),axis_=Eigen::Vector2d::Zero();std::array<double,8> nominal_{};std::array<std::vector<Pose>,8> clips_;
};
} // namespace anchor
