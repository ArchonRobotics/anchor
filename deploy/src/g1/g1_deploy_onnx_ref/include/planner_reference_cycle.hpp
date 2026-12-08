// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <Eigen/Geometry>

namespace anchor {
// Experimental measured turn cycles. Clock the source continuously rather than
// returning to the same endpoint phase on every replan. Root XY/yaw remain the
// generated plan unless an optional measured root-phase profile is enabled.
// Root-phase guidance keeps a fixed turn center and continuously integrates
// mean heading; it never reanchors the gait phase on a periodic replan.
class PlannerReferenceCycle {
 public:
  using Pose=std::array<float,36>;
  void Configure(const nlohmann::json& settings) {
    if (!settings.contains("inplace_turn_cycles")) return;
    const auto& conf=settings.at("inplace_turn_cycles");
    weight_=conf.at("pose_prior_weight").get<double>();
    guide_tilt_=conf.value("guide_root_tilt",false);
    guide_xy_=conf.value("guide_root_xy_phase",false);
    guide_yaw_=conf.value("guide_root_yaw_phase",false);
    min_rate_scale_=conf.value("min_cycle_rate_scale",.1);
    if(!std::isfinite(min_rate_scale_) || min_rate_scale_<.1 || min_rate_scale_>1.)
      throw std::runtime_error("Invalid minimum turn cycle rate scale");
    if (!std::isfinite(weight_) || weight_<0 || weight_>1)
      throw std::runtime_error("Invalid turn-cycle pose prior weight");
    for(int side=0;side<2;++side) {
      const auto& c=conf.at(side==0?"left":"right");
      rates_[side]=c.at("nominal_yaw_rate_rad_s").get<double>();
      if(!std::isfinite(rates_[side]) || rates_[side]<.1 || rates_[side]>3.)
        throw std::runtime_error("Invalid turn-cycle nominal yaw rate");
      const auto& a=c.at("qpos_xyzw");
      if(!a.is_array() || a.size()<8 || a.size()>240)
        throw std::runtime_error("Turn cycle requires 8-240 frames at 30Hz");
      for(const auto& row:a) {
        if(!row.is_array() || row.size()!=36) throw std::runtime_error("Invalid turn-cycle pose shape");
        Pose p{};for(int j=0;j<36;++j) {p[j]=row[j].get<float>();if(!std::isfinite(p[j]))throw std::runtime_error("Nonfinite turn-cycle pose");}
        if(p[2]<.65 || p[2]>.85)throw std::runtime_error("Turn-cycle root height out of range");
        if(std::abs(Eigen::Quaterniond(p[6],p[3],p[4],p[5]).norm()-1.)>1e-3)
          throw std::runtime_error("Turn cycle requires unit XYZW quaternions");
        clips_[side].push_back(p);
      }
      if(guide_xy_ || guide_yaw_) {
        const auto& wave=c.at("root_phase_xy_yaw");
        if(!wave.is_array() || wave.size()!=clips_[side].size())
          throw std::runtime_error("Root phase length must match pose cycle");
        for(const auto& row:wave) {
          if(!row.is_array() || row.size()!=3)throw std::runtime_error("Invalid root phase shape");
          Eigen::Vector3d v;
          for(int j=0;j<3;++j) {v[j]=row[j].get<double>();if(!std::isfinite(v[j]))throw std::runtime_error("Nonfinite root phase");}
          if(v.head<2>().norm()>.15 || std::abs(v.z())>.4)throw std::runtime_error("Root phase out of bounds");
          root_phases_[side].push_back(v);
        }
      }
    }
    enabled_=true;
  }
  bool Enabled() const {return enabled_;}
  void Reset() {side_=-1;phase_=0;factor_=0;rate_=0;mean_heading_=0;center_.setZero();}
  void Advance(double rate,double dt) {
    if(!enabled_)return;
    if(!std::isfinite(rate)||!std::isfinite(dt)||dt<=0||dt>.5) {Reset();return;}
    if(std::abs(rate)<=.05) {Reset();return;}
    const int side=rate>0?0:1;
    if(side_!=side) {Reset();return;}
    factor_=std::clamp(std::abs(rate)/rates_[side],min_rate_scale_,2.);
    phase_=std::fmod(phase_+30.*dt*factor_,double(clips_[side].size()));
    mean_heading_+=rate*dt; rate_=rate;
  }
  // Select only once per start/reversal. Matching on every replan can freeze
  // the phase at double support or jump to the opposite foot's phase.
  bool Prepare(double rate,const float* context) {
    if(!enabled_ || std::abs(rate)<=.05) {Reset();return false;}
    const int side=rate>0?0:1;
    factor_=std::clamp(std::abs(rate)/rates_[side],min_rate_scale_,2.);
    if(side_!=side) {
      side_=side;double best=std::numeric_limits<double>::infinity();
      for(size_t f=0;f<clips_[side].size();++f) {
        double error=0;for(int j=7;j<19;++j)error+=std::pow(clips_[side][f][j]-context[j],2);
        if(error<best) {best=error;phase_=f;}
      }
      if(guide_xy_ || guide_yaw_) {
        const auto wave=RootPhase(0);
        const Eigen::Quaterniond q(context[6],context[3],context[4],context[5]);
        const auto forward=q*Eigen::Vector3d::UnitX();
        mean_heading_=std::atan2(forward.y(),forward.x())-(guide_yaw_?wave.z():0.);
        center_=Eigen::Vector2d(context[0],context[1])-Rotate2(mean_heading_,wave.head<2>());
      }
    }
    rate_=rate;
    return true;
  }
  Pose Sample(double future_seconds) const {
    if(side_<0)throw std::logic_error("Inactive turn cycle");
    const auto& c=clips_[side_];double phase=std::fmod(phase_+30.*future_seconds*factor_,double(c.size()));
    if(phase<0)phase+=c.size();
    const size_t a=size_t(std::floor(phase)),b=(a+1)%c.size();const float w=phase-a;
    Pose p{};for(int j=0;j<36;++j)p[j]=(1-w)*c[a][j]+w*c[b][j];
    const Eigen::Quaterniond qa(c[a][6],c[a][3],c[a][4],c[a][5]),qb(c[b][6],c[b][3],c[b][4],c[b][5]);
    const auto q=qa.slerp(w,qb).normalized();p[3]=q.x();p[4]=q.y();p[5]=q.z();p[6]=q.w();return p;
  }
  void Condition(float* target,double future_seconds) const {
    const auto p=Sample(future_seconds);target[2]=p[2];
    std::copy(p.begin()+7,p.end(),target+7);
  }
  void TiltTarget(float* target,double future_seconds) const {
    if(!guide_tilt_)return;
    const auto p=Sample(future_seconds);
    const Eigen::Quaterniond desired(target[6],target[3],target[4],target[5]);
    const Eigen::Quaterniond tilt(p[6],p[3],p[4],p[5]);
    const auto q=(desired*Eigen::Quaterniond::Identity().slerp(weight_,tilt)).normalized();
    target[3]=q.x();target[4]=q.y();target[5]=q.z();target[6]=q.w();
  }
  void Guide(float* output,double future_seconds) const {
    const auto p=Sample(future_seconds);
    // Keep the context endpoint exact. Smoothly introduce the continuous prior.
    const double u=std::clamp(future_seconds/(5./30.),0.,1.);
    const double w=weight_*u*u*(3.-2.*u);
    if(guide_tilt_ && w>0.) {
      const Eigen::Quaterniond current(output[3],output[4],output[5],output[6]);
      const auto forward=current*Eigen::Vector3d::UnitX();const double yaw=std::atan2(forward.y(),forward.x());
      const Eigen::Quaterniond heading(Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ()));
      const Eigen::Quaterniond source_tilt(p[6],p[3],p[4],p[5]);
      auto q=current.slerp(w,heading*source_tilt).normalized();
      const auto mixed_forward=q*Eigen::Vector3d::UnitX();
      const double mixed_yaw=std::atan2(mixed_forward.y(),mixed_forward.x());
      q=Eigen::Quaterniond(Eigen::AngleAxisd(yaw-mixed_yaw,Eigen::Vector3d::UnitZ()))*q;
      output[3]=q.w();output[4]=q.x();output[5]=q.y();output[6]=q.z();
    }
    output[2]+=w*(p[2]-output[2]);
    for(int j=7;j<36;++j)output[j]+=w*(p[j]-output[j]);
  }
  void RootTarget(float* target,double future_seconds) const {
    if(!(guide_xy_ || guide_yaw_))return;
    const auto wave=RootPhase(future_seconds);
    const double mean=mean_heading_+rate_*future_seconds;
    if(guide_xy_) {
      const Eigen::Vector2d xy=center_+Rotate2(mean,wave.head<2>());
      for(int j=0;j<2;++j)target[j]+=weight_*(xy[j]-target[j]);
    }
    if(guide_yaw_) {
      Eigen::Quaterniond q(target[6],target[3],target[4],target[5]);
      q=WithYaw(q,mean+wave.z(),weight_);
      target[3]=q.x();target[4]=q.y();target[5]=q.z();target[6]=q.w();
    }
  }
  void RootGuide(float* output,double future_seconds) const {
    if(!(guide_xy_ || guide_yaw_))return;
    const double u=std::clamp(future_seconds/(5./30.),0.,1.);
    const double w=weight_*u*u*(3.-2.*u);
    if(w==0.)return; // preserve exact context, including quaternion sign
    const auto wave=RootPhase(future_seconds);
    const double mean=mean_heading_+rate_*future_seconds;
    if(guide_xy_) {
      const Eigen::Vector2d xy=center_+Rotate2(mean,wave.head<2>());
      for(int j=0;j<2;++j)output[j]+=w*(xy[j]-output[j]);
    }
    if(guide_yaw_) {
      Eigen::Quaterniond q(output[3],output[4],output[5],output[6]);
      q=WithYaw(q,mean+wave.z(),w);
      output[3]=q.w();output[4]=q.x();output[5]=q.y();output[6]=q.z();
    }
  }

 private:
  static Eigen::Vector2d Rotate2(double yaw,const Eigen::Vector2d& p) {
    return {std::cos(yaw)*p.x()-std::sin(yaw)*p.y(),std::sin(yaw)*p.x()+std::cos(yaw)*p.y()};
  }
  static Eigen::Quaterniond WithYaw(const Eigen::Quaterniond& q,double yaw,double w) {
    const auto f=q*Eigen::Vector3d::UnitX();
    const double delta=std::remainder(yaw-std::atan2(f.y(),f.x()),2*M_PI);
    return (Eigen::Quaterniond(Eigen::AngleAxisd(w*delta,Eigen::Vector3d::UnitZ()))*q).normalized();
  }
  Eigen::Vector3d RootPhase(double future_seconds) const {
    if(side_<0)throw std::logic_error("Inactive root cycle");
    const auto& c=root_phases_[side_];
    double phase=std::fmod(phase_+30.*future_seconds*factor_,double(c.size()));
    if(phase<0)phase+=c.size();
    const size_t a=size_t(std::floor(phase)),b=(a+1)%c.size();const double w=phase-a;
    return (1.-w)*c[a]+w*c[b];
  }
  bool guide_xy_=false,guide_yaw_=false;
  double rate_=0.,mean_heading_=0.;Eigen::Vector2d center_=Eigen::Vector2d::Zero();
  std::array<std::vector<Eigen::Vector3d>,2> root_phases_;
  bool enabled_=false,guide_tilt_=false;double weight_=0,phase_=0,factor_=0,min_rate_scale_=.1;
  int side_=-1;
  std::array<double,2> rates_{};
  std::array<std::vector<Pose>,2> clips_;
};
} // namespace anchor
