// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include "fk.hpp"
#include "math_utils.hpp"
#include "sparse_observation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Selective port of ces-demo-zjl 558a4e7 (release planner_sparse_teleop_sm.hpp,
// KinematicPelvisEstimator and BuildSparsePlannerWindow). No world-XY hold:
// estimated foot odometry gates entry only; it never moves the standing target.
class PlannerStandMeasurement {
 public:
  void Reset() { initialized_=false; velocity_={}; speed=0.; tilt=0.; }
  bool Update(const RobotFK& fk, const SparseRobotLinkIndices& links,
              const std::array<double,4>& base, const std::array<double,29>& joints,
              double dt) {
    if (!(dt>0.) || !std::isfinite(dt)) return false;
    positions_.resize(fk.NumJoints()); rotations_.resize(fk.NumJoints());
    fk.DoFK(positions_.data(),rotations_.data(),{0.,0.,0.},quat_unit_d(base),joints.data());
    for (int link:links) if (link<0 || link>=fk.NumJoints()) return false;
    const int torso=fk.FindNodeIndex("torso_link");
    if (torso<0) return false;
    const auto q=quat_unit_d(rotations_[torso]);
    tilt=std::acos(std::clamp(1.-2.*(q[1]*q[1]+q[2]*q[2]),-1.,1.));
    const auto& left=positions_[links[3]];
    const auto& right=positions_[links[4]];
    if (initialized_) {
      // Lower ankle receives more stance weight, as in zjl's symmetric stand.
      const double wl=std::clamp(.5+(right[2]-left[2])/.03,0.,1.);
      std::array<double,2> displacement{};
      for (int a=0;a<2;++a)
        displacement[a]=wl*(previous_[0][a]-left[a])+(1.-wl)*(previous_[1][a]-right[a]);
      const double norm=std::hypot(displacement[0],displacement[1]);
      const double scale=norm>.08 ? .08/norm : 1.;
      const double alpha=1.-std::exp(-dt/.08);
      for (int a=0;a<2;++a)
        velocity_[a]+=alpha*(scale*displacement[a]/std::max(dt,1e-4)-velocity_[a]);
    }
    previous_={left,right}; initialized_=true;
    speed=std::hypot(velocity_[0],velocity_[1]);
    window.frame_indices={-1,0,1,2,3};
    window.positions.resize(25); window.orientations.resize(25);
    for (int f=0;f<5;++f) for (int p=0;p<5;++p) {
      window.positions[f*5+p]=positions_[links[p]];
      window.orientations[f*5+p]=rotations_[links[p]];
    }
    return std::isfinite(speed) && std::isfinite(tilt);
  }
  SparseHumanWindow window;
  double speed=0., tilt=0.; // m/s and radians; velocity is kinematic, not global localization.
 private:
  bool initialized_=false;
  std::array<std::array<double,3>,2> previous_{};
  std::array<double,2> velocity_{};
  std::vector<std::array<double,3>> positions_;
  std::vector<std::array<double,4>> rotations_;
};

class PlannerHeadingLead {
 public:
  void Reset() { correction_={1.,0.,0.,0.}; }
  std::array<double,4> Apply(const std::array<double,4>& alignment,
                             const std::array<double,4>& reference,
                             const std::array<double,4>& measured, double dt) {
    auto result=quat_unit_d(quat_mul_d(correction_,alignment));
    const double lead=std::remainder(calc_heading_d(quat_mul_d(result,reference))-
                                     calc_heading_d(measured),2.*M_PI);
    const double kept=std::clamp(lead,-M_PI/6.,M_PI/6.)*std::exp(-dt/2.);
    correction_=quat_unit_d(quat_mul_d(euler_z_to_quat_d(kept-lead),correction_));
    return quat_unit_d(quat_mul_d(correction_,alignment));
  }
 private:
  std::array<double,4> correction_{1.,0.,0.,0.};
};

class PlannerIdleHold {
 public:
  enum class Phase { Entry, Hold, Exit, Tracking };
  void Reset() { initialized_=false; phase_=Phase::Entry; tick_=ready_=0; }
  const char* Name() const {
    switch (phase_) {
      case Phase::Entry:return "SETTLING";
      case Phase::Hold:return "IDLE_HOLD";
      case Phase::Exit:return "BLENDING";
      default:return "TRACKING";
    }
  }
  bool Holding() const { return phase_==Phase::Entry || phase_==Phase::Hold; }

  // Inputs are FK windows, not motor targets. Output stays a five-frame relocate
  // window with a zero pelvis anchor and already-applied heading alignment.
  bool Apply(SparseHumanWindow& target, const std::array<double,4>& alignment,
             const SparseHumanWindow& measured, const SparseHumanWindow& canonical,
             bool idle, double speed, double tilt) {
    if (!target.HasMinimumFrames() || !measured.HasMinimumFrames() ||
        !canonical.HasMinimumFrames() || !std::isfinite(speed) || !std::isfinite(tilt)) return false;
    const auto live=Resolve(target,alignment,false);
    const auto measured_yaw=calc_heading_quat_d(measured.orientations[(measured.NumFrames()-4)*5]);
    if (!initialized_) {
      from_=Resolve(measured,{1.,0.,0.,0.},true);
      last_=from_;
      hold_=Resolve(canonical,measured_yaw,true);
      phase_=Phase::Entry; tick_=ready_=0; blend_ticks_=50;
      initialized_=true;
    }
    if (!idle && Holding()) {
      from_=last_; tick_=0; ready_=0;
      blend_ticks_=phase_==Phase::Entry ? 25 : 10;
      phase_=Phase::Exit;
    }
    if (phase_==Phase::Tracking) {
      // Five consecutive stable ticks; command mode must exclude turning/crouch.
      ready_=(idle && speed<.08 && tilt<12.*M_PI/180.) ? ready_+1 : 0;
      if (ready_>=5) {
        from_=Resolve(last_,{1.,0.,0.,0.},true);
        hold_=Resolve(canonical,measured_yaw,true);
        tick_=ready_=0; blend_ticks_=12; phase_=Phase::Entry;
      }
    }
    if (phase_==Phase::Entry || phase_==Phase::Exit) {
      const auto& to=phase_==Phase::Entry ? hold_ : live;
      const double t=std::min(1.,static_cast<double>(tick_)/blend_ticks_);
      if (tick_==0) last_=from_;
      else if (tick_>=blend_ticks_) last_=to;
      else if (!InterpolateSparseHumanWindow(from_,to,t*t*(3.-2.*t),last_)) return false;
      if (++tick_>blend_ticks_) phase_=phase_==Phase::Entry ? Phase::Hold : Phase::Tracking;
    } else {
      last_=phase_==Phase::Hold ? hold_ : live;
    }
    target=last_;
    return true;
  }
 private:
  static SparseHumanWindow Resolve(const SparseHumanWindow& source,
                                  const std::array<double,4>& alignment, bool freeze) {
    SparseHumanWindow out;
    out.frame_indices={-1,0,1,2,3};
    out.positions.resize(25); out.orientations.resize(25,{1.,0.,0.,0.});
    const auto first=source.NumFrames()-4;
    const auto anchor=source.positions[(first>0 ? first-1 : 0)*5];
    for (int f=0;f<4;++f) for (int p=0;p<5;++p) {
      const auto i=(first+(freeze ? 0 : f))*5+p;
      auto relative=source.positions[i];
      for (int a=0;a<3;++a) relative[a]-=anchor[a];
      out.positions[(f+1)*5+p]=quat_rotate_d(alignment,relative);
      out.orientations[(f+1)*5+p]=quat_unit_d(quat_mul_d(alignment,source.orientations[i]));
    }
    return out;
  }
  bool initialized_=false;
  Phase phase_=Phase::Entry;
  int tick_=0,ready_=0,blend_ticks_=50;
  SparseHumanWindow from_,hold_,last_;
};
