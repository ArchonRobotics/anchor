// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include "fk.hpp"
#include "motion_data_reader.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <stdexcept>

// Project the FINAL blended reference, not just conditioning keyframes.
// Each foot's entire sole box stays on its own side of the pelvis yaw plane.
// G1 matched-scene sole: center (.035,0,-.03), half extents (.085,.03,.005).
// This is a reference constraint, not a guarantee on the physical policy response.
class PlannerFootSeparation {
  using V = Eigen::Vector3d;
  using Q = Eigen::Quaterniond;
  using E = Eigen::Matrix<double,6,1>;
  const RobotFK& fk_;
  std::vector<std::array<double,3>> pos_;
  std::vector<std::array<double,4>> rot_;
  std::array<int,2> feet_;
  bool pairwise_;
  static constexpr double low_[12]={-2.5307,-.5236,-2.7576,-.087267,-.87267,-.2618,
                                    -2.5307,-2.9671,-2.7576,-.087267,-.87267,-.2618};
  static constexpr double high_[12]={2.8798,2.9671,2.7576,2.8798,.5236,.2618,
                                     2.8798,.5236,2.7576,2.8798,.5236,.2618};
  static Q Quat(const std::array<double,4>& q) { return Q(q[0],q[1],q[2],q[3]).normalized(); }
  V Position(int side) const { const auto& p=pos_[feet_[side]]; return V(p[0],p[1],p[2]); }
  double InnerEdge(int side, const V& origin, const V& lateral) const {
    const auto r=Quat(rot_[feet_[side]]).toRotationMatrix();
    const V center=Position(side)+r*V(.035,0.,-.03);
    const double extent=.085*std::abs(lateral.dot(r.col(0)))+
                        .03*std::abs(lateral.dot(r.col(1)))+.005*std::abs(lateral.dot(r.col(2)));
    return (side==0 ? 1. : -1.)*lateral.dot(center-origin)-extent;
  }
 public:
  explicit PlannerFootSeparation(const RobotFK& fk,bool pairwise=false):fk_(fk),pos_(fk.NumJoints()),rot_(fk.NumJoints()),
      feet_{fk.FindNodeIndex("left_ankle_roll_link"),fk.FindNodeIndex("right_ankle_roll_link")},pairwise_(pairwise) {
    if (fk.NumJoints()!=30 || feet_[0]<0 || feet_[1]<0)
      throw std::invalid_argument("Noncross reference requires the validated 29-joint G1 FK");
  }
  // WXYZ root, IsaacLab-order joints. Only leg angles are changed. Atomic per pose.
  double Project(const std::array<double,3>& root, const std::array<double,4>& quaternion,
                 double* joints, double margin) {
    if (!std::isfinite(margin) || margin<=0. || margin>.12)
      throw std::invalid_argument("Noncross sole margin must be in (0,.12] m");
    std::array<double,29> q; std::copy_n(joints,29,q.begin());
    for (double v:q) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite reference joints");
    for (double v:root) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite reference root");
    for (double v:quaternion) if (!std::isfinite(v)) throw std::runtime_error("Nonfinite reference rotation");
    if (Q(quaternion[0],quaternion[1],quaternion[2],quaternion[3]).norm()<.5)
      throw std::runtime_error("Invalid reference root quaternion");
    const V origin(root[0],root[1],root[2]);
    const V forward=Quat(quaternion)*V::UnitX();
    const double yaw=std::atan2(forward.y(),forward.x());
    const V lateral(-std::sin(yaw),std::cos(yaw),0.);
    const auto fk=[&] { fk_.DoFK(pos_.data(),rot_.data(),root,quaternion,q.data()); };
    fk();
    // A common lateral shift of both feet (weight transfer) does not change
    // their separation. Compute the pair correction before changing either
    // foot so the second foot receives the same half of the original deficit.
    const double pair_gap=InnerEdge(0,origin,lateral)+InnerEdge(1,origin,lateral);
    for (int side=0;side<2;++side) {
      const double edge=pairwise_?pair_gap:InnerEdge(side,origin,lateral);
      const double required=pairwise_?margin:margin/2.;
      if (edge>=required+.012) continue;
      // A 2mm reserve absorbs numerical IK error. A quadratic positive-part
      // transition in a 1cm band avoids a velocity kink at constraint activation.
      const double deficit=required+.002-edge, band=.01;
      const double shift=(pairwise_?.5:1.)*(deficit>=band ? deficit : (deficit+band)*(deficit+band)/(4.*band));
      V target=Position(side)+(side==0?1.:-1.)*shift*lateral;
      const Q desired=Quat(rot_[feet_[side]]);
      const auto error=[&]() -> E {
        fk(); E e; e.head<3>()=Position(side)-target;
        const Eigen::AngleAxisd angle(Quat(rot_[feet_[side]])*desired.conjugate());
        e.tail<3>()=.02*angle.angle()*angle.axis(); return e;
      };
      for (int iteration=0;iteration<40;++iteration) {
        E e=error(); if (e.cwiseAbs().maxCoeff()<1e-6) break;
        Eigen::Matrix<double,6,6> jac;
        constexpr double eps=1e-5;
        for (int j=0;j<6;++j) {
          const int index=isaaclab_to_mujoco[side*6+j];
          q[index]+=eps; jac.col(j)=(error()-e)/eps; q[index]-=eps;
        }
        const E step=-(jac.transpose()*jac+1e-8*Eigen::Matrix<double,6,6>::Identity()).ldlt().solve(jac.transpose()*e);
        const double scale=std::min(1.,.15/std::max(.15,step.cwiseAbs().maxCoeff()));
        const auto before=q;
        bool accepted=false;
        for (double alpha : {1.,.5,.25,.125}) {
          for (int j=0;j<6;++j) {
            const int hw=side*6+j, index=isaaclab_to_mujoco[hw];
            q[index]=std::clamp(before[index]+alpha*scale*step[j],low_[hw]+1e-6,high_[hw]-1e-6);
          }
          if (error().squaredNorm()<e.squaredNorm()) { accepted=true; break; }
        }
        if (!accepted) { q=before; break; }
      }
      const E residual=error();
      // Original crossed poses can have strongly rolled feet. Keep orientation
      // as an objective, but permit ankle-limit-induced changes (up to 30deg).
      // Position and the post-IK sole separation remain hard checks.
      const double rotation_tolerance=.0104;
      if (!residual.allFinite() || residual.head<3>().norm()>.001 || residual.tail<3>().norm()>rotation_tolerance)
        throw std::runtime_error("Noncross leg IK infeasible; refusing reference (position error="+
                                 std::to_string(residual.head<3>().norm())+", rotation error rad="+
                                 std::to_string(50.*residual.tail<3>().norm())+")");
    }
    fk();
    if(pairwise_) {
      const double gap=InnerEdge(0,origin,lateral)+InnerEdge(1,origin,lateral);
      if(gap<margin-1e-5)throw std::runtime_error("Noncross pairwise sole separation check failed");
      std::copy(q.begin(),q.end(),joints);
      return gap;
    }
    const double edge=std::min(InnerEdge(0,origin,lateral),InnerEdge(1,origin,lateral));
    if (edge<margin/2.-1e-5) throw std::runtime_error("Noncross reference sole separation check failed");
    std::copy(q.begin(),q.end(),joints);
    return 2.*edge;
  }
  double Apply(MotionSequence& motion, double margin) {
    // Stage changes so infeasible IK never leaves a partly edited reference.
    std::vector<std::array<double,29>> joints(motion.timesteps);
    double minimum=1e9;
    for (int f=0;f<motion.timesteps;++f) {
      std::copy_n(motion.JointPositions(f),29,joints[f].begin());
      minimum=std::min(minimum,Project(motion.BodyPositions(f)[0],motion.BodyQuaternions(f)[0],joints[f].data(),margin));
    }
    for (int f=0;f<motion.timesteps;++f) std::copy(joints[f].begin(),joints[f].end(),motion.JointPositions(f));
    for (int f=0;f<motion.timesteps;++f)
      for (int j=0;j<29;++j) motion.JointVelocities(f)[j]=motion.timesteps<2 ? 0. :
        50.*(joints[std::min(f+1,motion.timesteps-1)][j]-joints[std::min(f,motion.timesteps-2)][j]);
    return minimum;
  }
};
