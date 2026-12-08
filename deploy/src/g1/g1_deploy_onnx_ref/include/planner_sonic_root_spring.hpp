// SONIC root/heading spring equations adapted from NVlabs/GR00T-WholeBodyControl
// motionbricks/motionbricks/motion_backbone/demo/full_agent.py (Apache-2.0).
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Anchor integration: Copyright (c) 2026 Archon Robotics.
// See NOTICE and LICENSES/Apache-2.0.txt for upstream terms.
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <Eigen/Geometry>

namespace anchor {
// A single replan's position/heading curve. The published rational exponential
// is retained, including its derivative (needed to keep gait phase in sync).
// Our adapter anchors time zero at the LAST context pose, matching its output
// timeline; the Python demo anchors at the FIRST pose. This is not a replacement
// for SONIC's variable-duration generative planner.
class PlannerSonicRootSpring {
 public:
  static double PositionRate() { return (4.*std::log(2.))/(.8+1e-5)/2.; }
  static double HeadingRate() { return (4.*std::log(2.))/(.17+1e-5)/2.; }
  static double Value(double x,double v,double goal,double y,double t) {
    t=std::max(0.,t);const double z=y*t,e=1./(1.+z+.48*z*z+.235*z*z*z);
    return goal+((x-goal)+(v+y*(x-goal))*t)*e;
  }
  static double Derivative(double x,double v,double goal,double y,double t) {
    t=std::max(0.,t);const double z=y*t,d=1.+z+.48*z*z+.235*z*z*z;
    const double j0=x-goal,j1=v+y*j0;
    return j1/d-(j0+j1*t)*y*(1.+.96*z+.705*z*z)/(d*d);
  }
  void SetState(const Eigen::Vector2d& position,const Eigen::Vector2d& velocity,
                double heading,double heading_velocity,const Eigen::Vector2d& command,
                double target_heading,double speed_scale=2.) {
    if(!position.allFinite() || !velocity.allFinite() || !command.allFinite() ||
       !std::isfinite(heading) || !std::isfinite(heading_velocity) ||
       !std::isfinite(target_heading) || !std::isfinite(speed_scale) || speed_scale<.5 || speed_scale>2.5)
      throw std::runtime_error("Invalid SONIC root spring state");
    position_=position;velocity_=velocity;heading_=heading;heading_velocity_=heading_velocity;
    target_heading_=heading+std::remainder(target_heading-heading,2*M_PI);
    goal_=position+speed_scale*command;
    // Official idle with zero movement uses facing * .1 and momentum / 2.
    // This is a planner stop only; controller STOP/PAUSE still bypass planning.
    if(command.norm()<1e-8)
      goal_+=.05*velocity.norm()*Eigen::Vector2d(std::cos(target_heading),std::sin(target_heading));
  }
  Eigen::Vector2d Position(double t) const {
    return {Value(position_.x(),velocity_.x(),goal_.x(),PositionRate(),t),
            Value(position_.y(),velocity_.y(),goal_.y(),PositionRate(),t)};
  }
  Eigen::Vector2d Velocity(double t) const {
    return {Derivative(position_.x(),velocity_.x(),goal_.x(),PositionRate(),t),
            Derivative(position_.y(),velocity_.y(),goal_.y(),PositionRate(),t)};
  }
  double Heading(double t) const {return Value(heading_,heading_velocity_,target_heading_,HeadingRate(),t);}
  static double Yaw(const Eigen::Quaterniond& q) {
    const auto f=q*Eigen::Vector3d::UnitX();return std::atan2(f.y(),f.x());
  }
  // Preserve roll/pitch and all joint angles; replace planar root and yaw only.
  void Apply(float* pose,double t,bool wxyz) const {
    const auto xy=Position(t);pose[0]=xy.x();pose[1]=xy.y();
    const Eigen::Quaterniond q=wxyz?Eigen::Quaterniond(pose[3],pose[4],pose[5],pose[6]):
                                       Eigen::Quaterniond(pose[6],pose[3],pose[4],pose[5]);
    const Eigen::Quaterniond r=(Eigen::Quaterniond(Eigen::AngleAxisd(Heading(t)-Yaw(q),Eigen::Vector3d::UnitZ()))*q).normalized();
    if(wxyz){pose[3]=r.w();pose[4]=r.x();pose[5]=r.y();pose[6]=r.z();}
    else {pose[3]=r.x();pose[4]=r.y();pose[5]=r.z();pose[6]=r.w();}
  }
 private:
  Eigen::Vector2d position_=Eigen::Vector2d::Zero(),velocity_=Eigen::Vector2d::Zero(),goal_=Eigen::Vector2d::Zero();
  double heading_=0,heading_velocity_=0,target_heading_=0;
};
} // namespace anchor
