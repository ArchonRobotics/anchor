// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <vector>

namespace anchor {
// Integral of a smoothstep velocity ramp. The target displacement must include
// the startup ramp; requesting v*T from rest otherwise forces an overspeed.
inline float RampDisplacement(float initial, float target, float t, float ramp) {
  if (t >= ramp) return target*t - .5f*(target-initial)*ramp;
  const float u=std::clamp(t/ramp,0.f,1.f);
  return initial*t+(target-initial)*ramp*(u*u*u-.5f*u*u*u*u);
}

// Change the clock of the COMPLETE pose path, not just its root. Thus a foot
// that is fixed in world space on the source path remains fixed after retiming
// (up to pose interpolation/FK error). Input/output quaternion order is WXYZ.
// Reject reversals rather than sorting the path and jumping between phases.
inline bool RetimePlanarProgress(float* poses, int frames, float dt,
                                 const Eigen::Vector2f& velocity,
                                 float initial_speed, float ramp, float strength) {
  if (frames<3 || !(dt>0) || !(ramp>0) || !(strength>0 && strength<=1) ||
      !velocity.allFinite() || !std::isfinite(initial_speed)) return false;
  const float speed=velocity.norm();
  if (speed<.05f || initial_speed<-.02f) return false;
  const Eigen::Vector2f axis=velocity/speed;
  std::vector<float> source(poses,poses+36*frames), progress(frames), sample(frames);
  const Eigen::Vector2f start(poses[0],poses[1]);
  for (int f=0;f<frames;++f) {
    progress[f]=axis.dot(Eigen::Vector2f(source[36*f],source[36*f+1])-start);
    if (f && progress[f]<progress[f-1]-.002f) return false;
    if (f) progress[f]=std::max(progress[f],progress[f-1]+1e-6f);
  }
  if (progress.back()<.05f) return false;
  const float duration=(frames-1)*dt;
  const float distance=RampDisplacement(std::max(0.f,initial_speed),speed,duration,ramp);
  if (!(distance>.02f)) return false;
  sample.front()=0;sample.back()=float(frames-1);
  for (int f=1;f<frames-1;++f) {
    const float desired=progress.back()*RampDisplacement(std::max(0.f,initial_speed),speed,f*dt,ramp)/distance;
    const float query=(1-strength)*progress[f]+strength*desired;
    auto it=std::upper_bound(progress.begin(),progress.end(),query);
    int hi=std::clamp(int(it-progress.begin()),1,frames-1),lo=hi-1;
    const float w=std::clamp((query-progress[lo])/(progress[hi]-progress[lo]),0.f,1.f);
    sample[f]=lo+w;
  }
  // Do not accelerate any part of the source path beyond 3x. All validation
  // happens before mutating the buffer so fallback preserves the original.
  for (int f=1;f<frames;++f)
    if (sample[f]<sample[f-1] || sample[f]-sample[f-1]>3.f) return false;
  for (int f=1;f<frames-1;++f) {
    const int lo=int(sample[f]),hi=std::min(lo+1,frames-1);
    const float w=sample[f]-lo;
    const float* a=source.data()+lo*36;const float* b=source.data()+hi*36;
    float* out=poses+f*36;
    for(int j=0;j<36;++j)out[j]=(1-w)*a[j]+w*b[j];
    const auto q=Eigen::Quaternionf(a[3],a[4],a[5],a[6]).normalized().slerp(w,
        Eigen::Quaternionf(b[3],b[4],b[5],b[6]).normalized()).normalized();
    out[3]=q.w();out[4]=q.x();out[5]=q.y();out[6]=q.z();
  }
  return true;
}
} // namespace anchor
