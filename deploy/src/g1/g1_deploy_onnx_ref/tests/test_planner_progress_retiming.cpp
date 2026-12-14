// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "planner_progress_retiming.hpp"
#include <array>
#include <cassert>

int main() {
  using anchor::RampDisplacement;
  assert(std::abs(RampDisplacement(0,.5f,1.1f,.3f)-.475f)<1e-6f);
  const float h=1e-4f;
  assert(std::abs((RampDisplacement(.2f,.5f,h,.3f)-RampDisplacement(.2f,.5f,0,.3f))/h-.2f)<1e-3f);
  assert(std::abs((RampDisplacement(.2f,.5f,.3f+h,.3f)-RampDisplacement(.2f,.5f,.3f-h,.3f))/(2*h)-.5f)<1e-3f);
  std::array<float,36*34> q{};
  for (int f=0;f<34;++f) {
    const float t=f/30.f, x=.5f*t+.04f*std::sin(t*6.f);
    q[f*36]=x;q[f*36+2]=.78f;
    q[f*36+3]=std::cos(.15f*x);q[f*36+6]=std::sin(.15f*x);
    // Every coordinate is a function of source path position, so independently
    // moving only the root would fail this invariant.
    q[f*36+7]=2*x;q[f*36+8]=-x;
  }
  const auto old=q;
  assert(anchor::RetimePlanarProgress(q.data(),34,1.f/30,{.5f,0},.5f,.3f,1));
  for(int f=0;f<34;++f) {
    assert(std::abs(q[f*36]-old[33*36]*f/33)<2e-6);
    assert(std::abs(q[f*36+7]-2*q[f*36])<1e-6);
    assert(std::abs(q[f*36+8]+q[f*36])<1e-6);
    assert(std::abs(q[f*36+3]-std::cos(.15f*q[f*36]))<1e-6);
    assert(std::abs(q[f*36+6]-std::sin(.15f*q[f*36]))<1e-6);
  }
  for(int j=0;j<36;++j) assert(q[j]==old[j] && q[33*36+j]==old[33*36+j]);
  q=old;q[12*36]=q[11*36]-.05f;auto bad=q;
  assert(!anchor::RetimePlanarProgress(q.data(),34,1.f/30,{.5f,0},.5f,.3f,1));assert(q==bad);
  q=old;assert(!anchor::RetimePlanarProgress(q.data(),34,1.f/30,{0,0},0,.3f,1));assert(q==old);
  assert(!anchor::RetimePlanarProgress(q.data(),34,1.f/30,{.5f,0},-.5f,.3f,1));assert(q==old);
  // Both lateral signs use the same progress ordering, not signed world Y.
  for (float sign : {-1.f,1.f}) {
    q=old;
    for(int f=0;f<34;++f){q[f*36+1]=sign*q[f*36];q[f*36]=0;}
    assert(anchor::RetimePlanarProgress(q.data(),34,1.f/30,{0,sign*.5f},.5f,.3f,1));
    for(int f=0;f<34;++f)
      assert(std::abs(q[f*36+1]-sign*old[33*36]*f/33)<2e-6);
  }
}
