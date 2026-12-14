// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Standalone CPU test: c++ -std=c++20 -I../include this_file.cpp -o /tmp/test
#include "feedback_diagnostics.hpp"
#include <cassert>
#include <iostream>
using namespace anchor::feedback;
static FeedbackDiagnosticsSnapshot Good(std::uint64_t tick=10) {
  FeedbackDiagnosticsSnapshot x;x.BeginTick(tick,true,"process-A");
  x.state_index=tick+100;
  x.inference_time_s=123.5;x.error_source=1;x.decoder.valid=true;
  x.decoder.reconstructed_near.fill(1.f);x.decoder.selected_near.fill(2.f);x.decoder.error.fill(3.f);
  x.decoder_input.fill(4.f);x.decoder_input.back()=1.f;x.raw_action.fill(5.f);x.clipped_action.fill(6.f);x.q_target.fill(7.f);
  assert(x.Commit());return x;
}
int main() {
  auto value=Good();std::map<std::string,std::vector<double>> wire;
  UpdateDiagnosticsWire(wire,value);
  assert(wire.size()==13 && wire.at("feedback_diagnostics_valid")==std::vector<double>{1});
  assert(wire.at("feedback_state_index")==std::vector<double>{110});
  std::vector<double> token(64,4.);
  assert(MatchesPolicyState(value,110,token));
  assert(!MatchesPolicyState(value,109,token));
  token[63]=3.;assert(!MatchesPolicyState(value,110,token));
  token[63]=4.;token.push_back(4.);assert(!MatchesPolicyState(value,110,token));
  token.resize(64);token[0]=std::bit_cast<double>(UINT64_C(0x7ff8000000000000));
  assert(!MatchesPolicyState(value,110,token));
  assert(wire.at("feedback_reconstructed_near").size()==180 && wire.at("feedback_error").size()==144);
  assert(wire.at("feedback_decoder_input").size()==1319 && wire.at("feedback_q_target")[0]==7.);
  // Starting the next tick prevents the preceding result from being resent.
  value.BeginTick(11,true,"process-A");UpdateDiagnosticsWire(wire,value);
  assert(wire.size()==3 && wire.at("feedback_diagnostics_valid")[0]==0 && wire.at("feedback_control_tick")[0]==11);
  // Legacy model clears new payload and explicitly advertises unavailable.
  value.BeginTick(12,false,"process-A");UpdateDiagnosticsWire(wire,value);
  assert(wire.size()==3 && wire.at("feedback_schema_version")[0]==0 && !value.Commit());
  // Each constituent is checked before atomic publication.
  for(int block=0;block<7;++block) {
    auto x=Good();const volatile std::uint32_t bits=0x7f800000;const float bad=std::bit_cast<float>(std::uint32_t(bits));
    switch(block) {case 0:x.decoder.reconstructed_near[179]=bad;break;case 1:x.decoder.selected_near[179]=bad;break;
      case 2:x.decoder.error[143]=bad;break;case 3:x.decoder_input[1318]=bad;break;case 4:x.raw_action[28]=bad;break;
      case 5:x.clipped_action[28]=bad;break;case 6:x.q_target[28]=bad;break;}
    assert(!x.Commit());UpdateDiagnosticsWire(wire,x);assert(wire.size()==3);
  }
  value=Good();value.decoder_input.back()=0.f;assert(!value.Commit());
  value=Good();value.error_source=2;assert(!value.Commit());
  value=Good();value.inference_time_s=std::bit_cast<double>(UINT64_C(0x7ff8000000000000));assert(!value.Commit());
  value=Good();value.deployment_session_id.clear();assert(!value.Commit());
  value=Good();value.control_tick=std::uint64_t(1)<<53;assert(!value.Commit());
  value=Good();value.state_index=std::uint64_t(1)<<53;assert(!value.Commit());
  value=Good();value.BeginTick(1,true,"process-B");assert(!value.valid && !value.decoder.valid);
  std::cout<<"feedback diagnostic snapshot/legacy/failure/mapping checks passed\n";
}
