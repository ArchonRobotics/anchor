// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// CPU-only, versioned snapshots of the SAME decoder inference and its applied
// command. No FK recomputation or extra inference belongs in the logging path.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace anchor::feedback {
inline constexpr char kDiagnosticsSchema[] = "anchor_feedback_diagnostics_v1";
struct DecoderDiagnostics {
  std::array<float,180> reconstructed_near{};
  std::array<float,180> selected_near{};
  std::array<float,144> error{};
  bool valid = false;
};
// Production controllers use -ffast-math. Volatile IEEE exponent checks keep
// logging and inference rejection effective under finite-math-only folding.
inline bool DiagnosticsFiniteScalar(float value) {
  const volatile std::uint32_t bits=std::bit_cast<std::uint32_t>(value);
  return (bits & UINT32_C(0x7f800000))!=UINT32_C(0x7f800000);
}
inline bool DiagnosticsFiniteScalar(double value) {
  const volatile std::uint64_t bits=std::bit_cast<std::uint64_t>(value);
  return (bits & UINT64_C(0x7ff0000000000000))!=UINT64_C(0x7ff0000000000000);
}
template<class Values> inline bool DiagnosticsFinite(const Values& values) {
  for(const auto value:values)if(!DiagnosticsFiniteScalar(value))return false;
  return true;
}
struct FeedbackDiagnosticsSnapshot {
  bool available = false;
  bool valid = false;
  std::uint64_t control_tick = 0;
  std::uint64_t state_index = std::numeric_limits<std::uint64_t>::max();
  double inference_time_s = std::numeric_limits<double>::quiet_NaN();
  double error_source = std::numeric_limits<double>::quiet_NaN(); // reference=1, reconstructed=0
  std::string deployment_session_id;
  DecoderDiagnostics decoder;
  std::array<float,1319> decoder_input{};
  std::array<float,29> raw_action{},clipped_action{},q_target{};
  // A new tick always starts invalid. Callers publish only after every input,
  // output and final (post-smoothing) q_target has passed finite/shape checks.
  void BeginTick(std::uint64_t tick,bool supported,const std::string& session) {
    valid=false;decoder.valid=false;available=supported;control_tick=tick;
    state_index=std::numeric_limits<std::uint64_t>::max();
    deployment_session_id=session;
  }
  bool Commit() {
    valid=available && decoder.valid && !deployment_session_id.empty() &&
        control_tick<(std::uint64_t(1)<<53) && state_index<(std::uint64_t(1)<<53) &&
        DiagnosticsFiniteScalar(inference_time_s) && inference_time_s>=0 &&
        (error_source==0 || error_source==1) && decoder_input.back()==error_source && DiagnosticsFinite(decoder.reconstructed_near) &&
        DiagnosticsFinite(decoder.selected_near) && DiagnosticsFinite(decoder.error) &&
        DiagnosticsFinite(decoder_input) && DiagnosticsFinite(raw_action) &&
        DiagnosticsFinite(clipped_action) && DiagnosticsFinite(q_target);
    return valid;
  }
};
// The state logger and decoder must identify the same control-loop sample.
// Token equality also catches accidental publication of an older logger entry.
inline bool MatchesPolicyState(const FeedbackDiagnosticsSnapshot& value,
                               std::uint64_t state_index,
                               const std::vector<double>& token) {
  if(!value.valid || value.state_index!=state_index || token.size()!=64)return false;
  for(std::size_t i=0;i<token.size();++i)
    if(!DiagnosticsFiniteScalar(token[i]) || static_cast<float>(token[i])!=value.decoder_input[i])return false;
  return true;
}
inline constexpr std::array<const char*,10> kDiagnosticsPayloadKeys={
    "feedback_state_index",
    "feedback_error_source","feedback_inference_time_s","feedback_reconstructed_near",
    "feedback_selected_near","feedback_error","feedback_decoder_input","feedback_raw_action",
    "feedback_clipped_action","feedback_q_target"};
// Every publication clears the previous payload first, including invalid and
// legacy ticks. Missing payload is explicit and the recorder fills NaN.
inline void UpdateDiagnosticsWire(std::map<std::string,std::vector<double>>& out,
                                  const FeedbackDiagnosticsSnapshot& value) {
  for(const auto* key:kDiagnosticsPayloadKeys)out.erase(key);
  out["feedback_schema_version"]={value.available?1.:0.};
  out["feedback_diagnostics_valid"]={value.valid?1.:0.};
  out["feedback_control_tick"]={static_cast<double>(value.control_tick)};
  if(!value.valid)return;
  out["feedback_state_index"]={static_cast<double>(value.state_index)};
  out["feedback_error_source"]={value.error_source};
  out["feedback_inference_time_s"]={value.inference_time_s};
  auto put=[&](const char* key,const auto& values){out[key].assign(values.begin(),values.end());};
  put("feedback_reconstructed_near",value.decoder.reconstructed_near);
  put("feedback_selected_near",value.decoder.selected_near);put("feedback_error",value.decoder.error);
  put("feedback_decoder_input",value.decoder_input);put("feedback_raw_action",value.raw_action);
  put("feedback_clipped_action",value.clipped_action);put("feedback_q_target",value.q_target);
}
}
