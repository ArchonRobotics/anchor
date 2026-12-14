// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// Versioned build policies for the four-public-output feedback decoder only.
// Action-only, v2 and legacy policies deliberately keep their existing recipes.
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace anchor::trt {
enum class DiagnosticDecoderRecipe { kV4Opt0, kV5Profile111Opt1, kV6Debug178Profile111Opt1, kV7Copy178Profile111Opt1 };
struct DiagnosticDecoderPolicy {
    const char* selector;
    const char* compile_recipe;
    const char* cache_prefix;
    std::array<int, 3> batch_profile;
    int builder_optimization_level;
    std::tuple<int,int,int> BatchSizes() const {
        return {batch_profile[0], batch_profile[1], batch_profile[2]};
    }
};
inline const DiagnosticDecoderPolicy& GetDiagnosticDecoderPolicy(DiagnosticDecoderRecipe recipe) {
    static const DiagnosticDecoderPolicy v4={"feedback_diagnostics_opt0_r1",
        "strict_fp32_tf32_off_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1",
        "policy_feedback_fp32_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1_", {1,8,16}, 0};
    static const DiagnosticDecoderPolicy v5={"feedback_diagnostics_batch1_opt1_r1",
        "strict_fp32_tf32_off_fk_178_outputs_feedback_diagnostics_batch1_opt1_r1",
        "policy_feedback_fp32_fk_178_outputs_feedback_diagnostics_batch1_opt1_r1_", {1,1,1}, 1};
    static const DiagnosticDecoderPolicy v6={"feedback_debug178_batch1_opt1_r1","strict_fp32_tf32_off_fk_178_outputs_feedback_debug178_batch1_opt1_r1","policy_feedback_fp32_fk_178_outputs_feedback_debug178_batch1_opt1_r1_",{1,1,1},1};
    static const DiagnosticDecoderPolicy v7={"feedback_copy178_batch1_opt1_r1","strict_fp32_tf32_off_fk_178_outputs_feedback_copy178_batch1_opt1_r1","policy_feedback_fp32_fk_178_outputs_feedback_copy178_batch1_opt1_r1_",{1,1,1},1};
    switch(recipe) {
        case DiagnosticDecoderRecipe::kV4Opt0: return v4;
        case DiagnosticDecoderRecipe::kV5Profile111Opt1: return v5;
        case DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1: return v6;
        case DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1: return v7;
    }
    throw std::invalid_argument("Unknown feedback diagnostic decoder recipe enum");
}
inline DiagnosticDecoderRecipe ParseDiagnosticDecoderRecipe(const std::string& selector) {
    for(auto recipe : {DiagnosticDecoderRecipe::kV4Opt0, DiagnosticDecoderRecipe::kV5Profile111Opt1, DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1, DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1})
        if(selector==GetDiagnosticDecoderPolicy(recipe).selector) return recipe;
    throw std::invalid_argument("Unsupported feedback decoder recipe: "+selector);
}
inline bool DiagnosticRecipeFromCacheBasename(const std::string& basename, DiagnosticDecoderRecipe& recipe) {
    for(auto candidate : {DiagnosticDecoderRecipe::kV4Opt0, DiagnosticDecoderRecipe::kV5Profile111Opt1, DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1, DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1}) {
        const std::string prefix=GetDiagnosticDecoderPolicy(candidate).cache_prefix;
        if(basename.rfind(prefix,0)==0) { recipe=candidate; return true; }
    }
    return false;
}
// The loader calls this with shapes read from the deserialized engine. A static
// batch-one v4 ONNX legitimately has 111, despite the old dynamic default 1816.
inline void ValidateDiagnosticProfile(DiagnosticDecoderRecipe recipe, int profile_count,
        const std::vector<int64_t>& declared_input,
        const std::array<std::vector<int64_t>,3>& actual) {
    if(profile_count!=1 || declared_input.size()!=2 || declared_input[1]!=1319 ||
       (declared_input[0]!=-1 && declared_input[0]!=1))
        throw std::runtime_error("Diagnostic decoder requires one profile and obs_dict width1319");
    const auto& policy=GetDiagnosticDecoderPolicy(recipe);
    for(size_t i=0;i<actual.size();++i) {
        const int batch=declared_input[0]==1 ? 1 : policy.batch_profile[i];
        if(actual[i]!=std::vector<int64_t>{batch,1319})
            throw std::runtime_error("Diagnostic decoder actual optimization profile differs from its recipe");
    }
}
} // namespace anchor::trt
