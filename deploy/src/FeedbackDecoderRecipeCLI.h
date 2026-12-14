// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include "TRTInference/FeedbackDecoderPolicy.h"

namespace anchor::trt {
struct DecoderRecipeArgument {
    DiagnosticDecoderRecipe recipe = DiagnosticDecoderRecipe::kV5Profile111Opt1;
    bool explicit_selection = false;
};
// Remove only this named flag; callers retain their existing positional ABI.
inline DecoderRecipeArgument ParseDecoderRecipeArgument(int& argc, char** argv) {
    DecoderRecipeArgument selected;
    int retained = 1;
    const std::string flag = "--feedback-decoder-recipe";
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == flag || argument.rfind(flag + "=", 0) == 0) {
            if (selected.explicit_selection) throw std::invalid_argument("Duplicate --feedback-decoder-recipe");
            std::string value;
            if (argument == flag) {
                if (++i == argc) throw std::invalid_argument("Missing --feedback-decoder-recipe value");
                value = argv[i];
            } else value = argument.substr(flag.size() + 1);
            selected.recipe = ParseDiagnosticDecoderRecipe(value);
            selected.explicit_selection = true;
        } else argv[retained++] = argv[i];
    }
    argc = retained;
    argv[argc] = nullptr;
    return selected;
}
} // namespace anchor::trt
