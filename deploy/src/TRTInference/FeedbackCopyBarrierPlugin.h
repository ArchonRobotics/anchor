// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <string>
#include "FeedbackCopyRouting.h"

namespace anchor::copy178 {
void RegisterPlugin();
#if NV_TENSORRT_MAJOR >= 10
nvinfer1::IPluginV3* MakePlugin();
#endif
const char* ImplementationSHA();
void CheckCreatorRejectsInvalidIdentity();
}
