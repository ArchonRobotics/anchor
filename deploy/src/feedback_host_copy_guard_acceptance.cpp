// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Actual production-library D2H allowlist acceptance; no controller or DDS.
// Run against a freshly compiled v3/v4 cache. It allocates/zeros I/O and copies
// those buffers; it does not execute an inference or send robot commands.
#include <TRTInference/InferenceEngine.h>
#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
int main(int argc,char** argv) {
  if(argc!=3){std::cerr<<"usage: feedback_host_copy_guard_acceptance ENGINE.trt v3|v4\n";return 1;}
  cudaStream_t stream=nullptr;
  try {
    const std::string mode=argv[2];if(mode!="v3"&&mode!="v4")throw std::runtime_error("Unsupported guard test schema");
    TRTInferenceEngine engine;
    if(!engine.Initialize(argv[1],0,{},true)||!engine.InitInputs({}))throw std::runtime_error("Cannot initialize accepted strict engine");
    std::set<std::string> allowed={"action"};
    if(mode=="v4")for(const auto* n:{"feedback_reconstructed_near","feedback_selected_near","feedback_error"})allowed.insert(n);
    auto status=cudaStreamCreate(&stream);if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    size_t allowed_sync=0,allowed_async=0,blocked_sync=0,blocked_async=0;
    for(const auto& name:engine.GetOutputTensorNames()) {
      std::vector<int64_t> shape;if(!engine.GetTensorShape(name,shape))throw std::runtime_error("Missing output shape");
      size_t count=1;for(const auto dim:shape){if(dim<=0)throw std::runtime_error("Unresolved output");count*=size_t(dim);}
      std::vector<float> host(count,1.f);
      for(bool async:{false,true}) {
        bool blocked=false;
        try {
          if(async)engine.GetOutputDataAsync(name,host.data(),host.size(),stream);
          else engine.GetOutputData(name,host.data(),host.size());
        } catch(const std::runtime_error& error) {
          if(std::string(error.what()).find("Feedback FK boundaries stay on GPU;")!=0)throw;
          blocked=true;
        }
        if(allowed.contains(name)) {
          if(blocked)throw std::runtime_error("Public diagnostic/action output was blocked: "+name);
          if(async)++allowed_async;else ++allowed_sync;
        } else {
          if(!blocked)throw std::runtime_error("FK boundary escaped to host: "+name);
          if(async)++blocked_async;else ++blocked_sync;
        }
      }
    }
    if(cudaStreamSynchronize(stream)!=cudaSuccess)throw std::runtime_error("Guard copy synchronization failed");
    if(allowed_sync!=allowed.size()||allowed_async!=allowed.size()||blocked_sync!=178||blocked_async!=178)
      throw std::runtime_error("Incomplete actual-API guard coverage");
    std::cout<<"{\"schema\":\"feedback_host_copy_guard_acceptance_v1\",\"passed\":true,\"mode\":\""<<mode
      <<"\",\"allowed_sync\":"<<allowed_sync<<",\"allowed_async\":"<<allowed_async
      <<",\"blocked_sync\":"<<blocked_sync<<",\"blocked_async\":"<<blocked_async
      <<",\"engine_file_sha256\":\""<<engine.GetProvenance().file_sha256
      <<"\",\"inference_executed\":false,\"controller_started\":false}\n";
    cudaStreamDestroy(stream);return 0;
  } catch(const std::exception& error) {
    if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}std::cerr<<error.what()<<'\n';return 2;
  }
}
