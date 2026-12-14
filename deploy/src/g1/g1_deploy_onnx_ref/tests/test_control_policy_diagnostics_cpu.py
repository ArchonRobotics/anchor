# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Compile the real PolicyEngine against CPU fakes to exercise I/O/lifecycle.

No CUDA/TensorRT/DDS runtime is imported. The fakes implement only the external
API; the production header under test owns all Graph recovery and validity.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

CUDA = r'''
#pragma once
#include <cstddef>
struct CUstream_st { int id; }; using cudaStream_t=CUstream_st*;
using cudaGraph_t=int*;using cudaGraphExec_t=int*;using cudaError_t=int;
inline constexpr int cudaSuccess=0,cudaStreamCaptureModeRelaxed=0;
inline int sync_calls=0,graph_launches=0;inline bool fail_launch=false,capturing=false;
inline const char* cudaGetErrorString(int) { return "injected CUDA error"; }
inline int cudaStreamCreate(cudaStream_t* p) { *p=new CUstream_st{1};return 0; }
inline int cudaStreamDestroy(cudaStream_t p) { delete p;return 0; }
inline int cudaStreamSynchronize(cudaStream_t) { ++sync_calls;return 0; }
inline int cudaGraphLaunch(cudaGraphExec_t,cudaStream_t) { ++graph_launches;if(fail_launch){fail_launch=false;return 1;}return 0; }
inline int cudaStreamBeginCapture(cudaStream_t,int) { capturing=true;return 0; }
inline int cudaStreamEndCapture(cudaStream_t,cudaGraph_t* p) { capturing=false;*p=new int(1);return 0; }
inline int cudaGraphGetNodes(cudaGraph_t,void*,std::size_t* n) { *n=178;return 0; }
inline int cudaGraphInstantiate(cudaGraphExec_t* p,cudaGraph_t,void*,void*,unsigned long long) { *p=new int(2);return 0; }
inline int cudaGraphExecDestroy(cudaGraphExec_t p) { delete p;return 0; }
inline int cudaGraphDestroy(cudaGraph_t p) { delete p;return 0; }
'''
ENGINE = r'''
#pragma once
#include <cuda_runtime.h>
#include <TRTInference/FeedbackDecoderPolicy.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <bit>
#include <map>
#include <string>
#include <tuple>
#include <vector>
namespace anchor::trt { struct CanonicalEncoderRuntime {}; }
template<class T> using TPinnedVector=std::vector<T>;
enum class Precision { FP32,FP16 };enum class DataType { FLOAT,HALF };
struct Options {using AxisNames=std::map<std::string,std::map<int,std::string>>;int deviceID=0;bool strict_fp32=false,feedback_decoder_v2=false,feedback_decoder_diagnostics=false;Precision precision=Precision::FP32;AxisNames dynamic_axes_names;std::tuple<int,int,int> defaultSizes={1,8,16};anchor::trt::DiagnosticDecoderRecipe feedback_diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;};
struct EngineProvenance { std::string path,file_sha256,payload_sha256,hash_header; };
inline bool selected_diagnostics=false,selected_strict=false,fail_output=false,bad_shape=false,fail_capture_enqueue=false;
inline int enqueue_calls=0,copy_calls=0;inline std::vector<std::string> copied_outputs;
inline std::string last_prefix;
inline std::tuple<int,int,int> last_default_sizes;
inline bool FeedbackDecoderHasDiagnostics(const std::string& p){return p.find("new")!=std::string::npos;}
inline bool ConvertONNXToTRT(const Options& o,const std::string&,std::string& file,const std::string prefix,bool) {
 selected_diagnostics=o.feedback_decoder_diagnostics;selected_strict=o.strict_fp32&&!o.feedback_decoder_v2;
 last_prefix=prefix;last_default_sizes=o.defaultSizes;file=prefix+"engine.trt";return true;
}
class TRTInferenceEngine {
 EngineProvenance provenance;
public:
 bool Initialize(const std::string& p,int,const Options::AxisNames&,bool) { provenance={p,"file","payload","header"};return true; }
 bool InitInputs(const std::map<std::string,int>&) {return true;}
 void Destroy() {}
 template<class T> void SetInputData(const std::string&,const T&) {}
 template<class T> void SetInputData(const std::string&,const T*,size_t) {}
 template<class T> void SetInputDataAsync(const std::string&,const T*,size_t,cudaStream_t) {}
 template<class T> void GetOutputDataAsync(const std::string& name,T& out,cudaStream_t) {
  ++copy_calls;copied_outputs.push_back(name);std::fill(out.begin(),out.end(),name=="action"?2.f:3.f);
  if(fail_output && name=="feedback_error"){const volatile std::uint32_t bits=0x7f800000;out[0]=std::bit_cast<float>(std::uint32_t(bits));}
 }
 std::vector<std::string> GetInputTensorNames()const {return {"obs_dict"};}
 std::vector<std::string> GetOutputTensorNames()const {
  std::vector<std::string> names={"action"};if(selected_diagnostics)for(auto n:{"feedback_reconstructed_near","feedback_selected_near","feedback_error"})names.push_back(n);
  if(selected_strict)for(int i=0;i<178;++i)names.push_back("boundary"+std::to_string(i));return names;
 }
 DataType GetTensorDataType(const std::string&)const {return DataType::FLOAT;}
 bool GetTensorShape(const std::string& n,std::vector<int64_t>& out)const {
  out={1,n=="obs_dict"?1319:n=="action"?29:n=="feedback_error"?144:180};if(bad_shape&&n=="feedback_error")out[1]=143;return true;
 }
 bool Enqueue(cudaStream_t) {++enqueue_calls;return !(capturing&&fail_capture_enqueue);}
 const EngineProvenance& GetProvenance()const{return provenance;}
 std::string GetBoundaryInventoryJSON()const{return "{}";}
 std::string GetOptimizationProfilesJSON()const{return "{}";}
};
'''
MAIN = r'''
#include "control_policy.hpp"
#include <cassert>
#include <set>
int main() {
 PolicyEngine engine;
 assert(engine.Initialize("new.onnx",false,true));assert(engine.HasFeedbackDiagnostics());
 assert(last_prefix=="policy_feedback_fp32_fk_178_outputs_feedback_diagnostics_batch1_opt1_r1_");
 assert(last_default_sizes==std::make_tuple(1,1,1));
 using Recipe=anchor::trt::DiagnosticDecoderRecipe;
 assert(engine.Initialize("new.onnx",false,true,false,Recipe::kV4Opt0));
 assert(last_prefix=="policy_feedback_fp32_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1_");
 assert(last_default_sizes==std::make_tuple(1,8,16));
 assert(engine.Initialize("new.onnx",false,true,false,Recipe::kV5Profile111Opt1));
 assert(last_prefix=="policy_feedback_fp32_fk_178_outputs_feedback_diagnostics_batch1_opt1_r1_");
 assert(last_default_sizes==std::make_tuple(1,1,1));
 assert(engine.Initialize("new.onnx",false,true,false,Recipe::kV6Debug178Profile111Opt1));
 assert(last_prefix=="policy_feedback_fp32_fk_178_outputs_feedback_debug178_batch1_opt1_r1_");
 assert(last_default_sizes==std::make_tuple(1,1,1));
 enqueue_calls=copy_calls=sync_calls=0;copied_outputs.clear();assert(engine.Infer());
 assert(enqueue_calls==1&&copy_calls==4&&sync_calls==1&&engine.GetFeedbackDiagnostics().valid);
 assert(std::set<std::string>(copied_outputs.begin(),copied_outputs.end())==std::set<std::string>({"action","feedback_reconstructed_near","feedback_selected_near","feedback_error"}));
 assert(engine.CaptureGraph());assert(engine.GetGraphStatus()=="ready");
 enqueue_calls=copy_calls=sync_calls=0;assert(engine.Infer());
 assert(enqueue_calls==0&&copy_calls==4&&sync_calls==1&&engine.GetFeedbackDiagnostics().valid);
 fail_launch=true;assert(engine.Infer());assert(engine.GetGraphStatus()=="fallback");
 assert(engine.GetFeedbackDiagnostics().valid&&engine.GetGraphNodeCount()==0);
 // Some TensorRT engines reject capture even when EndCapture returns success.
 assert(engine.ResetGraph());fail_capture_enqueue=true;
 assert(!engine.CaptureGraph());fail_capture_enqueue=false;
 assert(engine.GetGraphStatus()=="fallback"&&engine.GetGraphNodeCount()==0);
 assert(engine.GetGraphFallbackReason()=="TensorRT enqueue rejected CUDA graph capture; see TensorRT error log");
 assert(engine.GetFeedbackDiagnostics().valid&&engine.GetActionBuffer()[0]==2.f);
 fail_output=true;assert(!engine.Infer());assert(!engine.GetFeedbackDiagnostics().valid);fail_output=false;
 assert(engine.Initialize("old-feedback.onnx",false,true));assert(!engine.HasFeedbackDiagnostics());
 assert(last_prefix=="policy_feedback_fp32_opt0_fk_178_outputs_action_only_r1_");
 assert(last_default_sizes==std::make_tuple(1,8,16));
 enqueue_calls=copy_calls=sync_calls=0;assert(engine.Infer());assert(copy_calls==1&&sync_calls==1&&!engine.GetFeedbackDiagnostics().valid);
 assert(engine.Initialize("legacy_policy.onnx",false,false));assert(last_prefix=="policy_");
 copy_calls=0;assert(engine.Infer());assert(copy_calls==1&&!engine.HasFeedbackDiagnostics());
 bad_shape=true;assert(!engine.Initialize("new.onnx",false,true));assert(!engine.IsInitialized()&&!engine.GetFeedbackDiagnostics().valid);bad_shape=false;
 assert(engine.Initialize("new.onnx",false,true));assert(engine.Infer());assert(engine.GetFeedbackDiagnostics().valid);
 engine.ResetGraph();assert(!engine.GetFeedbackDiagnostics().valid);engine.Destroy();
 assert(!engine.HasFeedbackDiagnostics()&&!engine.GetFeedbackDiagnostics().valid);
}
'''

class PolicyDiagnosticsCPU(unittest.TestCase):
    def test_production_header_io_graph_fallback_switch_and_invalidity(self):
        compiler=shutil.which("c++")
        self.assertIsNotNone(compiler,"C++ compiler required for production header CPU lifecycle test")
        include=Path(__file__).resolve().parents[1]/"include"
        native=include.parents[2]
        with tempfile.TemporaryDirectory(prefix="anchor-policy-diag-cpu-") as tmp:
            root=Path(tmp);(root/"TRTInference").mkdir()
            (root/"cuda_runtime.h").write_text(CUDA)
            (root/"TRTInference/InferenceEngine.h").write_text(ENGINE)
            (root/"main.cpp").write_text(MAIN)
            subprocess.run([compiler,"-std=c++20","-O3","-ffast-math","-Wall","-Wextra","-I",str(root),"-I",str(include),"-I",str(native),str(root/"main.cpp"),"-o",str(root/"test")],check=True,capture_output=True,text=True)
            result=subprocess.run([str(root/"test")],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

if __name__=="__main__":unittest.main()
