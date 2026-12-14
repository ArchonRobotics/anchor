# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Exercise production FK inventory validation/serialization without a GPU."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

INFER = r'''
#pragma once
#include <cstdint>
namespace nvinfer1 {
struct Dims{int nbDims=0;int64_t d[8]{};};
enum class DataType{kFLOAT};enum class LayerType{kREDUCE,kOTHER};enum class ReduceOperation{kSUM};
struct ITensor{const char*getName(){return "";}DataType getType(){return DataType::kFLOAT;}Dims getDimensions(){return {};};bool isNetworkInput(){return false;}bool isNetworkOutput(){return false;}};
struct ILayer{const char*getName(){return "";}LayerType getType(){return LayerType::kOTHER;}int getNbOutputs(){return 0;}int getNbInputs(){return 0;}ITensor*getOutput(int){return nullptr;}ITensor*getInput(int){return nullptr;}};
struct IReduceLayer:ILayer{ReduceOperation getOperation(){return ReduceOperation::kSUM;}};
struct INetworkDefinition{int getNbInputs(){return 1;}int getNbOutputs(){return 1;}int getNbLayers(){return 0;}ITensor*getInput(int){return nullptr;}ITensor*getOutput(int){return nullptr;}ILayer*getLayer(int){return nullptr;}};
}
'''
CUDA = '#pragma once\nusing cudaError_t=int;inline constexpr int cudaSuccess=0;inline const char*cudaGetErrorString(int){return "error";}\n'
MAIN = r'''
#include "FeedbackFKBoundaries.h"
#include <cassert>
#include <functional>
void Reject(const std::function<void()>& run){bool rejected=false;try{run();}catch(const std::runtime_error&){rejected=true;}assert(rejected);}
int main(){
 anchor::fk::Inventory v;v.inputs={{"obs_dict",{-1,1319}}};v.outputs={{"action",{-1,29}}};v.extras=anchor::fk::Extras();
 for(int i=0;i<88;++i)v.reductions.insert("reduce"+std::to_string(i));
 v.producers.insert("/proprio_fk/Mul_6_output_0");for(int i=0;i<87;++i)v.producers.insert("producer"+std::to_string(i));
 for(const auto& names:{v.reductions,v.producers,v.extras})for(const auto& name:names)v.boundaries[name]={-1,1};
 v.boundaries.begin()->second={-1,2325};
 const std::string sha(64,'a'),file(64,'b');anchor::fk::Validate(v);assert(v.boundaries.size()==178);
 assert(anchor::fk::HostCopyAllowed(v,"action"));assert(!anchor::fk::HostCopyAllowed(v,"feedback_error"));
 for(const auto& item:v.boundaries)assert(!anchor::fk::HostCopyAllowed(v,item.first));
 auto old=anchor::fk::Serialize(v,sha,file);assert(old.starts_with(std::string(anchor::fk::kRecipe)+"\n"));
 assert(anchor::fk::Serialize(anchor::fk::Deserialize(old,sha,file),sha,file)==old);
 auto old_json=anchor::fk::InventoryJSON(v,true);assert(old_json.find("\"host_copied_outputs\":[\"action\"]")!=std::string::npos);
 auto removed=v;removed.inputs["obs_dict"][1]=1882;Reject([&]{anchor::fk::Validate(removed);});
 for(const auto& item:anchor::fk::DiagnosticShapes())v.outputs[item.first]=item.second;
 anchor::fk::Validate(v);for(const auto& item:v.outputs)assert(anchor::fk::HostCopyAllowed(v,item.first));
 for(const auto& item:v.boundaries)assert(!anchor::fk::HostCopyAllowed(v,item.first));
 assert(!anchor::fk::HostCopyAllowed(v,"unexpected"));auto newer=anchor::fk::Serialize(v,sha,file);assert(newer.starts_with(std::string(anchor::fk::kDiagnosticsRecipe)+"\n"));
 assert(anchor::fk::Serialize(anchor::fk::Deserialize(newer,sha,file),sha,file)==newer);
 const auto json=anchor::fk::InventoryJSON(v,true);assert(json.find("\"total_boundary_bytes\":10008")!=std::string::npos);
 assert(json.find("\"host_copied_outputs\":[\"action\",\"feedback_reconstructed_near\",\"feedback_selected_near\",\"feedback_error\"]")!=std::string::npos);
 auto bad=v;bad.outputs["feedback_error"][1]=143;Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.outputs.erase("feedback_error");Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.outputs["unexpected"]={-1,1};Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.inputs["obs_dict"][1]=1882;Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.outputs["feedback_error"][0]=2;Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.boundaries.erase(bad.boundaries.begin());Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.reductions.erase(bad.reductions.begin());Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.producers.erase(bad.producers.begin());Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.extras.erase(bad.extras.begin());Reject([&]{anchor::fk::Validate(bad);});
 auto wrong_recipe=newer;wrong_recipe.replace(0,std::string(anchor::fk::kDiagnosticsRecipe).size(),anchor::fk::kRecipe);
 Reject([&]{anchor::fk::Deserialize(wrong_recipe,sha,file);});
 Reject([&]{anchor::fk::Deserialize(newer,sha,std::string(64,'c'));});
}
'''
class InventoryCPU(unittest.TestCase):
    def test_exact_schema_cache_and_all_boundaries(self):
        include=Path(__file__).resolve().parents[3]/"TRTInference"
        with tempfile.TemporaryDirectory(prefix="anchor-inventory-diag-") as tmp:
            root=Path(tmp);(root/"NvInfer.h").write_text(INFER);(root/"cuda_runtime_api.h").write_text(CUDA);(root/"main.cpp").write_text(MAIN)
            args=[shutil.which("c++"),"-std=c++20","-Wall","-Wextra","-I",str(root),"-I",str(include),str(root/"main.cpp"),"-o",str(root/"test")]
            done=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            subprocess.run([str(root/"test")],check=True,capture_output=True,text=True)
if __name__=="__main__":unittest.main()
