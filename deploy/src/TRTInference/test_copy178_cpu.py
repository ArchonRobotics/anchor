# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""CPU checks for the production all-consumer copy-barrier graph rewrite."""
from pathlib import Path
import importlib.util
import shutil
import subprocess
import tempfile
import unittest

MAIN = r'''
#include "FeedbackCopyRouting.h"
#include <cassert>
#include <functional>
#include <memory>
using namespace anchor::copy178;
struct Tensor {
 std::string name;bool input=false,output=false;
 const char* getName(){return name.c_str();}void setName(const char*n){name=n;}
 bool isNetworkInput(){return input;}bool isNetworkOutput(){return output;}
};
struct Layer {
 std::string name;std::vector<Tensor*> in,out;
 const char*getName(){return name.c_str();}int getNbInputs(){return in.size();}int getNbOutputs(){return out.size();}
 Tensor*getInput(int i){return in.at(i);}Tensor*getOutput(int i){return out.at(i);}
 void setInput(int i,Tensor&t){in.at(i)=&t;}
};
struct Network {
 std::vector<std::unique_ptr<Tensor>> tensors;std::vector<std::unique_ptr<Layer>> layers;
 std::vector<Tensor*> inputs,outputs;
 Tensor* TensorNamed(std::string name){tensors.push_back(std::make_unique<Tensor>(Tensor{name}));return tensors.back().get();}
 Layer* Add(std::string name,std::vector<Tensor*> in,Tensor*out){layers.push_back(std::make_unique<Layer>(Layer{name,in,{out}}));return layers.back().get();}
 int getNbInputs(){return inputs.size();}int getNbOutputs(){return outputs.size();}int getNbLayers(){return layers.size();}
 Tensor*getInput(int i){return inputs.at(i);}Tensor*getOutput(int i){return outputs.at(i);}Layer*getLayer(int i){return layers.at(i).get();}
 void markOutput(Tensor&t){assert(!t.output);t.output=true;outputs.push_back(&t);}bool isDebugTensor(Tensor&){return false;}
};
struct Fixture {
 Network network;std::map<std::string,Tensor*> boundaries;std::vector<Tensor*> public_outputs;
 Fixture(){
  auto*x=network.TensorNamed("input");x->input=true;network.inputs.push_back(x);
  auto*a=network.TensorNamed("A"),*b=network.TensorNamed("B"),*c=network.TensorNamed("C");
  network.Add("makeA",{x},a);network.Add("makeB",{a,a},b);network.Add("makeC",{a,b},c);
  for(int i=0;i<4;++i){auto*t=network.TensorNamed("public"+std::to_string(i));network.Add("output"+std::to_string(i),{b,c,x},t);network.markOutput(*t);public_outputs.push_back(t);}
  boundaries={{"A",a},{"B",b},{"C",c}};
 }
 Layer* Copy(Tensor*raw,const std::string&name){return network.Add(name,{raw},network.TensorNamed("pending"));}
};
void Reject(const std::function<void()>&run){bool bad=false;try{run();}catch(const std::runtime_error&){bad=true;}assert(bad);}
int main(){
 {Fixture f;const auto old=f.boundaries;auto routes=CollectRouting(f.network,f.boundaries);
  assert(routes.routes.at("A").original_consumers.size()==3);
  assert(routes.routes.at("A").original_consumers[0].input_index==0 && routes.routes.at("A").original_consumers[1].input_index==1);
  ApplyRouting(f.network,routes,f.boundaries,[&](auto*raw,const auto&name){return f.Copy(raw,name);});
  assert(f.network.getNbLayers()==10 && f.network.getNbOutputs()==7);
  for(size_t i=0;i<4;++i)assert(f.network.getOutput(i)==f.public_outputs[i]);
  for(const auto&[name,raw]:old){assert(raw!=f.boundaries.at(name));assert(f.boundaries.at(name)->name==name);assert(!raw->output);}
  assert(f.network.getLayer(1)->getInput(0)==f.boundaries.at("A"));
  assert(f.network.getLayer(1)->getInput(1)==f.boundaries.at("A"));
  assert(f.network.getLayer(2)->getInput(0)==f.boundaries.at("A"));
  assert(f.network.getLayer(2)->getInput(1)==f.boundaries.at("B"));
 }
 {Fixture f;auto routes=CollectRouting(f.network,f.boundaries);routes.routes.at("A").original_consumers.pop_back();
  Reject([&]{ApplyRouting(f.network,routes,f.boundaries,[&](auto*r,const auto&n){return f.Copy(r,n);});});}
 {Fixture f;auto routes=CollectRouting(f.network,f.boundaries);routes.routes.at("A").original_consumers.push_back(routes.routes.at("A").original_consumers.back());
  Reject([&]{ApplyRouting(f.network,routes,f.boundaries,[&](auto*r,const auto&n){return f.Copy(r,n);});});}
 {Fixture f;auto routes=CollectRouting(f.network,f.boundaries);routes.routes.at("A").original_consumers[0].layer_name="wrong";
  Reject([&]{ApplyRouting(f.network,routes,f.boundaries,[&](auto*r,const auto&n){return f.Copy(r,n);});});}
 {Fixture f;auto routes=CollectRouting(f.network,f.boundaries);
  Reject([&]{ApplyRouting(f.network,routes,f.boundaries,[&](auto*r,const auto&n){return f.network.Add(n,{r},r);});});}
 {Fixture f;auto routes=CollectRouting(f.network,f.boundaries);
  Reject([&]{ApplyRouting(f.network,routes,f.boundaries,[&](auto*r,const auto&n){auto*l=f.Copy(r,n);f.network.outputs[0]=l->getOutput(0);return l;});});}
 {Fixture f;auto routes=CollectRouting(f.network,f.boundaries);f.network.Add("late",{f.boundaries.at("A")},f.network.TensorNamed("late"));
  Reject([&]{ApplyRouting(f.network,routes,f.boundaries,[&](auto*r,const auto&n){return f.Copy(r,n);});});}
 {Fixture f;f.network.getLayer(0)->name="anchor_copy178_0000";Reject([&]{CollectRouting(f.network,f.boundaries);});}
 {Fixture f;f.boundaries.at("B")->output=true;Reject([&]{CollectRouting(f.network,f.boundaries);});}
}
'''


class Copy178CPU(unittest.TestCase):
    def test_all_original_consumers_and_public_outputs(self):
        with tempfile.TemporaryDirectory(prefix="anchor-copy178-") as tmp:
            root = Path(tmp)
            (root / "main.cpp").write_text(MAIN)
            compiler = shutil.which("c++")
            self.assertIsNotNone(compiler, "C++20 compiler is required")
            done = subprocess.run([compiler, "-std=c++20", "-Wall", "-Wextra", "-I",
                                   str(Path(__file__).resolve().parent), str(root / "main.cpp"),
                                   "-o", str(root / "test")], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            subprocess.run([str(root / "test")], check=True, capture_output=True, text=True)


    def test_v7_inventory_roundtrip_identity_and_route_rejections(self):
        fixture_path = Path(__file__).resolve().parent.parent / "g1/g1_deploy_onnx_ref/tests/test_feedback_inventory_cpu.py"
        spec = importlib.util.spec_from_file_location("inventory_fixture", fixture_path)
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        extra = r"""
 v.diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1;
 v.copy_implementation_sha=sha;v.copy_routing.original_layer_count=178;int ordinal=0;
 for(const auto& [name,shape]:v.boundaries){(void)shape;anchor::copy178::Route route;
  route.raw_tensor=anchor::copy178::IndexedName("__anchor_copy178_raw_",ordinal);
  route.copy_layer=anchor::copy178::IndexedName("anchor_copy178_",ordinal);
  route.original_consumers.push_back({ordinal,0,"original_"+std::to_string(ordinal)});
  v.copy_routing.routes[name]=route;++ordinal;
 }
 const auto copy=anchor::fk::Serialize(v,sha,file);
 assert(copy.starts_with("strict_fp32_tf32_off_fk_178_outputs_feedback_copy178_batch1_opt1_r1\n"));
 assert(anchor::fk::Serialize(anchor::fk::Deserialize(copy,sha,file),sha,file)==copy);
 const auto copy_json=anchor::fk::InventoryJSON(v,true);
 assert(copy_json.find("\"count\":178")!=std::string::npos);
 assert(copy_json.find("\"total_boundary_bytes\":10008")!=std::string::npos);
 assert(copy_json.find("\"remaining_original_consumers\":0")!=std::string::npos);
 assert(copy_json.find("\"debug_tensor_count\":0")!=std::string::npos);
 bad=v;bad.copy_implementation_sha.clear();Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.copy_implementation_sha=std::string(64,'X');Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.copy_routing.routes.begin()->second.original_consumers.clear();Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.copy_routing.routes.erase(bad.copy_routing.routes.begin());Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.copy_routing.routes.begin()->second.raw_tensor="wrong";Reject([&]{anchor::fk::Validate(bad);});
 bad=v;bad.diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;Reject([&]{anchor::fk::Validate(bad);});
 Reject([&]{anchor::fk::Deserialize(copy+"COPY_ID "+sha+"\n",sha,file);});
"""
        main = fixture.MAIN.rsplit("}", 1)[0] + extra + "}\n"
        with tempfile.TemporaryDirectory(prefix="anchor-copy178-inventory-") as tmp:
            root = Path(tmp)
            (root / "NvInfer.h").write_text(fixture.INFER)
            (root / "cuda_runtime_api.h").write_text(fixture.CUDA)
            (root / "main.cpp").write_text(main)
            done = subprocess.run([shutil.which("c++"), "-std=c++20", "-Wall", "-Wextra",
                                   "-I", str(root), "-I", str(Path(__file__).resolve().parent),
                                   str(root / "main.cpp"), "-o", str(root / "test")],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            subprocess.run([str(root / "test")], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
