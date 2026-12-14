// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// The feedback decoder's accepted FK materialization contract.  This derives
// boundaries from the original parsed graph; it contains no checkpoint names.
#include <NvInfer.h>
#include "FeedbackDecoderPolicy.h"
#include "FeedbackCopyRouting.h"
#include <cuda_runtime_api.h>
#include <map>
#include <set>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <filesystem>
#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/stat.h>

namespace anchor::fk {
inline constexpr char kRecipe[]="strict_fp32_tf32_off_opt0_fk_178_outputs_action_only_r1";
inline constexpr char kDiagnosticsRecipe[]="strict_fp32_tf32_off_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1";
inline constexpr char kDiagnosticsCachePrefix[]="policy_feedback_fp32_opt0_fk_178_outputs_feedback_diagnostics_opt0_r1_";
inline constexpr char kV2Recipe[]="strict_fp32_tf32_off_opt0_fk_reduce_producer_barrier_v2";
inline constexpr char kCachePrefix[]="policy_feedback_fp32_opt0_fk_178_outputs_action_only_r1_";
using Shapes=std::map<std::string,std::vector<int64_t>>;
struct Inventory {
    Shapes boundaries,inputs,outputs;
    // Default preserves the byte-identical v4 descriptor on old cache hits.
    anchor::trt::DiagnosticDecoderRecipe diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV4Opt0;
    std::set<std::string> reductions,producers,extras;
    std::string copy_implementation_sha;
    anchor::copy178::Routing copy_routing;
    std::map<std::string,nvinfer1::ITensor*> tensors; // Build only, never serialized.
};
inline const std::set<std::string>& Extras() {
    static const std::set<std::string> x={"/proprio_fk/Add_4_output_0","/proprio_fk/Unsqueeze_5_output_0","/proprio_fk/Mul_6_output_0"};return x;
}
inline void CheckCUDA(cudaError_t code,const std::string& what) {
    if(code!=cudaSuccess)throw std::runtime_error(what+": "+cudaGetErrorString(code));
}
inline std::vector<int64_t> Shape(const nvinfer1::Dims& dims) {
    std::vector<int64_t> x;for(int i=0;i<dims.nbDims;++i)x.push_back(dims.d[i]);return x;
}
inline bool ShapeMatches(const nvinfer1::Dims& dims,const std::vector<int64_t>& expected) {
    if(dims.nbDims!=int(expected.size()))return false;
    for(int i=0;i<dims.nbDims;++i)if(expected[i]==-1?(dims.d[i]!=-1 && dims.d[i]!=1):dims.d[i]!=expected[i])return false;
    return true;
}
inline bool HasCopyBarriers(const Inventory& v) { return v.diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1; }
inline bool HasDiagnostics(const Inventory& v) { return v.outputs.size()==4; }
inline bool HostCopyAllowed(const Inventory& v,const std::string& name) { return v.outputs.contains(name); }
inline const char* Recipe(const Inventory& v) { return HasDiagnostics(v)?anchor::trt::GetDiagnosticDecoderPolicy(v.diagnostic_recipe).compile_recipe:kRecipe; }
inline const Shapes& DiagnosticShapes() {
    static const Shapes shapes={{"feedback_reconstructed_near",{-1,180}},
        {"feedback_selected_near",{-1,180}},{"feedback_error",{-1,144}}};return shapes;
}
inline void Validate(const Inventory& v) {
    if(v.reductions.size()!=88 || v.producers.size()!=88 || v.extras!=Extras() || v.boundaries.size()!=178 ||
       v.inputs.size()!=1 || (v.outputs.size()!=1 && v.outputs.size()!=4) || !v.inputs.contains("obs_dict") || !v.outputs.contains("action"))
        throw std::runtime_error("Feedback FK topology requires 88 reductions, 88 producers and 178 unique boundaries");
    auto names=v.reductions;names.insert(v.producers.begin(),v.producers.end());names.insert(v.extras.begin(),v.extras.end());
    if(names.size()!=178)throw std::runtime_error("Feedback FK boundary union is not 178");
    for(const auto& name:names)if(!v.boundaries.contains(name))throw std::runtime_error("Missing FK boundary: "+name);
    if(HasCopyBarriers(v)) {
        if(!HasDiagnostics(v) || v.copy_implementation_sha.size()!=64 ||
           !std::all_of(v.copy_implementation_sha.begin(),v.copy_implementation_sha.end(),[](char c){return (c>='0' && c<='9') || (c>='a' && c<='f');}))
            throw std::runtime_error("Copy-barrier inventory requires diagnostics and an implementation SHA");
        anchor::copy178::ValidateRouting(v.copy_routing,names);
    } else if(!v.copy_implementation_sha.empty() || !v.copy_routing.routes.empty() || v.copy_routing.original_layer_count!=0)
        throw std::runtime_error("Unexpected copy-barrier identity on another recipe");
    auto valid_shapes=[](const Shapes& values) {
        for(const auto& item:values) {
            if(item.first.empty() || item.second.empty())throw std::runtime_error("Unnamed/scalar FK boundary");
            for(size_t i=0;i<item.second.size();++i)if(item.second[i]<=0 && !(i==0 && item.second[i]==-1))
                throw std::runtime_error("Unsupported FK dynamic dimension: "+item.first);
        }
    };
    valid_shapes(v.boundaries);valid_shapes(v.inputs);valid_shapes(v.outputs);
    if(v.inputs.at("obs_dict").size()!=2 || v.inputs.at("obs_dict")[1]!=1319 ||
       v.outputs.at("action").size()!=2 || v.outputs.at("action")[1]!=29)
        throw std::runtime_error("Unsupported feedback decoder input/action shape");
    for(const auto& item:v.inputs)if(item.second[0]!=-1 && item.second[0]!=1)
        throw std::runtime_error("Feedback requires batch one or dynamic batch");
    for(const auto& item:v.outputs)if(item.second[0]!=-1 && item.second[0]!=1)
        throw std::runtime_error("Feedback output requires batch one or dynamic batch");
    if(HasDiagnostics(v)) {
        if(v.inputs.at("obs_dict")[1]!=1319)throw std::runtime_error("Diagnostics v1 requires decoder input1319");
        for(const auto& item:DiagnosticShapes()) {
            const auto found=v.outputs.find(item.first);
            if(found==v.outputs.end() || found->second.size()!=2 || found->second[1]!=item.second[1])
                throw std::runtime_error("Feedback diagnostic output name/shape mismatch: "+item.first);
        }
    }
}
inline Inventory Collect(nvinfer1::INetworkDefinition& network) {
    Inventory v;
    if(network.getNbInputs()!=1 || (network.getNbOutputs()!=1 && network.getNbOutputs()!=4))throw std::runtime_error("FK recipe requires original one input and action-only or diagnostic ONNX");
    auto add=[&](nvinfer1::ITensor* t,Shapes& shapes) {
        if(!t || !t->getName() || !*t->getName() || t->getType()!=nvinfer1::DataType::kFLOAT)
            throw std::runtime_error("Feedback FK tensor must be named FLOAT");
        const std::string name=t->getName();
        if(v.tensors.contains(name) && v.tensors.at(name)!=t)throw std::runtime_error("Duplicate feedback FK tensor name: "+name);
        shapes[name]=Shape(t->getDimensions());v.tensors[name]=t;return name;
    };
    add(network.getInput(0),v.inputs);
    for(int i=0;i<network.getNbOutputs();++i)add(network.getOutput(i),v.outputs);
    auto boundary=[&](nvinfer1::ITensor* t) {
        if(!t || t->isNetworkInput() || t->isNetworkOutput())throw std::runtime_error("FK boundary cannot replace original input/action");
        return add(t,v.boundaries);
    };
    for(int i=0;i<network.getNbLayers();++i) {
        auto* l=network.getLayer(i);const std::string name=l->getName()?l->getName():"";
        if(l->getType()==nvinfer1::LayerType::kREDUCE && name.find("/proprio_fk/")!=std::string::npos) {
            auto* reduce=static_cast<nvinfer1::IReduceLayer*>(l);
            if(reduce->getOperation()!=nvinfer1::ReduceOperation::kSUM || l->getNbOutputs()!=1 || l->getNbInputs()<1)
                throw std::runtime_error("FK materialization requires one-output SUM reductions");
            v.reductions.insert(boundary(l->getOutput(0)));
            v.producers.insert(boundary(l->getInput(0)));
        }
        for(int j=0;j<l->getNbOutputs();++j) {
            auto* t=l->getOutput(j);const std::string tn=t && t->getName()?t->getName():"";
            if(Extras().count(tn))v.extras.insert(boundary(t));
        }
    }
    Validate(v);return v;
}
// This deterministic descriptor is compared with a fresh parse on every cache
// hit; runtime validates all serialized engine tensors against the same values.
inline std::string Serialize(const Inventory& v,const std::string& hash,const std::string& file_sha) {
    Validate(v);std::ostringstream s;s<<Recipe(v)<<'\n'<<hash<<'\n'<<file_sha<<'\n';
    auto shapes=[&](const char* mode,const Shapes& values) {
        for(const auto& item:values) {s<<mode<<' '<<std::quoted(item.first)<<' '<<item.second.size();for(auto d:item.second)s<<' '<<d;s<<'\n';}
    };
    shapes("INPUT",v.inputs);shapes("ACTION",v.outputs);shapes("BOUNDARY",v.boundaries);
    auto names=[&](const char* role,const std::set<std::string>& values){for(const auto& name:values)s<<role<<' '<<std::quoted(name)<<'\n';};
    names("REDUCTION",v.reductions);names("PRODUCER",v.producers);names("EXTRA",v.extras);
    if(HasCopyBarriers(v)) {
        s<<"COPY_ID "<<std::quoted(v.copy_implementation_sha)<<'\n'<<"COPY_LAYERS "<<v.copy_routing.original_layer_count<<'\n';
        for(const auto& [name,route]:v.copy_routing.routes) {
            s<<"COPY "<<std::quoted(name)<<' '<<std::quoted(route.raw_tensor)<<' '<<std::quoted(route.copy_layer)<<' '<<route.original_consumers.size();
            for(const auto& edge:route.original_consumers)s<<' '<<edge.layer_index<<' '<<edge.input_index<<' '<<std::quoted(edge.layer_name);
            s<<'\n';
        }
    }
    return s.str();
}
inline Inventory Deserialize(const std::string& bytes,const std::string& hash,const std::string& file_sha) {
    std::istringstream s(bytes);std::string recipe,header,actual_file_sha;
    if(!std::getline(s,recipe) || !std::getline(s,header) || !std::getline(s,actual_file_sha) || (recipe!=kRecipe && recipe!=kDiagnosticsRecipe && recipe!=anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1).compile_recipe && recipe!=anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1).compile_recipe && recipe!=anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1).compile_recipe) || header!=hash || hash.size()!=64 || file_sha.size()!=64 || actual_file_sha!=file_sha)
        throw std::runtime_error("Feedback FK inventory does not match engine cache header");
    Inventory v;std::string line;
    if(recipe==anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1).compile_recipe)
        v.diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV5Profile111Opt1;
    if(recipe==anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1).compile_recipe) v.diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1;
    if(recipe==anchor::trt::GetDiagnosticDecoderPolicy(anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1).compile_recipe) v.diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1;
    while(std::getline(s,line)) {
        std::istringstream row(line);std::string kind,name;if(!(row>>kind>>std::quoted(name)))throw std::runtime_error("Malformed FK inventory");
        if(kind=="COPY_ID") {
            if(!v.copy_implementation_sha.empty())throw std::runtime_error("Duplicate copy-barrier identity");
            v.copy_implementation_sha=name;
        } else if(kind=="COPY_LAYERS") {
            std::istringstream count(name);int value=0;count>>value;count>>std::ws;
            if(!count.eof() || value<=0 || v.copy_routing.original_layer_count!=0)throw std::runtime_error("Invalid copy-barrier original layer count");
            v.copy_routing.original_layer_count=value;
        } else if(kind=="COPY") {
            anchor::copy178::Route route;size_t count=0;
            if(!(row>>std::quoted(route.raw_tensor)>>std::quoted(route.copy_layer)>>count) || count==0 || count>100000)
                throw std::runtime_error("Invalid copy-barrier route");
            for(size_t i=0;i<count;++i) {
                anchor::copy178::Consumer edge;
                if(!(row>>edge.layer_index>>edge.input_index>>std::quoted(edge.layer_name)))throw std::runtime_error("Missing copy-barrier consumer");
                route.original_consumers.push_back(std::move(edge));
            }
            if(!v.copy_routing.routes.emplace(name,std::move(route)).second)throw std::runtime_error("Duplicate copy-barrier route");
        } else if(kind=="INPUT" || kind=="ACTION" || kind=="BOUNDARY") {
            size_t n=0;if(!(row>>n) || n==0 || n>8)throw std::runtime_error("Malformed FK dimensions");
            std::vector<int64_t> dims(n);for(auto& d:dims)if(!(row>>d))throw std::runtime_error("Missing FK dimension");
            auto& values=kind=="INPUT"?v.inputs:kind=="ACTION"?v.outputs:v.boundaries;
            if(!values.emplace(name,dims).second)throw std::runtime_error("Duplicate FK inventory tensor");
        } else {
            auto* names=kind=="REDUCTION"?&v.reductions:kind=="PRODUCER"?&v.producers:kind=="EXTRA"?&v.extras:nullptr;
            if(!names || !names->insert(name).second)throw std::runtime_error("Duplicate/invalid FK inventory role");
        }
        row>>std::ws;if(!row.eof())throw std::runtime_error("Trailing FK inventory data");
    }
    Validate(v);if(recipe!=Recipe(v))throw std::runtime_error("FK recipe/output schema mismatch");if(Serialize(v,hash,file_sha)!=bytes)throw std::runtime_error("Noncanonical FK inventory");return v;
}
inline std::string Read(const std::string& path) {
    std::ifstream f(path,std::ios::binary);if(!f)return {};return {std::istreambuf_iterator<char>(f),{}};
}
class CacheLock {
    int fd_=-1;
public:
    explicit CacheLock(const std::string& path) {
        // flock on Linux permits an exclusive lock through a read-only fd.
        // sudo builders and the unprivileged UI must share this lock without
        // requiring write permission on a file created by the other user.
        fd_=open(path.c_str(),O_RDONLY|O_CREAT,0666);
        if(fd_<0 || flock(fd_,LOCK_EX)!=0){if(fd_>=0)close(fd_);throw std::runtime_error("Cannot lock TRT cache: "+path);}
    }
    ~CacheLock(){if(fd_>=0){flock(fd_,LOCK_UN);close(fd_);}}
    CacheLock(const CacheLock&)=delete;CacheLock& operator=(const CacheLock&)=delete;
};
inline void AtomicWrite(const std::string& path,const std::string& bytes) {
    std::string temp=path+".tmp.XXXXXX";std::vector<char> name(temp.begin(),temp.end());name.push_back(0);
    int fd=mkstemp(name.data());if(fd<0)throw std::runtime_error("Cannot stage TRT cache: "+path);
    bool good=true;size_t done=0;
    while(done<bytes.size()) {const auto n=write(fd,bytes.data()+done,bytes.size()-done);if(n<=0){good=false;break;}done+=size_t(n);}
    // Engines/descriptors may be built by sudo and later read by the UI.
    // Set file readability explicitly; mkstemp and a restrictive umask must
    // not publish a root-only cache. The containing directory is untouched.
    if(good && fchmod(fd,0644)!=0)good=false;
    if(good && fsync(fd)!=0)good=false;if(close(fd)!=0)good=false;
    if(!good || rename(name.data(),path.c_str())!=0){unlink(name.data());throw std::runtime_error("Cannot publish TRT cache: "+path);}
    auto dir=std::filesystem::path(path).parent_path();int dirfd=open((dir.empty()?std::filesystem::path("."):dir).c_str(),O_RDONLY|O_DIRECTORY);
    if(dirfd>=0){fsync(dirfd);close(dirfd);}
}
inline void Strings(std::ostream& s,const std::set<std::string>& names) {
    s<<'[';bool first=true;for(const auto& name:names){if(!first)s<<',';first=false;s<<std::quoted(name);}s<<']';
}
inline std::string InventoryJSON(const Inventory& v,bool bound) {
    std::ostringstream s;std::set<std::string> outputs;for(const auto& item:v.outputs)outputs.insert(item.first);for(const auto& item:v.boundaries)outputs.insert(item.first);
    s<<"{\"compile_recipe\":"<<std::quoted(Recipe(v))<<",\"fk_boundary_count\":178,\"input_names\":[\"obs_dict\"],\"output_names\":";Strings(s,outputs);
    if(HasDiagnostics(v))s<<",\"diagnostics_schema\":\"anchor_feedback_diagnostics_v1\"";
    s<<",\"host_copied_outputs\":[\"action\"";if(HasDiagnostics(v))s<<",\"feedback_reconstructed_near\",\"feedback_selected_near\",\"feedback_error\"";s<<"],\"debug_tensor_count\":"<<(v.diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1?178:0)<<",\"precision\":\"FP32\",\"TF32\":false,\"builder_optimization_level\":"
        <<(HasDiagnostics(v)?anchor::trt::GetDiagnosticDecoderPolicy(v.diagnostic_recipe).builder_optimization_level:0);
    if(v.diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1) { std::set<std::string> debug; for(const auto& item:v.boundaries) debug.insert(item.first); s<<",\"debug_tensor_names\":";Strings(s,debug);s<<",\"debug_emission_enabled\":false"; }
    if(HasCopyBarriers(v)) {
        s<<",\"copy_barrier\":{\"plugin_name\":"<<std::quoted(anchor::copy178::kName)
         <<",\"plugin_version\":"<<std::quoted(anchor::copy178::kVersion)
         <<",\"plugin_namespace\":"<<std::quoted(anchor::copy178::kNamespace)
         <<",\"policy\":"<<std::quoted(anchor::copy178::kPolicy)
         <<",\"implementation_sha256\":"<<std::quoted(v.copy_implementation_sha)
         <<",\"count\":"<<v.copy_routing.routes.size()<<",\"all_original_consumers_rerouted\":true,\"remaining_original_consumers\":0,\"original_layer_count\":"<<v.copy_routing.original_layer_count<<",\"routes\":[";
        bool first_route=true;
        for(const auto& [name,route]:v.copy_routing.routes) {
            if(!first_route)s<<',';first_route=false;
            s<<"{\"boundary\":"<<std::quoted(name)<<",\"raw_tensor\":"<<std::quoted(route.raw_tensor)<<",\"copy_layer\":"<<std::quoted(route.copy_layer)<<",\"original_consumers\":[";
            bool first_consumer=true;
            for(const auto& edge:route.original_consumers) {
                if(!first_consumer)s<<',';first_consumer=false;
                s<<"{\"layer_index\":"<<edge.layer_index<<",\"layer_name\":"<<std::quoted(edge.layer_name)<<",\"input_index\":"<<edge.input_index<<'}';
            }
            s<<"]}";
        }
        s<<"]}";
    }
    if(HasDiagnostics(v)) {
        const auto& p=anchor::trt::GetDiagnosticDecoderPolicy(v.diagnostic_recipe).batch_profile;
        s<<",\"configured_dynamic_batch_profile\":["<<p[0]<<','<<p[1]<<','<<p[2]<<']';
    }
    s<<",\"boundary_tensors\":[";
    bool first=true;size_t total=0;
    for(const auto& item:v.boundaries) {
        if(!first)s<<',';first=false;size_t bytes=4;
        s<<"{\"name\":"<<std::quoted(item.first)<<",\"dtype\":\"FLOAT\",\"shape\":[";
        for(size_t i=0;i<item.second.size();++i){if(i)s<<',';s<<item.second[i];bytes*=size_t(std::max<int64_t>(1,item.second[i]));}
        total+=bytes;s<<"],\"buffer_bytes\":"<<bytes<<",\"address_bound\":"<<(bound?"true":"false")<<'}';
    }
    s<<"],\"total_boundary_bytes\":"<<total<<",\"reduction_output_names\":";Strings(s,v.reductions);
    s<<",\"producer_names\":";Strings(s,v.producers);s<<",\"extra_names\":";Strings(s,v.extras);s<<'}';return s.str();
}
}
