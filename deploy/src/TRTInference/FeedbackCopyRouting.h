// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#pragma once
// The graph rewrite is SDK-independent so its all-consumer invariant is tested
// with a real mutable fake graph on the CPU. The callback alone creates a plugin.
#include <map>
#include <set>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace anchor::copy178 {
inline constexpr char kName[] = "AnchorFeedbackExactD2DCopy";
inline constexpr char kVersion[] = "1";
inline constexpr char kNamespace[] = "anchor_feedback";
inline constexpr char kPolicy[] = "copy178_fp32_linear_d2d_distinct_buffers_supplied_stream_v1";
struct Consumer { int layer_index=0, input_index=0; std::string layer_name; };
struct Route { std::string raw_tensor, copy_layer; std::vector<Consumer> original_consumers; };
struct Routing { int original_layer_count=0; std::map<std::string,Route> routes; };
inline std::string IndexedName(const char* prefix, size_t index) {
    std::ostringstream s;s<<prefix<<std::setw(4)<<std::setfill('0')<<index;return s.str();
}
inline void ValidateRouting(const Routing& routing, const std::set<std::string>& boundaries) {
    if(routing.original_layer_count<=0 || routing.routes.size()!=boundaries.size() || boundaries.empty())
        throw std::runtime_error("Copy-barrier routing inventory has wrong layer/boundary count");
    std::set<std::pair<int,int>> edges;size_t ordinal=0;
    for(const auto& [name,route]:routing.routes) {
        if(!boundaries.contains(name) || route.raw_tensor!=IndexedName("__anchor_copy178_raw_",ordinal) ||
           route.copy_layer!=IndexedName("anchor_copy178_",ordinal) || route.original_consumers.empty())
            throw std::runtime_error("Copy-barrier boundary route is missing or noncanonical");
        std::pair<int,int> previous{-1,-1};
        for(const auto& consumer:route.original_consumers) {
            const std::pair<int,int> edge{consumer.layer_index,consumer.input_index};
            if(consumer.layer_index<0 || consumer.layer_index>=routing.original_layer_count || consumer.input_index<0 ||
               edge<=previous || !edges.insert(edge).second)
                throw std::runtime_error("Copy-barrier original consumer is repeated, unsorted or out of range");
            previous=edge;
        }
        ++ordinal;
    }
}
// Snapshot before inserting any plugin; repeated slots in one layer are distinct
// edges, and adjacent boundaries are independent. No new plugin can enter it.
template<class Network,class Tensor>
Routing CollectRouting(Network& network,const std::map<std::string,Tensor*>& boundaries) {
    Routing routing;routing.original_layer_count=network.getNbLayers();
    std::set<std::string> tensor_names,layer_names,boundary_names;
    for(int i=0;i<network.getNbInputs();++i)tensor_names.insert(network.getInput(i)->getName());
    for(int i=0;i<routing.original_layer_count;++i) {
        auto* layer=network.getLayer(i);layer_names.insert(layer->getName()?layer->getName():"");
        for(int j=0;j<layer->getNbOutputs();++j) {
            auto* t=layer->getOutput(j);if(t && t->getName())tensor_names.insert(t->getName());
        }
    }
    size_t ordinal=0;
    for(const auto& [name,raw]:boundaries) {
        if(!raw || !raw->getName() || name!=raw->getName() || raw->isNetworkInput() || raw->isNetworkOutput())
            throw std::runtime_error("Copy-barrier requires an original internal named boundary");
        Route route;route.raw_tensor=IndexedName("__anchor_copy178_raw_",ordinal);route.copy_layer=IndexedName("anchor_copy178_",ordinal++);
        if(tensor_names.contains(route.raw_tensor) || tensor_names.contains(route.copy_layer) ||
           layer_names.contains(route.copy_layer) || layer_names.contains(route.raw_tensor))
            throw std::runtime_error("Reserved copy-barrier name already exists");
        for(int i=0;i<routing.original_layer_count;++i) {
            auto* layer=network.getLayer(i);
            for(int j=0;j<layer->getNbInputs();++j)if(layer->getInput(j)==raw)
                route.original_consumers.push_back({i,j,layer->getName()?layer->getName():""});
        }
        routing.routes.emplace(name,std::move(route));boundary_names.insert(name);
    }
    ValidateRouting(routing,boundary_names);return routing;
}
// create(raw, layer_name) must append exactly one new layer with a distinct
// output. All original layer-input pointers are then verified, including slots
// that do not consume a boundary. Original public output pointers/names survive.
template<class Network,class Tensor,class Create>
void ApplyRouting(Network& network,const Routing& routing,std::map<std::string,Tensor*>& boundaries,Create create) {
    std::set<std::string> names;for(const auto& [name,raw]:boundaries)names.insert(name);
    ValidateRouting(routing,names);
    if(network.getNbLayers()!=routing.original_layer_count)throw std::runtime_error("Graph changed after copy-barrier snapshot");
    std::map<std::pair<int,int>,Tensor*> original_edges;
    std::vector<std::pair<Tensor*,std::string>> public_outputs;
    for(int i=0;i<network.getNbOutputs();++i) {
        auto* t=network.getOutput(i);public_outputs.emplace_back(t,t->getName());
    }
    for(int i=0;i<routing.original_layer_count;++i)for(int j=0;j<network.getLayer(i)->getNbInputs();++j)
        original_edges[{i,j}]=network.getLayer(i)->getInput(j);
    auto original=boundaries;
    std::map<Tensor*,Tensor*> replacements;
    std::map<Tensor*,int> copy_layer_indexes;
    for(const auto& [name,route]:routing.routes) {
        auto* raw=original.at(name);
        if(!raw->getName() || name!=raw->getName() || raw->isNetworkInput() || raw->isNetworkOutput())
            throw std::runtime_error("Original boundary identity changed before copy insertion");
        raw->setName(route.raw_tensor.c_str());const int index=network.getNbLayers();
        auto* layer=create(raw,route.copy_layer);
        if(!layer || network.getNbLayers()!=index+1 || network.getLayer(index)!=layer ||
           layer->getNbInputs()!=1 || layer->getInput(0)!=raw || layer->getNbOutputs()!=1 ||
           !layer->getName() || route.copy_layer!=layer->getName())
            throw std::runtime_error("Copy-barrier callback did not append one exact copy layer");
        auto* copied=layer->getOutput(0);
        if(!copied || copied==raw || copied->isNetworkInput() || copied->isNetworkOutput())
            throw std::runtime_error("Copy-barrier output aliases its input or an existing public output");
        copied->setName(name.c_str());
        for(const auto& consumer:route.original_consumers) {
            auto* user=network.getLayer(consumer.layer_index);
            if(consumer.layer_name!=(user->getName()?user->getName():"") ||
               consumer.input_index>=user->getNbInputs() || user->getInput(consumer.input_index)!=raw)
                throw std::runtime_error("Original consumer changed before copy-barrier rerouting");
            user->setInput(consumer.input_index,*copied);
        }
        network.markOutput(*copied);boundaries[name]=copied;replacements[raw]=copied;copy_layer_indexes[raw]=index;
    }
    if(network.getNbLayers()!=routing.original_layer_count+int(routing.routes.size()) ||
       network.getNbOutputs()!=int(public_outputs.size()+routing.routes.size()))
        throw std::runtime_error("Copy-barrier graph layer/output count differs");
    for(const auto& [edge,raw]:original_edges) {
        auto* expected=replacements.contains(raw)?replacements.at(raw):raw;
        if(network.getLayer(edge.first)->getInput(edge.second)!=expected)
            throw std::runtime_error("Copy-barrier did not reroute every original consumer exactly");
    }
    for(const auto& [name,raw]:original) {
        int remaining=0;
        for(int i=0;i<network.getNbLayers();++i)for(int j=0;j<network.getLayer(i)->getNbInputs();++j)
            if(network.getLayer(i)->getInput(j)==raw) {
                if(i!=copy_layer_indexes.at(raw) || j!=0)throw std::runtime_error("Original boundary has a consumer bypassing the copy");
                ++remaining;
            }
        if(remaining!=1 || raw->isNetworkOutput() || !boundaries.at(name)->isNetworkOutput() ||
           name!=boundaries.at(name)->getName() || network.isDebugTensor(*raw) || network.isDebugTensor(*boundaries.at(name)))
            throw std::runtime_error("Copy-barrier failed its distinct output/no-debug invariant");
    }
    for(size_t i=0;i<public_outputs.size();++i)
        if(network.getOutput(int(i))!=public_outputs[i].first || public_outputs[i].second!=network.getOutput(int(i))->getName())
            throw std::runtime_error("Copy-barrier changed an original public output identity");
}
} // namespace anchor::copy178
