// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
#include "FeedbackCopyBarrierPlugin.h"
#include <cuda_runtime_api.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>

#ifndef ANCHOR_COPY178_IMPLEMENTATION_SHA
#error CMake must bind the copy plugin and all-consumer routing source identity.
#endif

namespace anchor::copy178 {
#if NV_TENSORRT_MAJOR >= 10
namespace {
using namespace nvinfer1;
constexpr char kSHA[] = ANCHOR_COPY178_IMPLEMENTATION_SHA;

bool Valid(const PluginTensorDesc* input, int ni, const PluginTensorDesc* output, int no,
           bool dynamic = false) noexcept {
    if (!input || !output || ni != 1 || no != 1 || input[0].type != DataType::kFLOAT ||
        output[0].type != DataType::kFLOAT || input[0].format != TensorFormat::kLINEAR ||
        output[0].format != TensorFormat::kLINEAR || input[0].dims.nbDims <= 0 ||
        input[0].dims.nbDims != output[0].dims.nbDims) return false;
    for (int i = 0; i < input[0].dims.nbDims; ++i) {
        const auto a = input[0].dims.d[i], b = output[0].dims.d[i];
        if (a != b || (a <= 0 && !(dynamic && a == -1))) return false;
    }
    return true;
}

class ExactCopy final : public IPluginV3, public IPluginV3OneCore,
                        public IPluginV3OneBuild, public IPluginV3OneRuntime {
    std::array<PluginField, 2> fields_{};
    PluginFieldCollection collection_{};
    void Fields() noexcept {
        fields_ = {PluginField{"implementation_sha256", kSHA, PluginFieldType::kCHAR, int(sizeof(kSHA)-1)},
                   PluginField{"policy", kPolicy, PluginFieldType::kCHAR, int(sizeof(kPolicy)-1)}};
        collection_ = {int(fields_.size()), fields_.data()};
    }
public:
    ExactCopy() { Fields(); }
    // No CUDA resources, allocation, synchronization, or mutable device state.
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        if (type == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { try { return new ExactCopy; } catch (...) { return nullptr; } }
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int no, const DataType* in, int ni) const noexcept override {
        if (!out || !in || ni != 1 || no != 1 || in[0] != DataType::kFLOAT) return -1;
        out[0] = DataType::kFLOAT; return 0;
    }
    int32_t getOutputShapes(const DimsExprs* in, int ni, const DimsExprs*, int ns,
                           DimsExprs* out, int no, IExprBuilder&) noexcept override {
        if (!in || !out || ni != 1 || no != 1 || ns != 0 || in[0].nbDims <= 0) return -1;
        out[0] = in[0]; return 0;
    }
    bool supportsFormatCombination(int pos, const DynamicPluginTensorDesc* io, int ni, int no) noexcept override {
        return io && ni == 1 && no == 1 && pos >= 0 && pos < 2 &&
               io[pos].desc.type == DataType::kFLOAT && io[pos].desc.format == TensorFormat::kLINEAR;
    }
    int32_t configurePlugin(const DynamicPluginTensorDesc* in, int ni,
                            const DynamicPluginTensorDesc* out, int no) noexcept override {
        return in && out && Valid(&in[0].desc, ni, &out[0].desc, no, true) ? 0 : -1;
    }
    size_t getWorkspaceSize(const DynamicPluginTensorDesc*, int,
                            const DynamicPluginTensorDesc*, int) const noexcept override { return 0; }
    int32_t onShapeChange(const PluginTensorDesc* in, int ni,
                          const PluginTensorDesc* out, int no) noexcept override {
        return Valid(in, ni, out, no) ? 0 : -1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override { Fields(); return &collection_; }
    const char* getMetadataString() noexcept override { return kPolicy; }
    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc* out,
                     const void* const* inputs, void* const* outputs, void*, cudaStream_t stream) noexcept override {
        // Do not substitute the legacy/per-thread default stream, alias input/output,
        // allocate, synchronize, or return a successful no-op. This is a real D2D copy.
        if (!Valid(in, 1, out, 1) || !inputs || !outputs || !inputs[0] || !outputs[0] ||
            !stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread) return -1;
        size_t bytes = sizeof(float);
        for (int i = 0; i < in[0].dims.nbDims; ++i) {
            const size_t dim = size_t(in[0].dims.d[i]);
            if (bytes > std::numeric_limits<size_t>::max() / dim) return -1;
            bytes *= dim;
        }
        const auto src = reinterpret_cast<uintptr_t>(inputs[0]);
        const auto dst = reinterpret_cast<uintptr_t>(outputs[0]);
        if (src > std::numeric_limits<uintptr_t>::max() - bytes ||
            dst > std::numeric_limits<uintptr_t>::max() - bytes ||
            (src < dst + bytes && dst < src + bytes)) return -1;
        return cudaMemcpyAsync(outputs[0], inputs[0], bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess ? 0 : -1;
    }
};

class Creator final : public IPluginCreatorV3One {
    std::array<PluginField, 2> names_{PluginField{"implementation_sha256", nullptr, PluginFieldType::kCHAR, 0},
                                      PluginField{"policy", nullptr, PluginFieldType::kCHAR, 0}};
    PluginFieldCollection fields_{int(names_.size()), names_.data()};
public:
    const char* getPluginName() const noexcept override { return kName; }
    const char* getPluginVersion() const noexcept override { return kVersion; }
    const char* getPluginNamespace() const noexcept override { return kNamespace; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &fields_; }
    IPluginV3* createPlugin(const char*, const PluginFieldCollection* fc, TensorRTPhase) noexcept override {
        try {
            if (!fc || fc->nbFields != 2 || !fc->fields) return nullptr;
            bool sha = false, policy = false;
            for (int i = 0; i < fc->nbFields; ++i) {
                const auto& f = fc->fields[i];
                if (!f.name || !f.data || f.type != PluginFieldType::kCHAR || f.length <= 0) return nullptr;
                const std::string value(static_cast<const char*>(f.data), size_t(f.length));
                if (!std::strcmp(f.name, "implementation_sha256") && !sha && value == kSHA) sha = true;
                else if (!std::strcmp(f.name, "policy") && !policy && value == kPolicy) policy = true;
                else return nullptr;
            }
            return sha && policy ? new ExactCopy : nullptr;
        } catch (...) { return nullptr; }
    }
};
Creator creator;
}

void RegisterPlugin() {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    auto* existing = getPluginRegistry()->getCreator(kName, kVersion, kNamespace);
    if (existing && existing != &creator) throw std::runtime_error("Conflicting copy-barrier plugin creator");
    if (!existing && !getPluginRegistry()->registerCreator(creator, kNamespace))
        throw std::runtime_error("Cannot register copy-barrier plugin creator");
}
IPluginV3* MakePlugin() { return new ExactCopy; }
const char* ImplementationSHA() { return kSHA; }
void CheckCreatorRejectsInvalidIdentity() {
    ExactCopy plugin;
    const auto* valid = plugin.getFieldsToSerialize();
    std::unique_ptr<IPluginV3> restored(creator.createPlugin("test", valid, TensorRTPhase::kRUNTIME));
    if (!restored) throw std::runtime_error("Plugin serialization round-trip rejected");
    auto fields = std::array<PluginField, 2>{valid->fields[0], valid->fields[1]};
    const std::string wrong_sha(64, '0');
    fields[0].data = wrong_sha.data(); fields[0].length = int(wrong_sha.size());
    const PluginFieldCollection bad{2, fields.data()};
    std::unique_ptr<IPluginV3> rejected(creator.createPlugin("test", &bad, TensorRTPhase::kRUNTIME));
    if (rejected) throw std::runtime_error("Plugin accepted a mismatched implementation SHA");
}
#else
void RegisterPlugin() { throw std::runtime_error("Copy178 requires TensorRT 10+"); }
const char* ImplementationSHA() { return ANCHOR_COPY178_IMPLEMENTATION_SHA; }
void CheckCreatorRejectsInvalidIdentity() { throw std::runtime_error("Copy178 requires TensorRT 10+"); }
#endif
}
