// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/TRTInference/InferenceEngine.cpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

#include "InferenceEngine.h"
#include "FeedbackCopyBarrierPlugin.h"
#include "Log.h"
#include "picosha2.h"
#include "FeedbackFKBoundaries.h"
#include <filesystem>
#include <limits>

#include <fstream>
#include <array>
#include <bitset>
#include <vector>
#include <map>
#include <set>
#include <iostream>
#include <stdexcept>
#include <cstring>

#include <NvInfer.h>
#include <NvOnnxParser.h>

namespace
{
    constexpr const char* kFeedbackDecoderRecipe =
        anchor::fk::kRecipe;

    class Logger : public nvinfer1::ILogger
    {
    public:
        Logger( bool verbose )
            : m_flags( UINT8_MAX )
        {
            m_flags.set( static_cast<size_t>( Severity::kVERBOSE ), verbose );
        }

        void log( Severity severity, const char* msg ) noexcept override
        {
            if ( !m_flags.test( static_cast<size_t>( severity ) ) )
                return;

            switch ( severity )
            {
                case Severity::kINFO:
                case Severity::kVERBOSE:
                    LOG_INFO( msg );
                break;
                case Severity::kWARNING:
                    LOG_WARNING( msg );
                break;
                case Severity::kERROR:
                case Severity::kINTERNAL_ERROR:
                    LOG_ERROR( msg );
                break;
            }
        }

        void log( cudaError_t error )
        {
            if ( error == cudaError_t::cudaSuccess )
                return;

            LOG_ERROR( "CUDA failed with error [ " + std::to_string( error ) + " : " + cudaGetErrorName( error ) + " ]: " + cudaGetErrorString( error ) );
        }

    private:
        static constexpr uint8_t NB_FLAGS = static_cast<uint8_t>( Severity::kVERBOSE ) + 1;
        std::bitset<NB_FLAGS> m_flags;
    };

    Logger s_logger(false);


    bool FileExists( const std::string& filepath )
    {
        return std::ifstream( filepath.c_str() ).good();
    }

    std::string GetCudaDeviceName( int deviceID )
    {
        int deviceCount = 0;
        cudaGetDeviceCount( &deviceCount );

        if ( deviceID >= deviceCount )
            return std::string();

        cudaDeviceProp prop;
        cudaGetDeviceProperties( &prop, deviceID );
        return std::string( prop.name );
    }

    int SizeOfTensorDataType( nvinfer1::DataType dataType )
    {
        int size = -1;
        switch ( dataType )
        {
            case nvinfer1::DataType::kINT64:
            size = sizeof( uint64_t );
            break;
            
            case nvinfer1::DataType::kINT32:
            case nvinfer1::DataType::kFLOAT:
            size = sizeof( uint32_t );
            break;
            
            case nvinfer1::DataType::kHALF:
            case nvinfer1::DataType::kBF16:
            size = sizeof( uint16_t );
            break;
            
            case nvinfer1::DataType::kFP8:
            case nvinfer1::DataType::kINT8:
            case nvinfer1::DataType::kBOOL:
            case nvinfer1::DataType::kUINT8:
            size = sizeof( uint8_t );
            break;
            
            default:
            break;
        }

        return size;
    }
}

bool FeedbackDecoderHasDiagnostics(const std::string& path) {
    auto builder=std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(s_logger));
    if(!builder)throw std::runtime_error("Cannot inspect feedback decoder builder");
    auto network=std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(
        1U<<static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
    if(!network)throw std::runtime_error("Cannot inspect feedback decoder network");
    auto parser=std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network,s_logger));
    if(!parser || !parser->parseFromFile(path.c_str(),0))throw std::runtime_error("Cannot inspect feedback decoder ONNX");
    return anchor::fk::HasDiagnostics(anchor::fk::Collect(*network));
}

bool ConvertONNXToTRT(
    const Options& options,
    const std::string& onnxModelPath,
    std::string& trtFile,
    const std::string prefix,
    bool forceConvert
)
{
    if (options.motionbricks_planner_fp32 && (options.precision != Precision::FP32 ||
        options.strict_fp32 || options.canonical_feedback_encoder || options.feedback_tensorrt_encoder ||
        options.feedback_decoder_diagnostics || options.feedback_decoder_v2 ||
        options.defaultSizes != std::tuple<int,int,int>{1,1,1} ||
        !options.dynamic_axes_names.empty() || !options.dynamic_axes_sizes.empty() ||
        !options.shape_tensor_sizes.empty() || prefix != "motionbricks_fp32_tf32off_"))
        throw std::invalid_argument("MotionBricks requires its own FP32/TF32off singleton recipe");
    if (options.feedback_tensorrt_encoder && (!options.strict_fp32 ||
        options.precision != Precision::FP32 || options.canonical_feedback_encoder))
        throw std::invalid_argument("Feedback TensorRT encoder requires FP32/TF32off without canonical replacement");
    if(options.feedback_decoder_diagnostics && (!options.strict_fp32 || options.feedback_decoder_v2 ||
        options.canonical_feedback_encoder || options.feedback_tensorrt_encoder || options.precision!=Precision::FP32))
        throw std::invalid_argument("Feedback diagnostic decoder requires a strict FP32 diagnostic recipe");
    const auto& diagnostic_policy=anchor::trt::GetDiagnosticDecoderPolicy(options.feedback_diagnostic_recipe);
    const bool copy178=options.feedback_decoder_diagnostics && options.feedback_diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1;
    if(copy178) anchor::copy178::RegisterPlugin();
    if(options.feedback_decoder_diagnostics && (prefix!=diagnostic_policy.cache_prefix ||
        options.defaultSizes!=diagnostic_policy.BatchSizes() || !options.dynamic_axes_names.empty() ||
        !options.dynamic_axes_sizes.empty() || !options.shape_tensor_sizes.empty()))
        throw std::invalid_argument("Diagnostic decoder cache identity requires the exact recipe prefix and batch profile");
    const char* decoder_recipe=options.feedback_decoder_diagnostics?diagnostic_policy.compile_recipe:kFeedbackDecoderRecipe;
    std::shared_ptr<void> canonical_dependency;
    if (options.canonical_feedback_encoder) {
        if (!options.strict_fp32 || options.precision != Precision::FP32)
            throw std::invalid_argument("Canonical feedback encoder requires strict FP32");
        canonical_dependency = anchor::trt::HoldCanonicalEncoderDependency(options.canonical_encoder_runtime);
        anchor::trt::RegisterCanonicalEncoderPlugin();
    }
    if ( !FileExists( onnxModelPath ) )
    {
        LOG_ERROR( "Cannot find ONNX mode at path: " + onnxModelPath );
        return false;
    }

    // Find a hash string identifying the onnx we're going to convert to 
    // tensorrt, plus the gpu we're going to convert it for:
    std::ifstream file(onnxModelPath, std::ios::binary);
    std::string trtHash = picosha2::hash256_hex_string(
        std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()
    );

    // hash in the cuda device name and precision::
    trtHash = picosha2::hash256_hex_string(trtHash + GetCudaDeviceName( options.deviceID ));
    trtHash = picosha2::hash256_hex_string(trtHash + std::to_string(int(options.precision)));
    // Leave every legacy cache key unchanged; strict feedback models use a distinct key.
    if (options.motionbricks_planner_fp32) {
        trtHash = picosha2::hash256_hex_string(trtHash + "motionbricks_fp32_tf32off_opt0_profile111_v1" +
            std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
            std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD));
    }
    if (options.feedback_tensorrt_encoder) {
        trtHash = picosha2::hash256_hex_string(trtHash + anchor::trt::kTensorRTEncoderPolicy +
            std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
            std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD));
    } else if (options.strict_fp32) {
        if (options.canonical_feedback_encoder) {
            // Preserve the canonical encoder's accepted cache identity.
            trtHash = picosha2::hash256_hex_string(trtHash + "strict_fp32_tf32_off_opt0_fk_reduce_barrier_v1");
        } else {
            // Decoder-only v2: never load the old FK reduction-fusion engine.
            trtHash = picosha2::hash256_hex_string(trtHash + (options.feedback_decoder_v2 ? anchor::fk::kV2Recipe : decoder_recipe) +
                std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
                std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD));
        }
    }
    if(copy178) trtHash=picosha2::hash256_hex_string(trtHash+":copy178:"+anchor::copy178::ImplementationSHA());
    if (options.canonical_feedback_encoder) {
        trtHash = picosha2::hash256_hex_string(trtHash + anchor::trt::kCanonicalEncoderPolicy +
            anchor::trt::CanonicalDependencyKey(options.canonical_encoder_runtime) +
            options.canonical_encoder_runtime.library_version + anchor::trt::CanonicalEncoderBuildIdentity() +
            std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." + std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD));
    }

    // name of the tensorrt we're going to write to (same directory as the ONNX model):
    const auto filenamePos = onnxModelPath.find_last_of( '/' ) + 1;
    const auto onnxDir = onnxModelPath.substr(0, filenamePos);
    trtFile = onnxDir + prefix + onnxModelPath.substr( filenamePos, onnxModelPath.find_last_of( '.' ) - filenamePos );
    trtFile += ".trt";

    const bool fk_outputs = options.strict_fp32 && !options.canonical_feedback_encoder &&
        !options.feedback_tensorrt_encoder && !options.feedback_decoder_v2;
    std::unique_ptr<anchor::fk::CacheLock> cache_lock;
    if(fk_outputs || options.motionbricks_planner_fp32) cache_lock = std::make_unique<anchor::fk::CacheLock>(trtFile+".lock");
    bool cache_matches = false;
    if (!forceConvert && FileExists( trtFile ) )
    {
        std::ifstream file(trtFile, std::ios::binary);
        
        std::string hashInFile;
        hashInFile.resize(trtHash.size());

        file.read(const_cast<char*>(hashInFile.c_str()), trtHash.size());

        std::cerr << "hash value in file " <<  hashInFile << std::endl;
        std::cerr << "hash of onnx/gpu type " << trtHash << std::endl;

        if(hashInFile == trtHash && file.peek()!=std::char_traits<char>::eof())
        {
            if(!fk_outputs) return true;
            cache_matches = true; // v3 always re-derives its inventory from original ONNX.
        }
        LOG_INFO( "TRT file " + trtFile + " is out of date and needs to be regenerated. This could take a while..." );
    }
    else
    {
        LOG_INFO( "TRT file " + trtFile + " not found. This could take a while to generate..." );
    }


    // Create engine builder
    auto builder = std::unique_ptr<nvinfer1::IBuilder>( nvinfer1::createInferBuilder( s_logger ) );
    if ( !builder )
    {
        LOG_ERROR( "Could not create builder." );
        return false;
    }

    // Create network
    const uint32_t explicitBatch = 1U << static_cast<uint32_t>( nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH );
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>( builder->createNetworkV2( explicitBatch ) );
    if ( !network )
    {
        LOG_ERROR( "Could not create network." );
        return false;
    }

    // Create a parser for reading the onnx file.
    auto parser = std::unique_ptr<nvonnxparser::IParser>( nvonnxparser::createParser( *network, s_logger ) );
    if ( !parser )
    {
        LOG_ERROR( "Could not create ONNX parser." );
        return false;
    }

    // Read and parse the ONNX file
    auto parsed = parser->parseFromFile( onnxModelPath.c_str(), 0 );
    if ( !parsed )
    {
        LOG_ERROR( "Unable to parse the ONNX model at: " + onnxModelPath );
        return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    std::unique_ptr<nvinfer1::IPluginV3> canonical_plugin;
#endif
    if (options.canonical_feedback_encoder) {
#if NV_TENSORRT_MAJOR >= 10
        if (network->getNbInputs()!=1 || network->getNbOutputs()!=1 ||
            network->getInput(0)->getDimensions().nbDims!=2 ||
            network->getInput(0)->getDimensions().d[1]!=327 ||
            network->getOutput(0)->getDimensions().nbDims!=2 ||
            network->getOutput(0)->getDimensions().d[1]!=64) {
            LOG_ERROR("Canonical feedback encoder requires original327->64 one-I/O graph");return false;
        }
        // Match the accepted singleton builder recipe without changing the ONNX file.
        auto singleton_input_dims=network->getInput(0)->getDimensions();singleton_input_dims.d[0]=1;
        network->getInput(0)->setDimensions(singleton_input_dims);
        std::array<nvinfer1::ITensor*,11> inputs{};
        nvinfer1::ITensor* old_latent=nullptr;
        std::vector<std::vector<int64_t>> learned_shapes;
        const std::array<int,5> module_indices={0,2,4,6,8};
        for (int i=0;i<5;++i) {
            for (int kind=0;kind<2;++kind) {
                const auto expected="encoder.module." + std::to_string(module_indices[i]) + (kind==0?".weight":".bias");
                nvinfer1::ITensor* found=nullptr;
                for(int j=0;j<network->getNbLayers();++j) {
                    auto* layer=network->getLayer(j);
                    if(layer->getType()==nvinfer1::LayerType::kCONSTANT && layer->getName() && expected==layer->getName()) {
                        if(found || layer->getNbOutputs()!=1)throw std::invalid_argument("Ambiguous original canonical learned constant");
                        found=layer->getOutput(0);
                    }
                }
                if(!found || found->getType()!=nvinfer1::DataType::kFLOAT)
                    throw std::invalid_argument("Missing original FLOAT learned constant:"+expected);
                inputs[1+2*i+kind]=found;
                const auto dims=found->getDimensions();std::vector<int64_t> shape;
                for(int k=0;k<dims.nbDims;++k)shape.push_back(dims.d[k]);
                learned_shapes.push_back(std::move(shape));
            }
        }
        anchor::trt::ValidateCanonicalLearnedShapes(learned_shapes);
        for(int j=0;j<network->getNbLayers();++j) {
            auto* layer=network->getLayer(j);
            for(int k=0;k<layer->getNbOutputs();++k) {
                auto* tensor=layer->getOutput(k);const std::string name=tensor->getName()?tensor->getName():"";
                if(name=="/encoder/Reshape_output_0")inputs[0]=tensor;
                if(name=="/encoder/module/module.8/Gemm_output_0")old_latent=tensor;
            }
        }
        if(!inputs[0] || !old_latent || inputs[0]->getType()!=nvinfer1::DataType::kFLOAT ||
            inputs[0]->getDimensions().nbDims!=2 || inputs[0]->getDimensions().d[1]!=324)
            throw std::invalid_argument("Canonical masked-input/post-bias topology differs");
        auto* creator=dynamic_cast<nvinfer1::IPluginCreatorV3One*>(getPluginRegistry()->getCreator(
            "AnchorFeedbackCanonicalMLP","1","anchor_feedback"));
        if(!creator)throw std::runtime_error("Canonical feedback V3 creator unavailable");
        const auto& runtime=options.canonical_encoder_runtime;
        std::array<nvinfer1::PluginField,3> fields={
            nvinfer1::PluginField{"library_path",runtime.library_path.data(),nvinfer1::PluginFieldType::kCHAR,int(runtime.library_path.size())},
            nvinfer1::PluginField{"library_sha256",runtime.library_sha256.data(),nvinfer1::PluginFieldType::kCHAR,int(runtime.library_sha256.size())},
            nvinfer1::PluginField{"policy_version",anchor::trt::kCanonicalEncoderPolicy,nvinfer1::PluginFieldType::kCHAR,int(std::strlen(anchor::trt::kCanonicalEncoderPolicy))}};
        const nvinfer1::PluginFieldCollection fc{3,fields.data()};
        canonical_plugin.reset(creator->createPlugin("anchor_feedback_canonical_MLP_policy",&fc,nvinfer1::TensorRTPhase::kBUILD));
        if(!canonical_plugin)throw std::runtime_error("Cannot create canonical feedback plugin");
        auto* plugin_layer=network->addPluginV3(inputs.data(),11,nullptr,0,*canonical_plugin);
        if(!plugin_layer)throw std::runtime_error("Cannot attach canonical feedback plugin");
        plugin_layer->setName("anchor_feedback_canonical_MLP_policy");
        auto* latent=plugin_layer->getOutput(0);latent->setName("canonical_MLP_plugin_latent64");
        std::set<std::string> consumers;
        for(int j=0;j<network->getNbLayers();++j) {
            auto* layer=network->getLayer(j);
            for(int k=0;k<layer->getNbInputs();++k)if(layer->getInput(k)==old_latent) {
                const std::string name=layer->getName()?layer->getName():"";
                if(k!=0 || (name!="/encoder/Shape_1" && name!="/encoder/Reshape_1"))
                    throw std::invalid_argument("Unexpected original latent consumer:"+name);
                consumers.insert(name);layer->setInput(k,*latent);
            }
        }
        if(consumers!=std::set<std::string>{"/encoder/Shape_1","/encoder/Reshape_1"})
            throw std::invalid_argument("Canonical latent must replace both original Shape1/Reshape1 consumers");
        const std::set<std::string> expected_barriers={"canonical_MLP_plugin_latent64","/quantizer/Add_output_0",
            "/quantizer/Tanh_output_0","/quantizer/Mul_output_0","/quantizer/Sub_output_0"};
        std::set<std::string> marked;
        for(int j=0;j<network->getNbLayers();++j)for(int k=0;k<network->getLayer(j)->getNbOutputs();++k) {
            auto* tensor=network->getLayer(j)->getOutput(k);
            const std::string name=tensor->getName()?tensor->getName():"";
            if(expected_barriers.count(name)) {
                if(!network->markDebug(*tensor))throw std::runtime_error("Cannot materialize canonical FSQ boundary:"+name);
                marked.insert(name);
            }
        }
        if(marked!=expected_barriers)throw std::invalid_argument("Canonical encoder requires all five exact materialization barriers");
        LOG_INFO("Canonical feedback encoder: original11inputs,2latent consumers,5barriers; learned constants/FSQ unchanged; policy=" +
            std::string(anchor::trt::kCanonicalEncoderPolicy));
#else
        LOG_ERROR("Canonical feedback encoder requires TensorRT10+; legacy models remain supported");return false;
#endif
    }


    anchor::fk::Inventory fk_inventory;
#if NV_TENSORRT_MAJOR >= 10
    std::vector<std::unique_ptr<nvinfer1::IPluginV3>> copy178_plugins;
#endif
    if (fk_outputs) {
#if NV_TENSORRT_MAJOR >= 10
        fk_inventory=anchor::fk::Collect(*network);
        if(options.feedback_decoder_diagnostics) fk_inventory.diagnostic_recipe=options.feedback_diagnostic_recipe;
        if(anchor::fk::HasDiagnostics(fk_inventory)!=options.feedback_decoder_diagnostics)
            throw std::runtime_error("Feedback decoder recipe/output schema mismatch");
        std::map<std::string,nvinfer1::ITensor*> copy178_boundaries;
        if(copy178) {
            for(const auto& item:fk_inventory.boundaries)copy178_boundaries[item.first]=fk_inventory.tensors.at(item.first);
            fk_inventory.copy_routing=anchor::copy178::CollectRouting(*network,copy178_boundaries);
            fk_inventory.copy_implementation_sha=anchor::copy178::ImplementationSHA();
        }
        const auto expected_inventory=anchor::fk::Serialize(fk_inventory,trtHash,picosha2::hash256_hex_string(anchor::fk::Read(trtFile)));
        if(cache_matches && anchor::fk::Read(trtFile+".fk_inventory") == expected_inventory) return true;
        if(copy178) {
            anchor::copy178::ApplyRouting(*network,fk_inventory.copy_routing,copy178_boundaries,
                [&](nvinfer1::ITensor* raw,const std::string& name) {
                    copy178_plugins.emplace_back(anchor::copy178::MakePlugin());
                    if(!copy178_plugins.back())throw std::runtime_error("Cannot create exact copy178 plugin");
                    auto* layer=network->addPluginV3(&raw,1,nullptr,0,*copy178_plugins.back());
                    if(layer)layer->setName(name.c_str());return layer;
                });
            for(const auto& [name,tensor]:copy178_boundaries) {
                if(tensor->getType()!=nvinfer1::DataType::kFLOAT || !anchor::fk::ShapeMatches(tensor->getDimensions(),fk_inventory.boundaries.at(name)))
                    throw std::runtime_error("Copy178 changed an original boundary dtype/shape");
                fk_inventory.tensors[name]=tensor;
            }
            LOG_INFO("Feedback copy178: all original consumers rerouted through distinct same-stream D2D copies; plugin="+fk_inventory.copy_implementation_sha);
        } else {
            for(const auto& item:fk_inventory.boundaries) {
                auto* tensor=fk_inventory.tensors.at(item.first);
                network->markOutput(*tensor);
                const bool debug_boundary=options.feedback_decoder_diagnostics && options.feedback_diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1;
                if(debug_boundary && !network->markDebug(*tensor)) throw std::runtime_error("Cannot mark v6 exact FK debug boundary: "+item.first);
                if(!tensor->isNetworkOutput() || network->isDebugTensor(*tensor)!=debug_boundary)
                    throw std::runtime_error("Cannot preserve feedback FK output boundary: "+item.first);
            }
        }
        if(network->getNbOutputs()!=int(178+fk_inventory.outputs.size())) throw std::runtime_error("Feedback requires all 178 FK plus exact public outputs");
        LOG_INFO("Feedback v3: preserving 88 reductions + 88 producers + 3 extras = 178 unique output boundaries");
#else
        throw std::runtime_error("Feedback v3 requires TensorRT 10+; legacy models are unaffected");
#endif
    }
    if (options.strict_fp32 && !options.feedback_tensorrt_encoder &&
        !options.canonical_feedback_encoder && options.feedback_decoder_v2) {
        LOG_INFO("Feedback network layers=" + std::to_string(network->getNbLayers()) +
                 " inputs=" + std::to_string(network->getNbInputs()) +
                 " outputs=" + std::to_string(network->getNbOutputs()));
        std::set<std::string> barriers;
        auto mark_barrier = [&](nvinfer1::ITensor* tensor) {
            if (!tensor || tensor->isNetworkInput() || tensor->isNetworkOutput()) return true;
            const std::string name=tensor->getName() ? tensor->getName() : "";
            if (name.empty()) {LOG_ERROR("Unnamed feedback FK fusion barrier tensor");return false;}
            if (!barriers.insert(name).second) return true;
#if NV_TENSORRT_MAJOR >= 10
            // Materialize internal values without adding public outputs.
            // Runtime debug emission remains disabled for these engines.
            if (!network->markDebug(*tensor)) {
                LOG_ERROR("Cannot mark feedback FK fusion barrier: " + name);return false;
            }
            return true;
#else
            LOG_ERROR("Feedback FK fusion barriers require TensorRT10+; legacy models are unaffected");
            return false;
#endif
        };
        // Keep all 88 accepted reduction-output boundaries.
        for (int32_t layer_idx=0; layer_idx<network->getNbLayers(); ++layer_idx) {
            auto* layer=network->getLayer(layer_idx);
            const std::string layer_name=layer->getName() ? layer->getName() : "";
            if (layer->getType()!=nvinfer1::LayerType::kREDUCE ||
                layer_name.find("/proprio_fk/")==std::string::npos) continue;
            for (int32_t output_idx=0; output_idx<layer->getNbOutputs(); ++output_idx)
                if (!mark_barrier(layer->getOutput(output_idx))) return false;
        }
        const auto reduce_output_count=barriers.size();
        std::set<std::string> producer_barriers;
        const std::set<std::string> extra_boundaries={
            "/proprio_fk/Add_4_output_0", "/proprio_fk/Unsqueeze_5_output_0",
            "/proprio_fk/Mul_6_output_0"};
        std::set<std::string> found_extra_boundaries;
        // Orin/TensorRT10.3 also needs each reduction's producer materialized.
        // This is the exact 178-boundary recipe accepted with test113 52k.
        for (int32_t layer_idx=0; layer_idx<network->getNbLayers(); ++layer_idx) {
            auto* layer=network->getLayer(layer_idx);
            const std::string layer_name=layer->getName() ? layer->getName() : "";
            if (layer->getType()==nvinfer1::LayerType::kREDUCE &&
                layer_name.find("/proprio_fk/")!=std::string::npos) {
                auto* tensor=layer->getInput(0);
                if (tensor && !tensor->isNetworkInput() && !tensor->isNetworkOutput()) {
                    const std::string name=tensor->getName() ? tensor->getName() : "";
                    if (name.empty()) {LOG_ERROR("Unnamed feedback FK producer boundary");return false;}
                    producer_barriers.insert(name);
                    if (!mark_barrier(tensor)) return false;
                }
            }
            for (int32_t output_idx=0; output_idx<layer->getNbOutputs(); ++output_idx) {
                auto* tensor=layer->getOutput(output_idx);
                const std::string name=tensor && tensor->getName() ? tensor->getName() : "";
                if (extra_boundaries.count(name)) {
                    found_extra_boundaries.insert(name);
                    if (!mark_barrier(tensor)) return false;
                }
            }
        }
        LOG_INFO("Feedback FK reduce output barriers=" + std::to_string(reduce_output_count) +
                 " producer barriers=" + std::to_string(producer_barriers.size()) +
                 " extra named boundaries=" + std::to_string(found_extra_boundaries.size()) +
                 " total fusion barriers=" + std::to_string(barriers.size()));
        for (const auto& name:barriers) LOG_INFO("Feedback barrier tensor=" + name);
        // Mul_6 is already one of the 88 producers; Add_4 and Unsqueeze_5 add two.
        // Refuse unsupported FK topology rather than silently loading a bad engine.
        if (network->getNbInputs()==1 &&
            network->getInput(0)->getDimensions().nbDims==2 &&
            network->getInput(0)->getDimensions().d[1]==1319 &&
            (reduce_output_count!=88 || producer_barriers.size()!=88 ||
             found_extra_boundaries!=extra_boundaries || barriers.size()!=178)) {
            LOG_ERROR("Feedback decoder requires88 reduce outputs,88 producers and178 total FK barriers");return false;
        }
    }

    // Ensure that all the inputs have the same batch size
    const int32_t inputCount = network->getNbInputs();
    if ( inputCount < 1 )
    {
        LOG_ERROR( "Model has no inputs." );
        return false;
    }

    // Set dynamic axis info for inputs:
    auto profile = builder->createOptimizationProfile();
    for ( int32_t i = 0; i < inputCount; ++i )
    {
        auto t = network->getInput( i );
        const auto name = t->getName();
        auto dims = t->getDimensions();

        bool hasDynamicAxes = false;
        auto dimsMin = dims;
        auto dimsOpt = dims;
        auto dimsMax = dims;

        for ( int32_t n = 0; n < dims.nbDims; ++n )
        {
            if ( dims.d[n] == -1 )
            {
                auto axis_sizes = options.canonical_feedback_encoder ? std::tuple<int,int,int>{1,1,1} : options.defaultSizes;
                if (!options.canonical_feedback_encoder && options.dynamic_axes_names.contains(t->getName()))
                {
                    auto& dynamic_axis_names = options.dynamic_axes_names.at(t->getName());
                    if (!dynamic_axis_names.contains(n))
                    {
                        LOG_ERROR("Tensor " + std::string(t->getName()) + " has a dynamic axes, but its name isn't specified in options.input_dynamic_axes");
                        return false;
                    }

                    auto axis_name = dynamic_axis_names.at(n);
                    if (!options.dynamic_axes_sizes.contains(axis_name))
                    {
                        LOG_ERROR("Named axis " + axis_name + " has no entry in options.dynamic_axes_sizes");
                        return false;
                    }
                    axis_sizes = options.dynamic_axes_sizes.at(axis_name);
                }

                hasDynamicAxes = true;
                dimsMin.d[n] = std::get<0>( axis_sizes );
                dimsOpt.d[n] = std::get<1>( axis_sizes );
                dimsMax.d[n] = std::get<2>( axis_sizes );
            }
        }
        profile->setDimensions( name, nvinfer1::OptProfileSelector::kMIN, dimsMin );
        profile->setDimensions( name, nvinfer1::OptProfileSelector::kOPT, dimsOpt );
        profile->setDimensions( name, nvinfer1::OptProfileSelector::kMAX, dimsMax );

        if ( t->isShapeTensor() )
        {
            if ( !options.shape_tensor_sizes.contains( name ) )
            {
                LOG_ERROR( "Tensor " + std::string( name ) + " controls the shape of an internal tensor and needs an entry in options.shape_tensor_sizes" );
                return false;
            }
            auto &sizes = options.shape_tensor_sizes.at( name );

            profile->setShapeValues( name, nvinfer1::OptProfileSelector::kMIN, std::get<0>( sizes ).data(), std::get<0>( sizes ).size());
            profile->setShapeValues( name, nvinfer1::OptProfileSelector::kOPT, std::get<1>( sizes ).data(), std::get<1>( sizes ).size() );
            profile->setShapeValues( name, nvinfer1::OptProfileSelector::kMAX, std::get<2>( sizes ).data(), std::get<2>( sizes ).size() );
        }
    }

    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>( builder->createBuilderConfig() );
    if ( !config )
    {
        LOG_ERROR( "Could not create builder config." );
        return false;
    }
    config->addOptimizationProfile( profile );
    if(options.canonical_feedback_encoder) {
#if NV_TENSORRT_MAJOR >= 10
        config->clearFlag(nvinfer1::BuilderFlag::kFP16);
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,size_t(4)<<30);
        config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
#endif
    }

    if (options.motionbricks_planner_fp32) {
        config->clearFlag(nvinfer1::BuilderFlag::kTF32);
        config->setBuilderOptimizationLevel(0);
        LOG_INFO("MotionBricks builder recipe=fp32_tf32off_opt0_profile111_v1");
    }
    if (options.strict_fp32) {
        if (options.precision != Precision::FP32) {
            LOG_ERROR("strict_fp32 cannot be combined with FP16");
            return false;
        }
        config->clearFlag(nvinfer1::BuilderFlag::kTF32);
#if NV_TENSORRT_MAJOR > 8 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR >= 6)
        if (!options.feedback_tensorrt_encoder) {
            // Only the versioned diagnostic v5 policy opts into level1. All
            // action-only/v2/canonical paths retain their accepted opt0 recipe.
            config->setBuilderOptimizationLevel(options.feedback_decoder_diagnostics ?
                diagnostic_policy.builder_optimization_level : 0);
        }
        LOG_INFO(std::string("Feedback builder recipe=") +
            (options.feedback_tensorrt_encoder ? anchor::trt::kTensorRTEncoderPolicy :
                (options.canonical_feedback_encoder ? "strict_fp32_tf32_off_opt0_fk_reduce_barrier_v1" : (options.feedback_decoder_v2 ? anchor::fk::kV2Recipe : decoder_recipe))) +
            " actual optimization level=" + std::to_string(config->getBuilderOptimizationLevel()));
#else
        LOG_ERROR("Feedback strict FP32 requires TensorRT8.6+ builder optimization control");
        return false;
#endif
    }

    if(copy178) {
        config->clearFlag(nvinfer1::BuilderFlag::kFP16);
        config->setMaxAuxStreams(0);
        config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
    }

    // Set the precision level
    if ( options.precision == Precision::FP16 )
    {
        // Ensure the GPU supports FP16 inference
        if ( !builder->platformHasFastFp16() )
        {
            LOG_ERROR( "GPU does not support FP16 precision." );
            return false;
        }
        config->setFlag( nvinfer1::BuilderFlag::kFP16 );
    }

    // CUDA stream used for profiling by the builder.
    cudaStream_t stream=nullptr;
    anchor::fk::CheckCUDA(copy178?cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking):cudaStreamCreate(&stream),"TensorRT profiling stream");
    config->setProfileStream( stream );

    // Build the engine
    // If this call fails, it is suggested to increase the logger verbosity to kVERBOSE and try rebuilding the engine.
    // Doing so will provide you with more information on why exactly it is failing.
    auto serializedNetwork = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork( *network, *config ));
    if ( !serializedNetwork )
    {
        s_logger.log( cudaStreamDestroy( stream ) );

        LOG_ERROR( "Failed to build the engine!" );
        return false;
    }

    // Write the engine to disk
    std::string cache_bytes = trtHash;
    cache_bytes.append(static_cast<const char*>(serializedNetwork->data()),serializedNetwork->size());
    anchor::fk::CheckCUDA(cudaStreamDestroy(stream),"TensorRT profiling stream cleanup");
    stream=nullptr;
    anchor::fk::AtomicWrite(trtFile,cache_bytes);
    if(fk_outputs) {
        anchor::fk::AtomicWrite(trtFile+".fk_inventory",anchor::fk::Serialize(fk_inventory,trtHash,picosha2::hash256_hex_string(cache_bytes)));
        anchor::fk::AtomicWrite(trtFile+".build_boundaries.json",anchor::fk::InventoryJSON(fk_inventory,false));
    }
    return true;
}

class TRTInferenceEngine::Impl
{
public:
    
    ~Impl()
    {
        Destroy();
    }

    bool Initialize( const std::string& trtPath, int deviceIndex, const Options::AxisNames& axisNames, bool disableDebugTensors )
    {
        Destroy();
        const auto basename=std::filesystem::path(trtPath).filename().string();
        anchor::trt::DiagnosticDecoderRecipe diagnostic_recipe=anchor::trt::DiagnosticDecoderRecipe::kV4Opt0;
        const bool diagnostic_cache=anchor::trt::DiagnosticRecipeFromCacheBasename(basename,diagnostic_recipe);
        m_fk_outputs=basename.rfind(anchor::fk::kCachePrefix,0)==0 || diagnostic_cache;
        m_fk_path=trtPath;
        // Conversion and loading are separate lock scopes: callers cannot see
        // half of the atomic cache/descriptor publication pair. No recursive
        // lock is held across ConvertONNXToTRT -> Initialize or recovery.
        std::unique_ptr<anchor::fk::CacheLock> cache_lock;
        if(m_fk_outputs) cache_lock=std::make_unique<anchor::fk::CacheLock>(trtPath+".lock");

        // Read the serialized model from disk
        std::ifstream file( trtPath, std::ios::binary | std::ios::ate );
        std::streamsize size = file.tellg();
        if (size <= 64)
        {
            LOG_ERROR("Unable to read engine file!");
            return false;
        }

        file.seekg( 0, std::ios::beg );
        std::vector<char> buffer( size );
        if ( !file.read( buffer.data(), size ) )
        {
            LOG_ERROR( "Unable to read engine file!" );
            return false;
        }

        // V7 must validate its source-bound descriptor and register the creator
        // before deserialization; a direct .trt load cannot bypass this identity.
        if(diagnostic_cache && diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV7Copy178Profile111Opt1) {
            const auto copy_inventory=anchor::fk::Deserialize(anchor::fk::Read(trtPath+".fk_inventory"),
                std::string(buffer.begin(),buffer.begin()+64),picosha2::hash256_hex_string(buffer.begin(),buffer.end()));
            if(copy_inventory.diagnostic_recipe!=diagnostic_recipe ||
               copy_inventory.copy_implementation_sha!=anchor::copy178::ImplementationSHA())
                throw std::runtime_error("Copy178 serialized plugin implementation SHA mismatch");
            anchor::copy178::RegisterPlugin();
        }
        // Create runtime to deserialize the engine file.
        m_runtime = std::unique_ptr<nvinfer1::IRuntime>( nvinfer1::createInferRuntime( s_logger ) );
        if ( !m_runtime )
        {
            LOG_ERROR( "Unable to create a runtime inference model." );
            return false;
        }

        // Set the device index
        if ( cudaSetDevice( deviceIndex ) != cudaError_t::cudaSuccess )
        {
            int gpuCount;
            cudaGetDeviceCount( &gpuCount );
            LOG_ERROR( "Unable to set GPU device index to " + std::to_string( deviceIndex ) + ". Current device has " + std::to_string( gpuCount ) + " CUDA - capable GPU(s)." );
            return false;
        }

        // Create an engine, a representation of the optimized model.
        // skip the first 64 bytes when deserializing the engine file as they just contain a hash:
        m_engine = std::unique_ptr<nvinfer1::ICudaEngine>( m_runtime->deserializeCudaEngine( buffer.data() + 64, buffer.size() - 64 ) );
        if ( !m_engine )
        {
            LOG_ERROR("Unable to create engine.");
            return false;
        }

        // The execution context contains all of the state associated with a particular invocation
        m_context = std::unique_ptr<nvinfer1::IExecutionContext>( m_engine->createExecutionContext() );
        if ( !m_context )
        {
            LOG_ERROR("Unable to create execution context.");
            return false;
        }


        if (m_fk_outputs) {
#if NV_TENSORRT_MAJOR >= 10
            m_fk_inventory=anchor::fk::Deserialize(anchor::fk::Read(trtPath+".fk_inventory"),std::string(buffer.begin(),buffer.begin()+64),picosha2::hash256_hex_string(buffer.begin(),buffer.end()));
            if(diagnostic_cache!=anchor::fk::HasDiagnostics(m_fk_inventory) ||
               (diagnostic_cache && diagnostic_recipe!=m_fk_inventory.diagnostic_recipe))
                throw std::runtime_error("Feedback cache recipe/schema mismatch");
            if(diagnostic_cache) {
                const std::array<std::vector<int64_t>,3> actual={
                    anchor::fk::Shape(m_engine->getProfileShape("obs_dict",0,nvinfer1::OptProfileSelector::kMIN)),
                    anchor::fk::Shape(m_engine->getProfileShape("obs_dict",0,nvinfer1::OptProfileSelector::kOPT)),
                    anchor::fk::Shape(m_engine->getProfileShape("obs_dict",0,nvinfer1::OptProfileSelector::kMAX))};
                anchor::trt::ValidateDiagnosticProfile(diagnostic_recipe,m_engine->getNbOptimizationProfiles(),
                    anchor::fk::Shape(m_engine->getTensorShape("obs_dict")),actual);
            }
            if(!disableDebugTensors || m_engine->getNbIOTensors()!=int(179+m_fk_inventory.outputs.size()))
                throw std::runtime_error("Feedback requires one input + 178 FK + exact public outputs");
            std::set<std::string> seen;
            auto expected=m_fk_inventory.boundaries;
            expected.insert(m_fk_inventory.inputs.begin(),m_fk_inventory.inputs.end());
            expected.insert(m_fk_inventory.outputs.begin(),m_fk_inventory.outputs.end());
            for(int i=0;i<m_engine->getNbIOTensors();++i) {
                const std::string name=m_engine->getIOTensorName(i);
                if(!seen.insert(name).second || !expected.contains(name) ||
                   m_engine->getTensorDataType(name.c_str())!=nvinfer1::DataType::kFLOAT ||
                   m_engine->isDebugTensor(name.c_str())!=(m_fk_inventory.diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1 && m_fk_inventory.boundaries.contains(name)) ||
                   !anchor::fk::ShapeMatches(m_engine->getTensorShape(name.c_str()),expected.at(name)))
                    throw std::runtime_error("Feedback v3 engine boundary name/type/shape mismatch: "+name);
                const auto required=name=="obs_dict"?nvinfer1::TensorIOMode::kINPUT:nvinfer1::TensorIOMode::kOUTPUT;
                if(m_engine->getTensorIOMode(name.c_str())!=required)
                    throw std::runtime_error("Feedback v3 engine tensor mode mismatch: "+name);
            }
            if(seen.size()!=expected.size())throw std::runtime_error("Feedback v3 missing boundary tensor");
            if(m_fk_inventory.diagnostic_recipe==anchor::trt::DiagnosticDecoderRecipe::kV6Debug178Profile111Opt1) {
                if(!m_context->setAllTensorsDebugState(false)) throw std::runtime_error("Cannot disable v6 debug emission");
                for(const auto& item:m_fk_inventory.boundaries) if(m_context->getDebugState(item.first.c_str())) throw std::runtime_error("v6 debug emission remained enabled");
            }
#else
            throw std::runtime_error("Feedback v3 requires TensorRT 10+");
#endif
        }

        if (disableDebugTensors && !m_fk_outputs) {
#if NV_TENSORRT_MAJOR >= 10
            if (!m_context->setAllTensorsDebugState(false)) {
                LOG_ERROR("Cannot disable feedback fusion-barrier debug emission");return false;
            }
#endif
            int inputs=0,outputs=0;
            for (int i=0;i<m_engine->getNbIOTensors();++i) {
                const auto mode=m_engine->getTensorIOMode(m_engine->getIOTensorName(i));
                if(mode==nvinfer1::TensorIOMode::kINPUT)++inputs;
                if(mode==nvinfer1::TensorIOMode::kOUTPUT)++outputs;
            }
            if (inputs!=1 || outputs!=1) {
                LOG_ERROR("Feedback fusion barriers must preserve one public input/output");return false;
            }
            LOG_INFO("Feedback runtime tensor debug emission disabled; public inputs1/outputs1");
        }

        if (disableDebugTensors) {
            // Bind debug evidence to the exact bytes just read and deserialized.
            m_provenance = {trtPath, picosha2::hash256_hex_string(buffer.begin(),buffer.end()),
                picosha2::hash256_hex_string(buffer.begin()+64,buffer.end()),std::string(buffer.begin(),buffer.begin()+64)};
            LOG_INFO("Feedback loaded engine="+m_provenance.path+" file_sha="+m_provenance.file_sha256+
                " payload_sha="+m_provenance.payload_sha256);
        }
        m_axis_names = axisNames;

        const uint32_t tensorCount = m_engine->getNbIOTensors();
        for (int32_t i = 0; i < tensorCount; ++i)
        {
            const auto tensorName = m_engine->getIOTensorName(i);
            const auto tensorIOMode = m_engine->getTensorIOMode(tensorName);
            m_dataTypeSizes[tensorName] = SizeOfTensorDataType(m_engine->getTensorDataType(tensorName));
        }
        
        return true;
    }


    std::string GetOptimizationProfilesJSON() const
    {
        if(!m_engine)throw std::runtime_error("Cannot inspect profiles of an uninitialized engine");
        std::ostringstream s;
        const int count=m_engine->getNbOptimizationProfiles();
        s<<"{\"schema\":\"anchor_actual_engine_optimization_profiles_v1\",\"profile_count\":"<<count<<",\"inputs\":[";
        bool first=true;
        for(int i=0;i<m_engine->getNbIOTensors();++i) {
            const char* name=m_engine->getIOTensorName(i);
            if(m_engine->getTensorIOMode(name)!=nvinfer1::TensorIOMode::kINPUT)continue;
            if(!first)s<<',';first=false;
            s<<"{\"name\":"<<std::quoted(name)<<",\"profiles\":[";
            for(int p=0;p<count;++p) {
                if(p)s<<',';
                s<<"{\"index\":"<<p;
                const std::array<nvinfer1::OptProfileSelector,3> selectors={nvinfer1::OptProfileSelector::kMIN,nvinfer1::OptProfileSelector::kOPT,nvinfer1::OptProfileSelector::kMAX};
                const std::array<const char*,3> keys={"min","opt","max"};
                for(size_t j=0;j<selectors.size();++j) {
                    const auto dims=m_engine->getProfileShape(name,p,selectors[j]);
                    if(dims.nbDims<0)throw std::runtime_error("Cannot read actual TensorRT input profile");
                    s<<','<<std::quoted(keys[j])<<":[";
                    for(int d=0;d<dims.nbDims;++d) {if(d)s<<',';s<<dims.d[d];}
                    s<<']';
                }
                s<<'}';
            }
            s<<"]}";
        }
        s<<"]}";return s.str();
    }

    bool InitInputs(const AxisSizes& axisSizes)
    {
        if(!m_engine || !m_context)return false;
        DestroyBuffers();

        const uint32_t tensorCount = m_engine->getNbIOTensors();
        for (int32_t i = 0; i < tensorCount; ++i)
        {
            const auto tensorName = m_engine->getIOTensorName(i);
            const auto tensorIOMode = m_engine->getTensorIOMode(tensorName);
            auto tensorShape = m_engine->getTensorShape(tensorName);
            const auto tensorDataType = m_engine->getTensorDataType(tensorName);

            for (int32_t n = 0; n < tensorShape.nbDims; ++n)
            {
                if (tensorShape.d[n] == -1)
                {
                    int64_t batchSize = 1;
                    if (m_axis_names.contains(tensorName))
                    {

                        auto& dynamic_axis_names = m_axis_names.at(tensorName);
                        if (!dynamic_axis_names.contains(n))
                        {
                            LOG_ERROR("Tensor " + std::string(tensorName) + " has a dynamic axes, but its name isn't specified in axisNames");
                            return false;
                        }

                        auto axis_name = dynamic_axis_names.at(n);
                        if (!axisSizes.contains(axis_name))
                        {
                            LOG_ERROR("Named axis " + axis_name + " has no entry in axisSizes");
                            return false;
                        }

                        batchSize = axisSizes.at(axis_name);
                    }
                    else if (axisSizes.size() > 0)
                    {
                        batchSize = axisSizes.begin()->second;
                    }

                    tensorShape.d[n] = batchSize;
                    if (tensorIOMode == nvinfer1::TensorIOMode::kINPUT)
                    {
                        auto batchMin = m_engine->getProfileShape(tensorName, 0, nvinfer1::OptProfileSelector::kMIN).d[n];
                        auto batchMax = m_engine->getProfileShape(tensorName, 0, nvinfer1::OptProfileSelector::kMAX).d[n];
                        if (batchSize < batchMin || batchSize > batchMax)
                        {
                            LOG_ERROR("Batch size " + std::to_string(batchSize) + " is outside of possible range [ " + std::to_string(batchMin) + ", " + std::to_string(batchMax) + "].");
                            return false;
                        }
                    }
                }
            }

            m_tensorShapes[tensorName] = tensorShape;
            static const std::string dataTypeStr[] = { "FLOAT", "HALF", "INT8", "INT32", "BOOL", "UINT8", "FP8", "BF16", "INT64" };
            static const std::string ioTypeStr[] = { "NONE", "INPUT", "OUTPUT" };
            std::string tensorInfo = ioTypeStr[int(tensorIOMode)] + " Tensor: " + std::string(tensorName) + " [";
            size_t elementCount = 1;
            for (int32_t d = 0; d < tensorShape.nbDims; ++d)
            {
                if (d != 0)
                    tensorInfo += ", ";

                tensorInfo += std::to_string(tensorShape.d[d]);

                if (tensorShape.d[d]<=0 || elementCount > INT64_MAX / tensorShape.d[d])
                {
                    LOG_ERROR("Tensor too large: element count overflow");
                    return false;
                }
                elementCount *= tensorShape.d[d];
            }
            tensorInfo += "]. " + std::to_string(elementCount) + " elements of type " + dataTypeStr[int(tensorDataType)];
            LOG_INFO(tensorInfo);

            const auto sizeOfTensorData = SizeOfTensorDataType(tensorDataType);
            if (sizeOfTensorData == -1)
            {
                LOG_ERROR("Unknown tensor data type " + std::to_string((int)tensorDataType) + ".");
                return false;
            }

            void* cudaBuffer;
            if(elementCount>std::numeric_limits<size_t>::max()/size_t(sizeOfTensorData))return false;
            size_t size = elementCount * sizeOfTensorData;
            auto err = cudaMalloc(&cudaBuffer, size);
            s_logger.log(err);
            if (err != cudaSuccess)
            {
                LOG_ERROR("Failed to allocate CUDA memory");
                return false;
            }

            if(cudaMemset(cudaBuffer,0,size)!=cudaSuccess){cudaFree(cudaBuffer);return false;}

            if (!m_context->setTensorAddress(tensorName, cudaBuffer)) {
                LOG_ERROR("Cannot bind CUDA tensor address");cudaFree(cudaBuffer);return false;
            }
            if (tensorIOMode == nvinfer1::TensorIOMode::kINPUT)
            {
                m_inputBuffers[tensorName] = cudaBuffer;
            }
            else
            {
                m_outputBuffers[tensorName] = cudaBuffer;
            }
        }

        // Set input tensor shapes to specified batch size
        for (int i = 0; i < tensorCount; ++i)
        {
            const auto tensorName = m_engine->getIOTensorName(i);
            if (m_engine->getTensorIOMode(tensorName) != nvinfer1::TensorIOMode::kINPUT)
                continue;

            auto tensorShape = m_tensorShapes[tensorName];

            if (!m_context->setInputShape(tensorName, tensorShape)) return false;
        }

        if(m_fk_outputs) {
            if(m_inputBuffers.size()!=1 || m_outputBuffers.size()!=178+m_fk_inventory.outputs.size())
                throw std::runtime_error("Feedback v3 incomplete runtime output allocation");
            m_fk_runtime_inventory=m_fk_inventory;
            auto validate=[&](const auto& names,const auto& buffers) {
                for(const auto& item:names) {
                    const auto& name=item.first;
                    const auto shape=m_context->getTensorShape(name.c_str());
                    if(!buffers.contains(name) || !buffers.at(name) ||
                       m_context->getTensorAddress(name.c_str())!=buffers.at(name) ||
                       !anchor::fk::ShapeMatches(shape,item.second))
                        throw std::runtime_error("Feedback v3 runtime tensor address/shape mismatch: "+name);
                    for(int i=0;i<shape.nbDims;++i)if(shape.d[i]<=0)
                        throw std::runtime_error("Feedback v3 unresolved runtime dimension: "+name);
                    auto actual=anchor::fk::Shape(shape);
                    if(m_fk_runtime_inventory.boundaries.contains(name))m_fk_runtime_inventory.boundaries[name]=actual;
                    else if(m_fk_runtime_inventory.inputs.contains(name))m_fk_runtime_inventory.inputs[name]=actual;
                    else m_fk_runtime_inventory.outputs[name]=actual;
                }
            };
            validate(m_fk_inventory.inputs,m_inputBuffers);
            auto outputs=m_fk_inventory.boundaries;
            outputs.insert(m_fk_inventory.outputs.begin(),m_fk_inventory.outputs.end());
            validate(outputs,m_outputBuffers);
            m_boundary_inventory_json=anchor::fk::InventoryJSON(m_fk_runtime_inventory,true);
        }

        return true;
    }

    void DestroyBuffers()
    {
        for (auto& kv : m_inputBuffers)
        {
            s_logger.log(cudaFree(kv.second));
        }
        for (auto& kv : m_outputBuffers)
        {
            s_logger.log(cudaFree(kv.second));
        }

        m_inputBuffers.clear();
        m_outputBuffers.clear();
        m_tensorShapes.clear();
    }

    void Destroy()
    {
        DestroyBuffers();

        m_context.reset();
        m_engine.reset();
        m_runtime.reset();
        m_provenance = {};
        m_dataTypeSizes.clear();
        m_fk_inventory={};m_fk_runtime_inventory={};m_boundary_inventory_json.clear();
        m_fk_outputs=false;m_fk_path.clear();
    }

    bool ValidateTensorSize(const std::string& name, size_t byteCount) const
    {
        if (m_tensorShapes.empty())
        {
            LOG_ERROR("ValidateTensorSize: InitInputs has not been called.");
            return false;
        }

        if (!m_tensorShapes.contains(name))
        {
            LOG_ERROR("ValidateTensorSize: Tensor " + name + " not found.");
            return false;
        }

        size_t elementCount = 1;
        const auto& tensorShape = m_tensorShapes.at(name);
        for (int32_t d = 0; d < tensorShape.nbDims; ++d)
            elementCount *= tensorShape.d[d];

        const size_t expectedByteCount = elementCount * m_dataTypeSizes.at(name);
        if (expectedByteCount != byteCount)
        {
            LOG_ERROR(
                "Invalid data size for tensor [" + name + "] containing " + std::to_string(elementCount) + " elements. Expected " +
                std::to_string(expectedByteCount) + " bytes, got " + std::to_string(byteCount) + " bytes instead.");
            return false;
        }

        return true;
    }

    std::vector<std::string> GetInputBufferNames() const
    {
        std::vector<std::string> names;
        names.reserve(m_inputBuffers.size());

        for (const auto& pair : m_inputBuffers) 
        {
            names.push_back(pair.first);
        }
        return names;
    }

    std::vector<std::string> GetOutputBufferNames() const
    {
        std::vector<std::string> names;
        names.reserve(m_outputBuffers.size());

        for (const auto& pair : m_outputBuffers)
        {
            names.push_back(pair.first);
        }
        return names;
    }

    void SetInputData(const std::string& name, const void* data, size_t byteCount)
    {
        if(!m_inputBuffers.contains(name) || !data || !ValidateTensorSize(name, byteCount))
        {
            throw std::runtime_error("SetInputData invalid tensor/size: "+name);
        }
        anchor::fk::CheckCUDA(cudaMemcpy(m_inputBuffers.at(name), data, byteCount, cudaMemcpyHostToDevice),"input H2D");
    }

    void SetInputDataAsync(const std::string& name, const void* data, size_t byteCount, cudaStream_t stream)
    {
        if(!m_inputBuffers.contains(name) || !data || !ValidateTensorSize(name, byteCount))
        {
            throw std::runtime_error("SetInputDataAsync invalid tensor/size: "+name);
        }
        anchor::fk::CheckCUDA(cudaMemcpyAsync(m_inputBuffers.at(name), data, byteCount, cudaMemcpyHostToDevice, stream),"input async H2D");
    }

    void GetOutputData(const std::string& name, void* data, size_t byteCount)
    {
        if (m_fk_outputs && !anchor::fk::HostCopyAllowed(m_fk_inventory,name)) throw std::runtime_error("Feedback FK boundaries stay on GPU; only original action/diagnostic outputs may be copied to host");
        if(!m_outputBuffers.contains(name) || !data || !ValidateTensorSize(name, byteCount))
        {
            throw std::runtime_error("GetOutputData invalid tensor/size: "+name);
        }
        anchor::fk::CheckCUDA(cudaMemcpy(data, m_outputBuffers.at(name), byteCount, cudaMemcpyDeviceToHost),"output D2H");
    }

    void GetOutputDataAsync(const std::string& name, void* data, size_t byteCount, cudaStream_t stream)
    {
        if (m_fk_outputs && !anchor::fk::HostCopyAllowed(m_fk_inventory,name)) throw std::runtime_error("Feedback FK boundaries stay on GPU; only original action/diagnostic outputs may be copied to host");
        if(!m_outputBuffers.contains(name) || !data || !ValidateTensorSize(name, byteCount))
        {
            throw std::runtime_error("GetOutputDataAsync invalid tensor/size: "+name);
        }
        anchor::fk::CheckCUDA(cudaMemcpyAsync(data, m_outputBuffers.at(name), byteCount, cudaMemcpyDeviceToHost, stream),"output async D2H");
    }

    bool Enqueue( cudaStream_t stream )
    {
        if (m_tensorShapes.empty())
        {
            LOG_ERROR("Enqueue: InitInputs has not been called.");
            return false;
        }

        if (!m_context->allInputDimensionsSpecified())
        {
            LOG_ERROR("Inference engine inputs aren't defined.");
            return false;
        }

        if(!m_context->enqueueV3(stream))
        {
            LOG_ERROR("Enqueue: Failed to enqueue.");
            return false;
        }
        return true;
    }

    bool GetTensorShape(std::string name, std::vector<int64_t>& shape) const
    {
        if (m_tensorShapes.empty())
        {
            LOG_ERROR("ValidateTensorSize: InitInputs has not been called.");
            return false;
        }

        if (!m_tensorShapes.contains(name))
        {
            LOG_ERROR("ValidateTensorSize: Tensor " + name + " not found.");
            return false;
        }

        const auto& tensorShape = m_tensorShapes.at(name);
        shape.clear();
        for (int dim=0; dim < tensorShape.nbDims; ++dim)
        {
            shape.push_back(tensorShape.d[dim]);
        }
        return true;
    }

    nvinfer1::DataType GetTensorDataType(std::string name) const
    {
        auto tensorDataType = m_engine->getTensorDataType(name.c_str());
        return tensorDataType;
    }

    std::unique_ptr<nvinfer1::IExecutionContext> m_context = nullptr;
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine = nullptr;
    std::unique_ptr<nvinfer1::IRuntime> m_runtime = nullptr;

    std::map<std::string, nvinfer1::Dims> m_tensorShapes;

    std::map<std::string, void*> m_inputBuffers;
    std::map<std::string, void*> m_outputBuffers;

    std::map<std::string, int> m_dataTypeSizes;

    Options::AxisNames m_axis_names;
    EngineProvenance m_provenance;
    bool m_fk_outputs=false;
    std::string m_fk_path;
    anchor::fk::Inventory m_fk_inventory, m_fk_runtime_inventory;
    std::string m_boundary_inventory_json;

};

TRTInferenceEngine::TRTInferenceEngine() : m_impl( new Impl )
{
}

TRTInferenceEngine::~TRTInferenceEngine()
{
}

bool TRTInferenceEngine::Initialize(const std::string& trtPath, int deviceIndex, const Options::AxisNames& axisNames, bool disableDebugTensors)
{
    return m_impl->Initialize(trtPath, deviceIndex, axisNames, disableDebugTensors);
}

bool TRTInferenceEngine::InitInputs(const AxisSizes& axisSizes)
{
    return m_impl->InitInputs(axisSizes);
}

void TRTInferenceEngine::Destroy()
{
    m_impl->Destroy();
}

std::vector<std::string> TRTInferenceEngine::GetInputTensorNames() const
{
    return m_impl->GetInputBufferNames();
}

std::vector<std::string> TRTInferenceEngine::GetOutputTensorNames() const
{
    return m_impl->GetOutputBufferNames();
}

void TRTInferenceEngine::SetInputData(const std::string& name, const void* data, size_t byteCount)
{
    m_impl->SetInputData(name, data, byteCount);
}

void TRTInferenceEngine::GetOutputData(const std::string& name, void* data, size_t byteCount)
{
    m_impl->GetOutputData( name, data, byteCount);
}

void TRTInferenceEngine::SetInputDataAsync(const std::string& name, const void* data, size_t byteCount, cudaStream_t stream)
{
    m_impl->SetInputDataAsync(name, data, byteCount, stream);
}

void TRTInferenceEngine::GetOutputDataAsync(const std::string& name, void* data, size_t byteCount, cudaStream_t stream)
{
    m_impl->GetOutputDataAsync(name, data, byteCount, stream);
}

bool TRTInferenceEngine::Enqueue(cudaStream_t stream)
{
    return m_impl->Enqueue(stream);
}

bool TRTInferenceEngine::GetTensorShape(std::string name, std::vector<int64_t>& shape) const
{
    return m_impl->GetTensorShape(name, shape);
}

DataType TRTInferenceEngine::GetTensorDataType(std::string name) const
{
    auto dataType = m_impl->GetTensorDataType(name);
    switch (dataType)
    {
        case nvinfer1::DataType::kFLOAT:
        return DataType::FLOAT;
        case nvinfer1::DataType::kHALF:
        return DataType::HALF;
        case nvinfer1::DataType::kINT8:
        return DataType::INT8;
        case nvinfer1::DataType::kINT32:
        return DataType::INT32;
        case nvinfer1::DataType::kBOOL:
        return DataType::BOOL;
        case nvinfer1::DataType::kUINT8:
        return DataType::UINT8;
        case nvinfer1::DataType::kINT64:
        return DataType::INT64;
        default:
        LOG_ERROR("ValidateTensorSize: Tensor " + name + " not found.");
        return DataType::UNKNOWN;
    }
}
const EngineProvenance& TRTInferenceEngine::GetProvenance() const { return m_impl->m_provenance; }

std::string TRTInferenceEngine::GetBoundaryInventoryJSON() const { return m_impl->m_boundary_inventory_json; }

std::string TRTInferenceEngine::GetOptimizationProfilesJSON() const { return m_impl->GetOptimizationProfilesJSON(); }
