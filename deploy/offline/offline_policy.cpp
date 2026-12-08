// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Simulation-only JSONL adapter. Uses production FK, sparse observation, state
// history and motor parameters. No DDS publisher or robot device is constructed.
#include <span>
#include <memory>
#include <iostream>
#include <array>
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include "observation_config.hpp"
#include "feedback_model_contract.hpp"
#include "fk.hpp"
#include "sparse_observation.hpp"
#include "sparse_timing.hpp"
#include "deployment_control.hpp"
#include "state_logger.hpp"
#include "math_utils.hpp"
#include "policy_parameters.hpp"
#include "../src/TRTInference/picosha2.h"
#include "../src/FeedbackDecoderRecipeCLI.h"
#ifdef ANCHOR_OFFLINE_TRT
#include "encoder.hpp"
#include "control_policy.hpp"
#include "runtime_version.hpp"
#endif
using json = nlohmann::json;

template<class T> void finite(const T& values) {
    for (const auto x : values) if (!std::isfinite(x))
        throw std::runtime_error("nonfinite input/output");
}
template<std::size_t N> std::array<double,N> array(const json& j, const char* key) {
    const auto& v=j.at(key);
    if (!v.is_array() || v.size()!=N) throw std::runtime_error(std::string(key)+": invalid size");
    auto result=v.get<std::array<double,N>>(); finite(result); return result;
}
void unit_quat(const std::array<double,4>& q) {
    double norm=0; for(auto x:q)norm+=x*x;
    if(std::abs(norm-1.)>1e-3) throw std::runtime_error("quaternion must be normalized wxyz");
}
FullObservationConfig check_config(const std::string& path, const std::string& fk_path) {
    const auto c=ObservationConfigParser::ParseFullConfig(path);
    const bool feedback=c.deployment_contract==anchor::feedback::kContract;
    if(!c.deployment_contract.empty() && !feedback)throw std::runtime_error("Unsupported deployment contract");
    if(feedback || !c.reference_fk_model.empty()) {
        std::ifstream file(fk_path,std::ios::binary);
        if(!file || c.reference_fk_model_sha256.size()!=64 ||
           picosha2::hash256_hex_string(std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>())!=c.reference_fk_model_sha256)
            throw std::runtime_error("FK model SHA256 does not match observation config");
    }
    std::vector<std::string> observations, encoder_observations;
    for(const auto& item:c.observations)if(item.enabled)observations.push_back(item.name);
    for(const auto& item:c.encoder.encoder_observations)if(item.enabled)encoder_observations.push_back(item.name);
    if(feedback) {
        anchor::feedback::ValidateObservationLayout(observations,encoder_observations,c.encoder.dimension,c.deployment_contract);
    } else {
        anchor::feedback::ValidateLegacyObservationLayout(observations,encoder_observations,c.encoder.dimension);
    }
    if(c.encoder.dimension!=64 || c.encoder.use_fp16 || c.encoder.encoder_modes.size()!=1 ||
       c.encoder.encoder_modes[0].mode_id!=0 || c.encoder.encoder_modes[0].required_observations!=encoder_observations)
        throw std::runtime_error("Expected FP32 sparse encoder mode0 and token64");
    return c;
}
#ifndef ANCHOR_OFFLINE_TRT
class Engine {
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"anchor_offline"};
    Ort::Session session_{nullptr};
    std::string output_;
    std::int64_t input_dim_;
    std::map<std::string,std::int64_t> outputs_;
public:
    json last_outputs;
    Engine(const char* path, const char* output, int input_dim, int output_dim, bool diagnostics=false)
        :output_(output),input_dim_(input_dim),outputs_{{output,output_dim}} {
        if(diagnostics)outputs_.insert({{"feedback_reconstructed_near",180},{"feedback_selected_near",180},{"feedback_error",144}});
        Ort::SessionOptions options; options.SetIntraOpNumThreads(1); options.SetInterOpNumThreads(1);
        session_=Ort::Session(env_,path,options);
        Ort::AllocatorWithDefaultOptions allocator;
        if(session_.GetInputCount()!=1 || session_.GetOutputCount()!=outputs_.size() ||
           std::string(session_.GetInputNameAllocated(0,allocator).get())!="obs_dict")
            throw std::runtime_error("unexpected ONNX input/output names or count");
        auto input_type=session_.GetInputTypeInfo(0);auto input_tensor=input_type.GetTensorTypeAndShapeInfo();
        if(input_tensor.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
           !anchor::feedback::HasBatchOneTensorShape(input_tensor.GetShape(),input_dim_))
            throw std::runtime_error("unexpected ONNX input ABI");
        std::set<std::string> seen;
        for(std::size_t i=0;i<session_.GetOutputCount();++i) {
            auto name=session_.GetOutputNameAllocated(i,allocator);const std::string key=name.get();
            auto type=session_.GetOutputTypeInfo(i);auto tensor=type.GetTensorTypeAndShapeInfo();
            if(!outputs_.contains(key) || !seen.insert(key).second ||
               tensor.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
               !anchor::feedback::HasBatchOneTensorShape(tensor.GetShape(),outputs_.at(key)))
                throw std::runtime_error("unexpected ONNX output ABI");
        }
    }
    std::vector<float> run(std::vector<float>& input) {
        if(input.size()!=static_cast<std::size_t>(input_dim_))throw std::runtime_error("input size mismatch");
        finite(input);
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::array<std::int64_t,2> shape={1,input_dim_};
        auto value=Ort::Value::CreateTensor<float>(memory,input.data(),input.size(),shape.data(),2);
        const char* in="obs_dict";std::vector<const char*> names;
        for(const auto& [name,width]:outputs_)names.push_back(name.c_str());
        auto values=session_.Run(Ort::RunOptions{nullptr},&in,&value,1,names.data(),names.size());
        last_outputs=json::object();
        for(std::size_t i=0;i<names.size();++i) {
            const auto width=outputs_.at(names[i]);
            if(values[i].GetTensorTypeAndShapeInfo().GetElementCount()!=static_cast<std::size_t>(width))
                throw std::runtime_error("output size mismatch");
            const auto* data=values[i].GetTensorData<float>();std::vector<float> output(data,data+width);
            finite(output);last_outputs[names[i]]=output;
        }
        return last_outputs.at(output_).get<std::vector<float>>();
    }
};
#endif
// Keep the optional validation flag out of the legacy positional ABI.
bool ParseRequireCudaGraphArgument(int& argc, char** argv) {
    bool required=false;
    int destination=1;
    for(int i=1;i<argc;++i) {
        if(std::string(argv[i])=="--require-cuda-graph") {
            if(required)throw std::runtime_error("Duplicate --require-cuda-graph");
            required=true;
        } else argv[destination++]=argv[i];
    }
    argc=destination;argv[argc]=nullptr;
    return required;
}
int main(int argc,char** argv) {
    // Reserve stdout for JSONL even when reused production code logs to cout.
    std::ostream protocol(std::cout.rdbuf());std::cout.rdbuf(std::cerr.rdbuf());
    try {
        if(argc==2 && std::string(argv[1])=="--runtime-versions") {
            json versions={{"onnxruntime",OrtGetApiBase()->GetVersionString()}};
#ifdef ANCHOR_OFFLINE_TRT
            versions["tensorrt_runtime_version"]=ValidateTensorRTRuntime();
            versions["tensorrt_compile_version"]=NV_TENSORRT_VERSION;
#endif
            protocol<<versions.dump()<<std::endl;
            return std::string(OrtGetApiBase()->GetVersionString())=="1.16.3"?0:1;
        }
        const bool require_cuda_graph=ParseRequireCudaGraphArgument(argc,argv);
        const auto recipe_argument=anchor::trt::ParseDecoderRecipeArgument(argc,argv);
#ifndef ANCHOR_OFFLINE_TRT
        if(require_cuda_graph)throw std::runtime_error("--require-cuda-graph requires TensorRT offline binary");
        if(recipe_argument.explicit_selection)throw std::runtime_error("--feedback-decoder-recipe requires TensorRT offline binary");
#endif
        const bool numeric=argc>1 && std::string(argv[1])=="--numeric";
        if(numeric){++argv;--argc;}
        if(argc!=6 && argc!=7)throw std::runtime_error("usage: anchor_offline_policy [--numeric] encoder.onnx decoder.onnx fk.xml bound-observation.yaml global|relocate [reference|reconstructed] [--feedback-decoder-recipe NAME] [--require-cuda-graph]");
        if(std::string(OrtGetApiBase()->GetVersionString())!="1.16.3")
            throw std::runtime_error("C++ ONNX Runtime must be 1.16.3");
        const auto observation_config=check_config(argv[4],argv[3]);
        const bool feedback=observation_config.deployment_contract==anchor::feedback::kContract;
        const auto source=anchor::feedback::ResolveErrorSource(observation_config.deployment_contract,
            observation_config.error_source,argc==7?argv[6]:"");
        const std::size_t decoder_width=feedback?1319:994;
        double clip_value=20.;bool feedback_diagnostics=false;
        if(feedback) {
            if(observation_config.deployment_manifest.empty())throw std::runtime_error("Bind the prefix YAML with scripts/bind_feedback_runtime.py first");
            auto contract_path=std::filesystem::path(observation_config.deployment_manifest);
            if(contract_path.is_relative())contract_path=std::filesystem::path(argv[4]).parent_path()/contract_path;
            std::string decoder_sha,encoder_sha,checkpoint_sha;
            clip_value=ValidateFeedbackModelContract(argv[2],argv[1],contract_path.string(),
                observation_config.deployment_contract,decoder_sha,encoder_sha,checkpoint_sha);
            std::ifstream contract_file(contract_path);feedback_diagnostics=json::parse(contract_file).contains("feedback_diagnostics");
        }
        if(recipe_argument.explicit_selection && !feedback_diagnostics)
            throw std::runtime_error("Explicit feedback decoder recipe requires diagnostic feedback model");
        if(require_cuda_graph && !feedback_diagnostics)
            throw std::runtime_error("--require-cuda-graph requires diagnostic feedback model");
        const std::string frame=argv[5];
        if(frame!="global" && frame!="relocate")throw std::runtime_error("invalid reference frame");
        RobotFK fk(argv[3]);
        if(fk.NumJoints()!=30)throw std::runtime_error("FK model must have exactly 30 bodies");
        SparseRobotLinkIndices links{};
        std::array<std::string,5> names={"pelvis","left_wrist_yaw_link","right_wrist_yaw_link","left_ankle_roll_link","right_ankle_roll_link"};
        for(std::size_t i=0;i<5;++i)if((links[i]=fk.FindNodeIndex(names[i]))<0)throw std::runtime_error("missing FK node");
#ifdef ANCHOR_OFFLINE_TRT
        const int trt_runtime=ValidateTensorRTRuntime();
        EncoderEngine encoder;PolicyEngine decoder;
        if(feedback && observation_config.feedback_encoder_backend!="tensorrt")
            throw std::runtime_error("Offline harness requires the accepted tensorrt encoder backend");
        if(!encoder.Initialize(argv[1],false,feedback,{},anchor::trt::FeedbackEncoderBackend::kTensorRT) ||
           !decoder.Initialize(argv[2],false,feedback,false,recipe_argument.recipe))throw std::runtime_error("TensorRT initialization failed");
        if(encoder.GetInputDimension()!=327 || encoder.GetTokenDimension()!=64 || decoder.GetInputDimension()!=decoder_width)throw std::runtime_error("TRT ABI mismatch");
        const char* backend="tensorrt";
#else
        Engine encoder(argv[1],"encoded_tokens",327,64), decoder(argv[2],"action",decoder_width,29,feedback_diagnostics);
        const char* backend="onnxruntime_cpu";
#endif
        std::uint64_t graph_encoder_replays=0, graph_decoder_replays=0;
        auto graph_state=[&]() -> json {
#ifdef ANCHOR_OFFLINE_TRT
            return {{"required",require_cuda_graph},
                {"encoder",{{"status",encoder.GetGraphStatus()},{"nodes",encoder.GetGraphNodeCount()},
                            {"reason",encoder.GetGraphFallbackReason()}}},
                {"decoder",{{"status",decoder.GetGraphStatus()},{"nodes",decoder.GetGraphNodeCount()},
                            {"reason",decoder.GetGraphFallbackReason()}}}};
#else
            return nullptr;
#endif
        };
        auto require_graph_ready=[&]() {
#ifdef ANCHOR_OFFLINE_TRT
            if(require_cuda_graph && (encoder.GetGraphStatus()!="ready" || !encoder.GetGraphNodeCount() ||
                decoder.GetGraphStatus()!="ready" || !decoder.GetGraphNodeCount() ||
                !encoder.GetGraphFallbackReason().empty() || !decoder.GetGraphFallbackReason().empty()))
                throw std::runtime_error("Required CUDA Graph is not ready: "+graph_state().dump());
#endif
        };
#ifdef ANCHOR_OFFLINE_TRT
        if(require_cuda_graph) {
            // Ordinary warmup initializes deferred TensorRT resources. These scratch
            // inputs are overwritten by every request and never enter policy history.
            std::fill(encoder.GetInputBuffer().begin(),encoder.GetInputBuffer().end(),0.f);
            if(!encoder.Encode())throw std::runtime_error("Required Graph encoder warmup failed");
            finite(encoder.GetTokenBuffer());
            std::fill(decoder.GetInputBuffer().begin(),decoder.GetInputBuffer().end(),0.f);
            std::copy(encoder.GetTokenBuffer().begin(),encoder.GetTokenBuffer().end(),decoder.GetInputBuffer().begin());
            decoder.GetInputBuffer().back()=anchor::feedback::SourceBit(source);
            if(!decoder.Infer())throw std::runtime_error("Required Graph decoder warmup failed");
            finite(decoder.GetActionBuffer());
            if(!encoder.CaptureGraph() || !decoder.CaptureGraph())
                throw std::runtime_error("Required CUDA Graph capture failed: "+graph_state().dump());
            require_graph_ready();
        }
#endif
        auto write_response=[&](json result) {
            if(require_cuda_graph){require_graph_ready();result["cuda_graph"]=graph_state();}
            protocol<<result.dump()<<std::endl;
        };
        auto encode=[&](std::vector<float>& input) {
            if(input.size()!=327)throw std::runtime_error("encoder input must have 327 values");finite(input);
#ifdef ANCHOR_OFFLINE_TRT
            require_graph_ready();
            std::copy(input.begin(),input.end(),encoder.GetInputBuffer().begin());
            if(!encoder.Encode())throw std::runtime_error("TRT encoder failed");
            require_graph_ready();
            if(require_cuda_graph)++graph_encoder_replays;
            std::vector<float> result(encoder.GetTokenBuffer().begin(),encoder.GetTokenBuffer().end());finite(result);return result;
#else
            return encoder.run(input);
#endif
        };
        auto decode=[&](std::vector<float>& input) {
            if(input.size()!=decoder_width)throw std::runtime_error("decoder input width mismatch");finite(input);
            if(feedback && input.back()!=0.f && input.back()!=1.f)throw std::runtime_error("source must be exactly 0 or 1");
#ifdef ANCHOR_OFFLINE_TRT
            require_graph_ready();
            std::copy(input.begin(),input.end(),decoder.GetInputBuffer().begin());
            if(!decoder.Infer())throw std::runtime_error("TRT decoder failed");
            require_graph_ready();
            if(require_cuda_graph)++graph_decoder_replays;
            std::vector<float> action(decoder.GetActionBuffer().begin(),decoder.GetActionBuffer().end());finite(action);
            json result={{"action",action}};
            if(feedback_diagnostics){const auto& d=decoder.GetFeedbackDiagnostics();
                if(!d.valid)throw std::runtime_error("missing same-inference diagnostics");
                finite(d.reconstructed_near);finite(d.selected_near);finite(d.error);
                result["feedback_reconstructed_near"]=d.reconstructed_near;
                result["feedback_selected_near"]=d.selected_near;result["feedback_error"]=d.error;}
            return result;
#else
            decoder.run(input);return decoder.last_outputs;
#endif
        };
        json metadata={ {"schema","anchor_offline_policy_v1"},{"backend",backend},{"onnxruntime",OrtGetApiBase()->GetVersionString()},
          {"default_angles",default_angles},{"kp",kps},{"kd",kds},{"action_scale",g1_action_scale},
          {"mujoco_to_isaaclab",mujoco_to_isaaclab},{"isaaclab_to_mujoco",isaaclab_to_mujoco}};
#ifdef ANCHOR_OFFLINE_TRT
        metadata["tensorrt_compile_version"]=NV_TENSORRT_VERSION;
        metadata["tensorrt_runtime_version"]=trt_runtime;
        if(feedback_diagnostics) {
            metadata["decoder_recipe"]=anchor::trt::GetDiagnosticDecoderPolicy(recipe_argument.recipe).selector;
            metadata["decoder_compile_recipe"]=decoder.GetCompileRecipe();
            const auto& engine=decoder.GetEngineProvenance();
            metadata["decoder_engine"]={{"path",engine.path},{"sha256",engine.file_sha256},
                {"payload_sha256",engine.payload_sha256},{"header",engine.hash_header}};
        }
#endif
        metadata["deployment_contract"]=observation_config.deployment_contract;
        metadata["decoder_width"]=decoder_width;metadata["error_source"]=anchor::feedback::ErrorSourceName(source);
        metadata["feedback_diagnostics"]=feedback_diagnostics;
        metadata["standing_reference"]="production_sparse_startup_hold";
        metadata["managed_lifecycle_supported"]=true;
        if(require_cuda_graph){require_graph_ready();metadata["cuda_graph"]=graph_state();}
        protocol<<metadata.dump()<<std::endl;
        std::unique_ptr<StateLogger> logger;
        std::array<double,29> previous{};
        SparseObservationV1Config config;
        config.reference_frame=frame=="global"?SparseReferenceFrame::kGlobal:SparseReferenceFrame::kRelocate;
        std::array<double,4> heading{};
        SparseStartupHold standing_hold;
        bool was_standing=false;
        anchor::DeploymentControl lifecycle;
        anchor::ControlPhase lifecycle_phase=anchor::ControlPhase::Init;
        SparseSourceTimeout lifecycle_source_timeout;
        SparseHumanWindow lifecycle_source;
        std::uint64_t lifecycle_ticks=0, successful_policy_ticks=0;
        bool lifecycle_enabled=false, lifecycle_selected=false, stream_was_enabled=false;
        std::uint64_t tick=0;
        std::string line;
        while(std::getline(std::cin,line)) {
            if(line.size()>65536)throw std::runtime_error("request exceeds 64 KiB");
            const auto request=json::parse(line);
            if(numeric) {
                auto encoder_input=request.at("encoder_input").get<std::vector<float>>();
                auto decoder_input=request.at("decoder_input").get<std::vector<float>>();
                finite(decoder_input);
                auto token=encode(encoder_input);
                if(decoder_input.size()!=decoder_width)throw std::runtime_error("numeric decoder input width mismatch");
                if(request.at("use_encoded_token").get<bool>())std::copy(token.begin(),token.end(),decoder_input.begin());
                auto result=decode(decoder_input);result["token"]=token;result["tick"]=tick++;
                auto clipped=result.at("action").get<std::vector<float>>();
                for(auto& value:clipped)value=anchor::feedback::ProcessPolicyAction(value,feedback,clip_value);
                result["clipped_action"]=clipped;
                result["encoder_input"]=encoder_input;result["decoder_input"]=decoder_input;
                write_response(result);continue;
            }
            auto root=array<3>(request,"root_pos"), angular=array<3>(request,"ang_vel");
            auto quat=array<4>(request,"root_quat");unit_quat(quat);
            auto q=array<29>(request,"q"), dq=array<29>(request,"dq");
            const bool managed=request.value("managed_lifecycle",false);
            if(lifecycle_selected && managed!=lifecycle_enabled)
                throw std::runtime_error("managed_lifecycle cannot change within one process");
            lifecycle_selected=true;lifecycle_enabled=managed;
            auto reference_state=request.value("reference_state",std::string("human"));
            if(reference_state!="human" && reference_state!="standing")
                throw std::runtime_error("reference_state must be human or standing");
            SparseHumanWindow window;
            for(const auto& p:request.at("positions"))
                if(!p.is_array() || p.size()!=3)throw std::runtime_error("invalid position shape");
            for(const auto& r:request.at("orientations"))
                if(!r.is_array() || r.size()!=4)throw std::runtime_error("invalid orientation shape");
            window.positions=request.at("positions").get<std::vector<std::array<double,3>>>();
            window.orientations=request.at("orientations").get<std::vector<std::array<double,4>>>();
            if(window.positions.size()!=25 || window.orientations.size()!=25)throw std::runtime_error("five frames x five VR points required");
            for(const auto& p:window.positions)finite(p);
            for(const auto& r:window.orientations){finite(r);unit_quat(r);}
            window.frame_indices={0,1,2,3,4};
            json control_result=nullptr;
            if(managed) {
                const double now=static_cast<double>(lifecycle_ticks)*.02;
                if(lifecycle_phase==anchor::ControlPhase::Init && lifecycle_ticks>=150)
                    lifecycle_phase=anchor::ControlPhase::Ready;
                const bool stream=lifecycle.StreamEnabled();
                if(stream && !stream_was_enabled) {
                    lifecycle_source_timeout.Reset();lifecycle_source={};
                }
                if(stream && request.value("source_valid",true)) {
                    lifecycle_source_timeout.Observe(now);lifecycle_source=window;
                }
                lifecycle_source_timeout.CheckTimeout(now);
                lifecycle.Observe(lifecycle_phase,successful_policy_ticks,
                    stream && lifecycle_source.HasMinimumFrames() && !lifecycle_source_timeout.Expired(),now);
                if(request.contains("control_action")) {
                    const auto command=request.at("control_action").get<std::string>();
                    anchor::ControlAction action;
                    if(command=="start")action=anchor::ControlAction::Start;
                    else if(command=="pause")action=anchor::ControlAction::Pause;
                    else if(command=="eof")action=anchor::ControlAction::Eof;
                    else if(command=="stop")action=anchor::ControlAction::Stop;
                    else throw std::runtime_error("invalid control_action");
                    const auto reply=lifecycle.Request(action,now);
                    control_result={{"accepted",reply.accepted},{"reason",reply.reason}};
                }
                if(lifecycle.StartPolicyRequested()) {
                    lifecycle_phase=anchor::ControlPhase::Policy;
                    lifecycle.Observe(lifecycle_phase,successful_policy_ticks,false,now);
                }
                // Track the gate used for reception, so a newly opened gate
                // resets the source watchdog before accepting its first packet.
                stream_was_enabled=stream;
                ++lifecycle_ticks;
                if(lifecycle.Stopped() || lifecycle_phase!=anchor::ControlPhase::Policy) {
                    std::array<double,29> target{};
                    auto kp=kps, kd=kds;
                    for(int i=0;i<29;++i) {
                        const double ratio=std::min(1.,static_cast<double>(lifecycle_ticks)/150.);
                        target[i]=q[i]*(1.-ratio)+default_angles[i]*ratio;
                        if(lifecycle.Stopped()){target[i]=q[i];kp[i]=0;kd[i]=8;}
                    }
                    write_response(json({{"q_target",target},{"kp",kp},{"kd",kd},
                        {"policy_executed",false},{"lifecycle_state",lifecycle.StateName()},
                        {"requested_run",lifecycle.RequestedRun()},{"control_result",control_result},
                        {"reference_state",lifecycle.Stopped()?"damping":"default_pd"}}));
                    continue;
                }
                reference_state=lifecycle.SourceReady()?"human":"standing";
                if(lifecycle.SourceReady())window=lifecycle_source;
            }
            const bool standing=reference_state=="standing";
            if(!logger || request.value("reset",false)) {
                logger=std::make_unique<StateLogger>("",32,29,29,.02,false);
                previous.fill(0);tick=0;
                config.human_session_origin_w={window.positions[0][0],window.positions[0][1],0.};
                config.robot_session_origin_w={root[0],root[1],0.};
                heading=quat_mul_d(calc_heading_quat_d(quat),calc_heading_quat_inv_d(window.orientations[0]));
                standing_hold.Reset();was_standing=false;
            }
            std::array<double,29> q_isaac{},q_relative{},dq_isaac{};
            for(int i=0;i<29;++i){int m=mujoco_to_isaaclab[i];q_isaac[i]=q[m];q_relative[i]=q[m]-default_angles[m];dq_isaac[i]=dq[m];}
            std::array<double,3> zeros{};std::span<double> empty;
            auto qs=std::span(q_relative),dqs=std::span(dq_isaac),actions=std::span(previous);
            logger->LogFullState(quat,angular,zeros,quat,angular,zeros,qs,dqs,actions,
                empty,empty,empty,-1.,empty,empty,empty,empty,empty,empty);
            config.robot_root_position_w=root;
            auto selected_config=config;
            auto selected_heading=heading;
            if(standing) {
                if(!was_standing || !standing_hold.IsInitialized()) {
                    std::array<double,29> standing_q{};
                    for(int i=0;i<29;++i)standing_q[i]=default_angles[mujoco_to_isaaclab[i]];
                    const std::array<double,3> hold_root=frame=="global"?root:std::array<double,3>{};
                    standing_hold.Reset();
                    if(!standing_hold.Initialize(fk,hold_root,quat,q_isaac,standing_q,links,10))
                        throw std::runtime_error("canonical standing FK capture failed");
                    // Production exit holds begin at alpha=1/10; startup begins
                    // at measured FK (alpha=0). Preserve that one-tick distinction.
                    if(managed && successful_policy_ticks>0)standing_hold.Advance();
                }
                const auto* hold=standing_hold.Advance();
                if(!hold)throw std::runtime_error("canonical standing window missing");
                window=*hold;
                selected_config.human_session_origin_w={};
                selected_config.robot_session_origin_w={};
                selected_heading={1.,0.,0.,0.};
            } else if(was_standing) {
                // Resuming a source starts a new alignment, as the production
                // endpoint does when reopening streaming. Keep policy history.
                config.human_session_origin_w={window.positions[0][0],window.positions[0][1],0.};
                config.robot_session_origin_w={root[0],root[1],0.};
                heading=quat_mul_d(calc_heading_quat_d(quat),calc_heading_quat_inv_d(window.orientations[0]));
                selected_config=config;selected_heading=heading;
            }
            was_standing=standing;
            std::vector<double> sparse;SparseObservationV1Diagnostics diagnostics;diagnostics.collect_visualization=true;
            if(!BuildSparseObservationV1(fk,window,selected_heading,quat,q_isaac,links,selected_config,sparse,&diagnostics))
                throw std::runtime_error("sparse observation rejected");
            std::vector<float> encoder_input(3,0.f);encoder_input.insert(encoder_input.end(),sparse.begin(),sparse.end());
            auto token=encode(encoder_input);
            auto history=logger->GetLatest(10,.02,false);
            std::vector<float> decoder_input=token;
            auto append=[&](const auto& values){decoder_input.insert(decoder_input.end(),values.begin(),values.end());};
            if(feedback)append(sparse);
            for(const auto& e:history)append(e.base_ang_vel);
            for(const auto& e:history)append(e.body_q);
            for(const auto& e:history)append(e.body_dq);
            for(const auto& e:history)append(e.last_action);
            for(const auto& e:history)append(quat_rotate_d(quat_conjugate_d(e.base_quat),{0.,0.,-1.}));
            if(feedback)decoder_input.push_back(anchor::feedback::SourceBit(source));
            finite(decoder_input);
            auto result=decode(decoder_input);
            auto action=result.at("action").get<std::vector<float>>();
            finite(token);finite(action);
            std::array<double,29> target{};
            for(int i=0;i<29;++i)previous[i]=anchor::feedback::ProcessPolicyAction(action[i],feedback,clip_value);
            for(int i=0;i<29;++i)target[i]=default_angles[i]+previous[isaaclab_to_mujoco[i]]*g1_action_scale[i];
            finite(target);
            result["tick"]=tick++;result["encoder_input"]=encoder_input;result["decoder_input"]=decoder_input;
            result["token"]=token;result["clipped_action"]=previous;result["q_target"]=target;
            result["reference_state"]=reference_state;
            result["policy_executed"]=true;
            if(managed) {
                ++successful_policy_ticks;
                result["lifecycle_state"]=lifecycle.StateName();
                result["requested_run"]=lifecycle.RequestedRun();
                result["control_result"]=control_result;
            }
            result["target_positions"]=diagnostics.current_target_positions_w;
            result["robot_positions"]=diagnostics.current_robot_positions_w;
            write_response(result);
        }
        if(require_cuda_graph) {
            require_graph_ready();
            if(!graph_encoder_replays || graph_encoder_replays!=graph_decoder_replays)
                throw std::runtime_error("Required CUDA Graph run has no complete paired replay");
            protocol<<json({{"schema","anchor_offline_graph_completion_v1"},{"passed",true},
                {"cuda_graph",graph_state()},
                {"replay_counts",{{"encoder",graph_encoder_replays},{"decoder",graph_decoder_replays}}}}).dump()<<std::endl;
        }
        return 0;
    }catch(const std::exception& error){std::cerr<<"anchor_offline_policy: "<<error.what()<<std::endl;return 1;}
}
