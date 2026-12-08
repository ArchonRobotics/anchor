// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// Feedback-only canonical FP32 MLP. Original ONNX constants and FSQ are preserved.
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include "picosha2.h"
#include "CanonicalEncoderPolicy.h"
#include <map>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace canonical_mlp_runtime {
using namespace nvinfer1;
constexpr char kName[]="AnchorFeedbackCanonicalMLP";
constexpr char kNamespace[]="anchor_feedback";
constexpr char kPolicy[]="full_mlp_cublaslt_fp32_v1";
constexpr int kInputCount=11;
constexpr std::array<int,6> kWidth={324,2048,1024,512,512,64};
constexpr size_t kLtWorkspace=1024*1024;
constexpr size_t kBufferBytes=2048*sizeof(float);
constexpr size_t kWorkspace=kLtWorkspace+2*kBufferBytes;


struct Dependency {
  void* library=nullptr;
  decltype(&cublasLtGetVersion) version=nullptr;
  decltype(&cublasLtGetCudartVersion) cudartVersion=nullptr;
  decltype(&cublasLtGetProperty) property=nullptr;
  decltype(&cublasLtCreate) create=nullptr;
  decltype(&cublasLtDestroy) destroy=nullptr;
  decltype(&cublasLtMatmulDescCreate) descCreate=nullptr;
  decltype(&cublasLtMatmulDescDestroy) descDestroy=nullptr;
  decltype(&cublasLtMatmulDescSetAttribute) descSet=nullptr;
  decltype(&cublasLtMatrixLayoutCreate) layoutCreate=nullptr;
  decltype(&cublasLtMatrixLayoutDestroy) layoutDestroy=nullptr;
  decltype(&cublasLtMatmulPreferenceCreate) prefCreate=nullptr;
  decltype(&cublasLtMatmulPreferenceDestroy) prefDestroy=nullptr;
  decltype(&cublasLtMatmulPreferenceSetAttribute) prefSet=nullptr;
  decltype(&cublasLtMatmulAlgoGetHeuristic) heuristic=nullptr;
  decltype(&cublasLtMatmul) matmul=nullptr;
  Dependency(const std::string& path,const std::string& sha) {
    anchor::trt::ValidateCanonicalEncoderRuntime({path,sha,"12.8.3"});
    std::ifstream f(path,std::ios::binary);
    if(!f || picosha2::hash256_hex_string(std::istreambuf_iterator<char>(f),{})!=sha)
      throw std::runtime_error("CuBLASLt byte SHA mismatch");
    library=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!library)throw std::runtime_error(dlerror());
    // A failed constructor does not run ~Dependency: keep the handle guarded
    // until every symbol/path/version check has succeeded.
    std::unique_ptr<void,decltype(&dlclose)> pending(library,&dlclose);
#define LOAD(member,symbol) member=reinterpret_cast<decltype(member)>(dlsym(library,#symbol)); if(!member)throw std::runtime_error("Missing CuBLASLt symbol " #symbol)
    LOAD(version,cublasLtGetVersion);LOAD(cudartVersion,cublasLtGetCudartVersion);LOAD(property,cublasLtGetProperty);
    LOAD(create,cublasLtCreate);LOAD(destroy,cublasLtDestroy);
    LOAD(descCreate,cublasLtMatmulDescCreate);LOAD(descDestroy,cublasLtMatmulDescDestroy);LOAD(descSet,cublasLtMatmulDescSetAttribute);
    LOAD(layoutCreate,cublasLtMatrixLayoutCreate);LOAD(layoutDestroy,cublasLtMatrixLayoutDestroy);
    LOAD(prefCreate,cublasLtMatmulPreferenceCreate);LOAD(prefDestroy,cublasLtMatmulPreferenceDestroy);LOAD(prefSet,cublasLtMatmulPreferenceSetAttribute);
    LOAD(heuristic,cublasLtMatmulAlgoGetHeuristic);LOAD(matmul,cublasLtMatmul);
#undef LOAD
    Dl_info info{};
    if(!dladdr(reinterpret_cast<void*>(version),&info)||!info.dli_fname ||
       std::filesystem::canonical(info.dli_fname)!=std::filesystem::canonical(path))
      throw std::runtime_error("CuBLASLt actual loaded path differs");
    int major=0,minor=0,patch=0;
    if(property(MAJOR_VERSION,&major)!=CUBLAS_STATUS_SUCCESS||property(MINOR_VERSION,&minor)!=CUBLAS_STATUS_SUCCESS||property(PATCH_LEVEL,&patch)!=CUBLAS_STATUS_SUCCESS||
       major!=12||minor!=8||patch!=3||version()!=120803)throw std::runtime_error("CuBLASLt runtime version is not12.8.3");
    std::fprintf(stderr,"[FeedbackCanonicalMLP] library=%s sha=%s version=%zu cudart=%zu RTLD_LOCAL policy=%s FP32 TF32off alpha1 beta0 BIAS workspace=%zu\n",
       info.dli_fname,sha.c_str(),version(),cudartVersion(),kPolicy,kLtWorkspace);
    pending.release();
  }
  ~Dependency(){if(library)dlclose(library);}
};

std::shared_ptr<Dependency> GetDependency(const std::string& path,const std::string& sha) {
  static std::mutex lock;static std::map<std::string,std::weak_ptr<Dependency>> cache;
  const auto key=anchor::trt::CanonicalDependencyKey({path,sha,"12.8.3"});
  std::lock_guard<std::mutex> guard(lock);
  auto dep=cache[key].lock();
  if(!dep){dep=std::make_shared<Dependency>(path,sha);cache[key]=dep;}
  return dep;
}

bool ValidDescriptors(const PluginTensorDesc* in,int ni,const PluginTensorDesc* out,int no,bool allowWildcard=false) {
  if(!in||!out||ni!=11||no!=1)return false;
  auto format=[](const PluginTensorDesc& v){return v.type==DataType::kFLOAT&&v.format==TensorFormat::kLINEAR;};
  auto batch=[allowWildcard](int64_t v){return v==1||(allowWildcard&&v==-1);};
  if(!format(in[0])||in[0].dims.nbDims!=2||!batch(in[0].dims.d[0])||in[0].dims.d[1]!=324)return false;
  for(int i=0;i<5;++i){
    const auto&w=in[1+2*i];const auto&b=in[2+2*i];
    if(!format(w)||!format(b)||w.dims.nbDims!=2||w.dims.d[0]!=kWidth[i+1]||w.dims.d[1]!=kWidth[i]||b.dims.nbDims!=1||b.dims.d[0]!=kWidth[i+1])return false;
  }
  return format(out[0])&&out[0].dims.nbDims==2&&batch(out[0].dims.d[0])&&out[0].dims.d[1]==64;
}

// The original Torch CUDA SiLU expression; independent FP32 kernel, no fast math.
__global__ void SiLU(float* x,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=x[i];x[i]=v/(1.0f+expf(-v));}}
uint32_t Alignment(const void* ptr){uint32_t a=256;while(reinterpret_cast<uintptr_t>(ptr)%a)a/=2;return a;}

class CanonicalMLP final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime {
  std::string path_,sha_,policy_;std::array<PluginField,3> fields_{};PluginFieldCollection fc_{};
  std::shared_ptr<Dependency> api_;cublasLtHandle_t handle_=nullptr;bool logged_=false;cudaStream_t last_stream_=nullptr;bool enqueued_=false;
  void Fields(){fields_={PluginField{"library_path",path_.data(),PluginFieldType::kCHAR,int(path_.size())},PluginField{"library_sha256",sha_.data(),PluginFieldType::kCHAR,int(sha_.size())},PluginField{"policy_version",policy_.data(),PluginFieldType::kCHAR,int(policy_.size())}};fc_={3,fields_.data()};}
  bool RunLinear(int i,const float*x,const float*w,const float*b,float*y,void* workspace,cudaStream_t stream){
    auto&a=*api_;cublasLtMatmulDesc_t desc=nullptr;cublasLtMatrixLayout_t A=nullptr,B=nullptr,C=nullptr;cublasLtMatmulPreference_t pref=nullptr;
    auto done=[&]{if(pref)a.prefDestroy(pref);if(C)a.layoutDestroy(C);if(B)a.layoutDestroy(B);if(A)a.layoutDestroy(A);if(desc)a.descDestroy(desc);};
#define LT_OK(call) if((call)!=CUBLAS_STATUS_SUCCESS){done();return false;}
    LT_OK(a.descCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    const cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;const cublasLtEpilogue_t ep=CUBLASLT_EPILOGUE_BIAS;
    LT_OK(a.descSet(desc,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));LT_OK(a.descSet(desc,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
    LT_OK(a.descSet(desc,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)));LT_OK(a.descSet(desc,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&b,sizeof(b)));
    int m=kWidth[i+1],k=kWidth[i];LT_OK(a.layoutCreate(&A,CUDA_R_32F,k,m,k));LT_OK(a.layoutCreate(&B,CUDA_R_32F,k,1,k));LT_OK(a.layoutCreate(&C,CUDA_R_32F,m,1,m));
    LT_OK(a.prefCreate(&pref));size_t bytes=kLtWorkspace;LT_OK(a.prefSet(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    std::array<uint32_t,4> align={Alignment(w),Alignment(x),Alignment(y),Alignment(b)};
    const std::array<cublasLtMatmulPreferenceAttributes_t,4> attrs={CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
    for(int j=0;j<4;++j){LT_OK(a.prefSet(pref,attrs[j],&align[j],sizeof(uint32_t)));}
    cublasLtMatmulHeuristicResult_t heuristic{};int count=0;LT_OK(a.heuristic(handle_,desc,A,B,C,C,pref,1,&heuristic,&count));
    if(count!=1||heuristic.state!=CUBLAS_STATUS_SUCCESS){done();return false;}
    if(!logged_){std::fprintf(stderr,"[FeedbackCanonicalMLP] layer=%d m=%d n=1 k=%d transA=T transB=N lda=%d ldb=%d ldc=%d alpha=1 beta=0 align=%u,%u,%u,%u algo_bytes=",i,m,k,k,k,m,align[0],align[1],align[2],align[3]);const auto*bytesAlgo=reinterpret_cast<const unsigned char*>(&heuristic.algo);for(size_t j=0;j<sizeof(heuristic.algo);++j)std::fprintf(stderr,"%02x",bytesAlgo[j]);std::fprintf(stderr,"\n");}
    float alpha=1.0f,beta=0.0f;const auto status=a.matmul(handle_,desc,&alpha,w,A,x,B,&beta,y,C,y,C,&heuristic.algo,workspace,kLtWorkspace,stream);done();return status==CUBLAS_STATUS_SUCCESS;
#undef LT_OK
  }
 public:
  CanonicalMLP(std::string path,std::string sha,std::string policy):path_(std::move(path)),sha_(std::move(sha)),policy_(std::move(policy)){anchor::trt::ValidateCanonicalEncoderRuntime({path_,sha_,"12.8.3"});if(policy_!=kPolicy)throw std::invalid_argument("Canonical MLP policy differs");Fields();}
  ~CanonicalMLP(){
    // Even a failed enqueue may have submitted earlier GEMMs. Complete the
    // supplied stream before releasing its per-context handle/library.
    if(enqueued_){const auto status=cudaStreamSynchronize(last_stream_);
      if(status!=cudaSuccess)std::fprintf(stderr,"[FeedbackCanonicalMLP] cleanup stream sync failed:%s\n",cudaGetErrorString(status));}
    if(handle_&&api_)api_->destroy(handle_);
  }
  IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override{if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);return nullptr;}
  IPluginV3* clone() noexcept override{try{return new CanonicalMLP(path_,sha_,policy_);}catch(...){return nullptr;}}
  const char* getPluginName()const noexcept override{return kName;}
  const char* getPluginVersion()const noexcept override{return "1";}
  const char* getPluginNamespace()const noexcept override{return kNamespace;}
  int32_t getNbOutputs()const noexcept override{return 1;}
  int32_t getOutputDataTypes(DataType* out,int no,const DataType* in,int ni)const noexcept override{if(no!=1||ni!=11||!out||!in)return -1;for(int i=0;i<ni;++i)if(in[i]!=DataType::kFLOAT)return -1;out[0]=DataType::kFLOAT;return 0;}
  int32_t getOutputShapes(const DimsExprs* in,int ni,const DimsExprs*,int ns,DimsExprs*out,int no,IExprBuilder& eb)noexcept override{if(ni!=11||no!=1||ns!=0||!in||!out||in[0].nbDims!=2)return -1;out[0].nbDims=2;out[0].d[0]=in[0].d[0];out[0].d[1]=eb.constant(64);return 0;}
  bool supportsFormatCombination(int pos,const DynamicPluginTensorDesc* inout,int ni,int no)noexcept override{return ni==11&&no==1&&pos>=0&&pos<12&&inout&&inout[pos].desc.type==DataType::kFLOAT&&inout[pos].desc.format==TensorFormat::kLINEAR;}
  int32_t configurePlugin(const DynamicPluginTensorDesc* in,int ni,const DynamicPluginTensorDesc*out,int no)noexcept override{if(ni!=11||no!=1||!in||!out)return -1;std::array<PluginTensorDesc,11> inputs;for(int i=0;i<11;++i)inputs[i]=in[i].desc;return ValidDescriptors(inputs.data(),ni,&out[0].desc,no,true)?0:-1;}
  size_t getWorkspaceSize(const DynamicPluginTensorDesc*,int,const DynamicPluginTensorDesc*,int)const noexcept override{return kWorkspace;}
  int32_t onShapeChange(const PluginTensorDesc* in,int ni,const PluginTensorDesc*out,int no)noexcept override{return ValidDescriptors(in,ni,out,no)?0:-1;}
  IPluginV3* attachToContext(IPluginResourceContext*)noexcept override{
    // TensorRT invokes this at runtime context creation. CPU clone/serialization
    // tests never call it; dependency hashing and handle creation precede CONTROL.
    try{auto copy=std::make_unique<CanonicalMLP>(path_,sha_,policy_);copy->api_=GetDependency(path_,sha_);
      if(copy->api_->create(&copy->handle_)!=CUBLAS_STATUS_SUCCESS)return nullptr;
      return copy.release();
    }catch(const std::exception&e){std::fprintf(stderr,"[FeedbackCanonicalMLP] context initialization rejected:%s\n",e.what());return nullptr;}
  }
  PluginFieldCollection const* getFieldsToSerialize()noexcept override{Fields();return &fc_;}
  const char* getMetadataString()noexcept override{return kPolicy;}
  int32_t enqueue(const PluginTensorDesc* in,const PluginTensorDesc*out,const void*const* inputs,void*const*outputs,void*workspace,cudaStream_t stream)noexcept override{
    if(!ValidDescriptors(in,11,out,1)||!inputs||!outputs||!outputs[0]||!workspace)return -1;
    for(int i=0;i<11;++i)if(!inputs[i])return -1;
    try{if(!api_||!handle_){std::fprintf(stderr,"[FeedbackCanonicalMLP] missing initialized runtime context\n");return -1;}
      last_stream_=stream;enqueued_=true;
      auto*scratch=reinterpret_cast<unsigned char*>(workspace);float*buf[2]={reinterpret_cast<float*>(scratch+kLtWorkspace),reinterpret_cast<float*>(scratch+kLtWorkspace+kBufferBytes)};
      const float*x=static_cast<const float*>(inputs[0]);
      for(int i=0;i<5;++i){float*y=i==4?static_cast<float*>(outputs[0]):buf[i%2];if(!RunLinear(i,x,static_cast<const float*>(inputs[1+2*i]),static_cast<const float*>(inputs[2+2*i]),y,workspace,stream))return -1;if(i<4){SiLU<<<(kWidth[i+1]+127)/128,128,0,stream>>>(y,kWidth[i+1]);if(cudaPeekAtLastError()!=cudaSuccess)return -1;}x=y;}
      logged_=true;return 0;
    }catch(const std::exception&e){std::fprintf(stderr,"[FeedbackCanonicalMLP] runtime failure:%s\n",e.what());return -1;}
  }
};

class Creator final:public IPluginCreatorV3One {
  std::array<PluginField,3> names_={PluginField{"library_path",nullptr,PluginFieldType::kCHAR,0},PluginField{"library_sha256",nullptr,PluginFieldType::kCHAR,0},PluginField{"policy_version",nullptr,PluginFieldType::kCHAR,0}};PluginFieldCollection fields_{3,names_.data()};
 public:
  const char* getPluginName()const noexcept override{return kName;}
  const char* getPluginVersion()const noexcept override{return "1";}
  const char* getPluginNamespace()const noexcept override{return kNamespace;}
  const PluginFieldCollection* getFieldNames()noexcept override{return &fields_;}
  IPluginV3* createPlugin(const char*,const PluginFieldCollection* fc,TensorRTPhase)noexcept override{
    try{if(!fc||fc->nbFields!=3)return nullptr;std::string p,s,v;for(int i=0;i<fc->nbFields;++i){const auto&f=fc->fields[i];if(!f.name||!f.data||f.type!=PluginFieldType::kCHAR||f.length<=0)return nullptr;std::string z(static_cast<const char*>(f.data),f.length);if(z.back()=='\0')z.pop_back();if(std::strcmp(f.name,"library_path")==0)p=z;else if(std::strcmp(f.name,"library_sha256")==0)s=z;else if(std::strcmp(f.name,"policy_version")==0)v=z;else return nullptr;}return new CanonicalMLP(p,s,v);}catch(const std::exception&e){std::fprintf(stderr,"[FeedbackCanonicalMLP] creator rejected:%s\n",e.what());return nullptr;}
  }
};
Creator creator;
}
using namespace canonical_mlp_runtime;

namespace anchor::trt {
void RegisterCanonicalEncoderPluginImpl(){
  static std::mutex mutex; static bool registered=false;
  std::lock_guard<std::mutex> guard(mutex);
  if(registered)return;
  auto* existing=getPluginRegistry()->getCreator(kName,"1",kNamespace);
  if(existing && existing!=&creator)throw std::runtime_error("Different canonical encoder creator already registered");
  if(!existing && !getPluginRegistry()->registerCreator(creator,kNamespace))throw std::runtime_error("Cannot register canonical encoder V3 creator");
  registered=true;
}
std::shared_ptr<void> LoadCanonicalEncoderDependency(const CanonicalEncoderRuntime& runtime){return GetDependency(runtime.library_path,runtime.library_sha256);}

int CanonicalEncoderCPUUnitTestsImpl(const CanonicalEncoderRuntime& runtime){
  const auto& kLibrary=runtime.library_path; const auto& kLibrarySHA=runtime.library_sha256;
  std::array<nvinfer1::PluginTensorDesc,11> in{};nvinfer1::PluginTensorDesc out{};
  for(auto&v:in){v.type=nvinfer1::DataType::kFLOAT;v.format=nvinfer1::TensorFormat::kLINEAR;}out.type=nvinfer1::DataType::kFLOAT;out.format=nvinfer1::TensorFormat::kLINEAR;
  in[0].dims=nvinfer1::Dims2(1,324);out.dims=nvinfer1::Dims2(1,64);
  for(int i=0;i<5;++i){in[1+2*i].dims=nvinfer1::Dims2(kWidth[i+1],kWidth[i]);in[2+2*i].dims.nbDims=1;in[2+2*i].dims.d[0]=kWidth[i+1];}
  if(!ValidDescriptors(in.data(),11,&out,1))return 1;
  in[0].dims.d[0]=2;if(ValidDescriptors(in.data(),11,&out,1))return 2;in[0].dims.d[0]=1;
  std::swap(in[1].dims.d[0],in[1].dims.d[1]);if(ValidDescriptors(in.data(),11,&out,1))return 3;std::swap(in[1].dims.d[0],in[1].dims.d[1]);
  in[2].dims.d[0]=1;if(ValidDescriptors(in.data(),11,&out,1))return 4;in[2].dims.d[0]=2048;
  in[3].type=nvinfer1::DataType::kHALF;if(ValidDescriptors(in.data(),11,&out,1))return 5;in[3].type=nvinfer1::DataType::kFLOAT;
  if(ValidDescriptors(in.data(),10,&out,1))return 6;
  try{CanonicalMLP bad(kLibrary,"bad",kPolicy);return 7;}catch(const std::invalid_argument&){}
  CanonicalMLP good(kLibrary,kLibrarySHA,kPolicy);std::unique_ptr<nvinfer1::IPluginV3> copy(good.clone());if(!copy)return 8;
  auto*runtime_capability=static_cast<nvinfer1::IPluginV3OneRuntime*>(copy->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));if(!runtime_capability||runtime_capability->getFieldsToSerialize()->nbFields!=3)return 9;
  auto*build=static_cast<nvinfer1::IPluginV3OneBuild*>(copy->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));if(!build||build->getWorkspaceSize(nullptr,11,nullptr,1)!=kWorkspace)return 10;
  // A retained valid dependency must not authorize another path or SHA.
  auto held=GetDependency(kLibrary,kLibrarySHA);
  try{auto bad=GetDependency(kLibrary,std::string(64,'0'));return 11;}catch(const std::exception&){}
  try{auto bad=GetDependency(kLibrary+".missing",kLibrarySHA);return 12;}catch(const std::exception&){}
  auto again=GetDependency(kLibrary,kLibrarySHA);if(again!=held)return 13;
  return 0;
}

}  // namespace anchor::trt
