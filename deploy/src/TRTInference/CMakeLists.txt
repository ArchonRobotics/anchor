# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic_deploy/src/TRTInference/CMakeLists.txt
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

message(STATUS "blah = ${CMAKE_CURRENT_SOURCE_DIR}/../../cmake")

set(SRC_FILES
    "InferenceEngine.cpp"
    "FeedbackCopyBarrierPlugin.cpp"
    "FeedbackCopyBarrierPlugin.h"
    "FeedbackCopyRouting.h"
    "InferenceEngine.h"
    "CanonicalEncoderPolicy.cpp"
    "CanonicalEncoderPolicy.h"
    "InferenceEngine.inl"
    "Utility.h"
)

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${SRC_FILES})

add_library(TRTInference ${SRC_FILES})

# A changed plugin or routing implementation must invalidate serialized plugin
# fields and the V7 engine cache, including incremental source-only rebuilds.
set(ANCHOR_COPY178_ID_FILES FeedbackCopyBarrierPlugin.cpp FeedbackCopyBarrierPlugin.h FeedbackCopyRouting.h)
foreach(ANCHOR_COPY178_FILE IN LISTS ANCHOR_COPY178_ID_FILES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${ANCHOR_COPY178_FILE}")
endforeach()
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/FeedbackCopyBarrierPlugin.cpp" ANCHOR_COPY178_CPP_SHA)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/FeedbackCopyBarrierPlugin.h" ANCHOR_COPY178_H_SHA)
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/FeedbackCopyRouting.h" ANCHOR_COPY178_ROUTING_SHA)
string(SHA256 ANCHOR_COPY178_IMPLEMENTATION_SHA "${ANCHOR_COPY178_CPP_SHA}:${ANCHOR_COPY178_H_SHA}:${ANCHOR_COPY178_ROUTING_SHA}:copy178_fp32_linear_d2d_distinct_buffers_supplied_stream_v1")
target_compile_definitions(TRTInference PRIVATE ANCHOR_COPY178_IMPLEMENTATION_SHA="${ANCHOR_COPY178_IMPLEMENTATION_SHA}")

# Explicitly set C++ standard for this library
set_target_properties(TRTInference PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# Set up include directories
set(CUDA_INCLUDES "")
if(CUDAToolkit_FOUND)
    set(CUDA_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})
elseif(CUDA_INCLUDE_DIR)
    set(CUDA_INCLUDES ${CUDA_INCLUDE_DIR})
endif()

target_include_directories(TRTInference
    PRIVATE ${PROJECT_SOURCE_DIR}/src
    PRIVATE ${TensorRT_INCLUDE_DIRS}
    PRIVATE ${CUDA_INCLUDES})

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(TRTInference PRIVATE -Wno-deprecated-declarations -std=c++20)
    # Production and acceptance compile the same inline engine/finite checks.
    # PUBLIC also overrides the top-level fast-math flag for every consumer.
    target_compile_options(TRTInference PUBLIC -fno-fast-math)
    # CMAKE_CXX_FLAGS also reaches the link driver: do not let global fast-math
    # request process-wide floating-point startup modes (e.g. GCC crtfastmath).
    target_link_options(TRTInference INTERFACE -fno-fast-math)
endif()

target_link_libraries(TRTInference PUBLIC trt::nvinfer trt::nvonnxparser CUDA::cudart)

# Optional V3/CUDA implementation. Missing compiler/header support only disables
# the new canonical encoder; no legacy target starts requiring CUDA compilation.
option(ANCHOR_ENABLE_CANONICAL_ENCODER "Build feedback-only canonical FP32 MLP plugin" ON)
set(ANCHOR_CANONICAL_CUDA_ARCHITECTURES "86" CACHE STRING "Explicit feedback plugin target CUDA architectures; numerical acceptance is target-specific")
foreach(ANCHOR_ARCH IN LISTS ANCHOR_CANONICAL_CUDA_ARCHITECTURES)
    if(NOT ANCHOR_ARCH MATCHES "^[0-9]+(-real|-virtual)?$")
        message(FATAL_ERROR "ANCHOR_CANONICAL_CUDA_ARCHITECTURES requires an explicit numeric architecture/list")
    endif()
endforeach()
if(ANCHOR_CANONICAL_CUDA_ARCHITECTURES STREQUAL "")
    message(FATAL_ERROR "ANCHOR_CANONICAL_CUDA_ARCHITECTURES cannot be empty")
endif()
string(REPLACE ";" "_" ANCHOR_CANONICAL_ARCH_ID "${ANCHOR_CANONICAL_CUDA_ARCHITECTURES}")
set(ANCHOR_CANONICAL_AVAILABLE OFF)
# New SDKs define NV_TENSORRT_MAJOR through enterprise aliases; the legacy
# FindTensorRT regex cannot extract those. Probe the actual preprocessed header.
include(CheckCXXSourceCompiles)
set(ANCHOR_SAVED_REQUIRED_INCLUDES "${CMAKE_REQUIRED_INCLUDES}")
set(CMAKE_REQUIRED_INCLUDES ${TensorRT_INCLUDE_DIRS})
check_cxx_source_compiles("#include <NvInferVersion.h>\n#if NV_TENSORRT_MAJOR < 10\n#error TensorRT V3 unavailable\n#endif\nint main(){return 0;}" ANCHOR_TRT_V3_HEADERS)
set(CMAKE_REQUIRED_INCLUDES "${ANCHOR_SAVED_REQUIRED_INCLUDES}")
if(ANCHOR_ENABLE_CANONICAL_ENCODER AND ANCHOR_TRT_V3_HEADERS)
    check_language(CUDA)
    find_path(ANCHOR_CUBLASLT_INCLUDE_DIR cublasLt.h HINTS ${CUDA_INCLUDES} /usr/local/cuda/include)
    if(CMAKE_CUDA_COMPILER AND ANCHOR_CUBLASLT_INCLUDE_DIR)
        enable_language(CUDA)
        set(ANCHOR_CANONICAL_AVAILABLE ON)
        add_library(AnchorFeedbackCanonicalMLP STATIC CanonicalMLPPlugin.cu)
        set_target_properties(AnchorFeedbackCanonicalMLP PROPERTIES CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${ANCHOR_CANONICAL_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared POSITION_INDEPENDENT_CODE ON)
        target_include_directories(AnchorFeedbackCanonicalMLP PRIVATE ${TensorRT_INCLUDE_DIRS}
            ${CUDA_INCLUDES} ${ANCHOR_CUBLASLT_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_options(AnchorFeedbackCanonicalMLP PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--ftz=false;--prec-div=true;--prec-sqrt=true;-Xcompiler=-O2;-Xcompiler=-fno-fast-math>")
        # Static consumers must resolve TensorRT/CUDA symbols after this archive.
        target_link_libraries(AnchorFeedbackCanonicalMLP
            PUBLIC trt::nvinfer CUDA::cudart
            PRIVATE ${CMAKE_DL_LIBS})
        file(SHA256 ${CMAKE_CURRENT_SOURCE_DIR}/CanonicalMLPPlugin.cu ANCHOR_CANONICAL_SOURCE_SHA)
        target_compile_definitions(TRTInference PRIVATE ANCHOR_HAS_CANONICAL_ENCODER=1
            ANCHOR_CANONICAL_BUILD_ID="${ANCHOR_CANONICAL_SOURCE_SHA}_sm${ANCHOR_CANONICAL_ARCH_ID}_nvcc${CMAKE_CUDA_COMPILER_VERSION}_fmad_ftz0_precdiv_precsqrt_hosto2")
        target_link_libraries(TRTInference PRIVATE AnchorFeedbackCanonicalMLP ${CMAKE_DL_LIBS})
    endif()
endif()
if(NOT ANCHOR_CANONICAL_AVAILABLE)
    message(STATUS "Feedback canonical encoder unavailable; legacy TensorRT models remain supported")
    target_compile_definitions(TRTInference PRIVATE ANCHOR_HAS_CANONICAL_ENCODER=0)
endif()
