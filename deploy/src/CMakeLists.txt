# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic_deploy/src/CMakeLists.txt
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

add_subdirectory(TRTInference)

# Offline numerical acceptance uses the same production engine API/library.
# It deliberately does not link g1_deploy_shared, unitree_sdk2, DDS or ZMQ.
add_executable(feedback_numeric_acceptance feedback_numeric_acceptance.cpp)
target_include_directories(feedback_numeric_acceptance PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/g1/g1_deploy_onnx_ref/include
  ${TensorRT_INCLUDE_DIRS})
target_link_libraries(feedback_numeric_acceptance PRIVATE
  TRTInference CUDA::cudart
  ${TensorRT_nvinfer_LIBRARY} ${TensorRT_nvonnxparser_LIBRARY}
  Threads::Threads ${CMAKE_DL_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(feedback_numeric_acceptance PRIVATE -fno-fast-math)
endif()
set_target_properties(feedback_numeric_acceptance PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# Verify that the 178 internal device buffers cannot be copied to host through
# production APIs. This executable performs no inference or robot control.
add_executable(feedback_host_copy_guard_acceptance EXCLUDE_FROM_ALL feedback_host_copy_guard_acceptance.cpp)
target_include_directories(feedback_host_copy_guard_acceptance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${TensorRT_INCLUDE_DIRS})
target_link_libraries(feedback_host_copy_guard_acceptance PRIVATE TRTInference CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(feedback_host_copy_guard_acceptance PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

# Optional real-GPU failure/recovery test. Fault wrappers affect this executable
# only; neither the controller nor normal acceptance links them.
if(UNIX AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  add_executable(feedback_graph_lifecycle_acceptance EXCLUDE_FROM_ALL
    feedback_graph_lifecycle_acceptance.cpp)
  target_include_directories(feedback_graph_lifecycle_acceptance PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/g1/g1_deploy_onnx_ref/include
    ${TensorRT_INCLUDE_DIRS})
  target_link_libraries(feedback_graph_lifecycle_acceptance PRIVATE
    TRTInference CUDA::cudart ${TensorRT_nvinfer_LIBRARY}
    ${TensorRT_nvonnxparser_LIBRARY} Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_options(feedback_graph_lifecycle_acceptance PRIVATE -fno-fast-math)
  target_link_options(feedback_graph_lifecycle_acceptance PRIVATE
    -Wl,--wrap=cudaStreamBeginCapture -Wl,--wrap=cudaGraphInstantiate -Wl,--wrap=cudaGraphLaunch)
  set_target_properties(feedback_graph_lifecycle_acceptance PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/"
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
endif()

add_subdirectory(g1)
add_subdirectory(audio_thread)
