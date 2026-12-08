# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/CMakeLists.txt
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

set(EXECUTABLE_NAME anchor_g1_controller)

# ROS2 discovery can be controlled via env var HAS_ROS2:
# - 1: try ROS2 (find_package QUIET)
# - 0 or unset: disable ROS2 entirely (skip find_package)
set(ROS2_ENV_REQUEST "off")
if(DEFINED ENV{HAS_ROS2})
  if("$ENV{HAS_ROS2}" STREQUAL "1")
    set(ROS2_ENV_REQUEST "on")
  elseif("$ENV{HAS_ROS2}" STREQUAL "0")
    set(ROS2_ENV_REQUEST "off")
  else()
    message(WARNING "HAS_ROS2 should be 0 or 1; got '$ENV{HAS_ROS2}'. Falling back to auto-detect.")
  endif()
endif()

if(ROS2_ENV_REQUEST STREQUAL "off")
  set(rclcpp_FOUND FALSE)
  set(std_msgs_FOUND FALSE)
  message(STATUS "ROS2 disabled (HAS_ROS2 unset or 0)")
else()
  # Try to locate ROS2 only when explicitly enabled
  find_package(rclcpp QUIET)
  find_package(std_msgs QUIET)
endif()

# Find msgpack for message serialization (used by ROS2 and ZMQ handlers)
# msgpack is header-only and doesn't provide pkg-config, so we check for the header directly
find_path(MSGPACK_INCLUDE_DIR msgpack.hpp
  PATHS /usr/include /usr/local/include
  DOC "msgpack C++ header location"
)

if(MSGPACK_INCLUDE_DIR)
  message(STATUS "✅ msgpack found at: ${MSGPACK_INCLUDE_DIR}")
  set(MSGPACK_INCLUDE_DIRS ${MSGPACK_INCLUDE_DIR})
else()
  message(FATAL_ERROR "msgpack not found. Install libmsgpack-dev (Ubuntu/Debian) or msgpack-cxx (Arch) or msgpack-devel (RHEL/CentOS)")
endif()

file(GLOB_RECURSE PROJECT_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
list(REMOVE_ITEM PROJECT_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/src/g1_deploy_onnx_ref.cpp)


# Optional AddressSanitizer support
option(ENABLE_ASAN "Enable AddressSanitizer" OFF)

# Detect architecture and conditionally set CUDA library paths
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # Check for Thor (no DLA support)
  set(IS_THOR FALSE)
  if(DEFINED ENV{IS_THOR} AND "$ENV{IS_THOR}" STREQUAL "true")
    set(IS_THOR TRUE)
  elseif(EXISTS "/proc/device-tree/model")
    file(READ "/proc/device-tree/model" DEVICE_MODEL)
    string(FIND "${DEVICE_MODEL}" "Thor" THOR_POS)
    if(NOT THOR_POS EQUAL -1)
      set(IS_THOR TRUE)
    endif()
  endif()

  # ARM/Jetson platform - conditionally add DLA support
  # Dynamically find CUDA installation for ARM
  if(DEFINED ENV{CUDAToolkit_ROOT})
    set(CUDA_ARM_LIB_PATH "$ENV{CUDAToolkit_ROOT}/targets/aarch64-linux/lib")
  elseif(EXISTS "/usr/local/cuda/targets/aarch64-linux/lib")
    set(CUDA_ARM_LIB_PATH "/usr/local/cuda/targets/aarch64-linux/lib")
  else()
    # Find any available CUDA version for ARM
    file(GLOB CUDA_ARM_DIRS "/usr/local/cuda-*/targets/aarch64-linux/lib")
    if(CUDA_ARM_DIRS)
      list(GET CUDA_ARM_DIRS 0 CUDA_ARM_LIB_PATH)
    else()
      message(WARNING "No CUDA ARM libraries found, using fallback path")
      set(CUDA_ARM_LIB_PATH "/usr/local/cuda/lib64")
    endif()
  endif()

  set(CUDA_LINK_DIRS ${CUDA_ARM_LIB_PATH})

  # DLA support: only for non-Thor Jetson devices
  if(IS_THOR)
    set(CUDLA_LIBRARY "")
    message(STATUS "🚀 ARM64 (Thor) detected - building without DLA support")
    message(STATUS "   Using CUDA library path: ${CUDA_ARM_LIB_PATH}")
    message(STATUS "   Thor doesn't have DLA engines")
  else()
    # Match bare-metal Jetson builds: link cudla from the CUDA toolkit (targets/aarch64-linux/lib)
    set(CUDLA_LIBRARY "cudla")
    message(STATUS "✅ ARM64 detected - enabling DLA (cudla) support")
    message(STATUS "   Using CUDA library path: ${CUDA_ARM_LIB_PATH}")
    message(STATUS "   Using CUDLA library: -l${CUDLA_LIBRARY}")
  endif()
  
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
  # x86_64 platform - no DLA support needed
  # Dynamically find CUDA installation for x86_64
  if(DEFINED ENV{CUDAToolkit_ROOT})
    set(CUDA_X64_LIB_PATH "$ENV{CUDAToolkit_ROOT}/lib64")
  elseif(EXISTS "/usr/local/cuda/lib64")
    set(CUDA_X64_LIB_PATH "/usr/local/cuda/lib64")
  else()
    # Find any available CUDA version for x86_64
    file(GLOB CUDA_X64_DIRS "/usr/local/cuda-*/lib64")
    if(CUDA_X64_DIRS)
      list(GET CUDA_X64_DIRS 0 CUDA_X64_LIB_PATH)
    else()
      message(WARNING "No CUDA x86_64 libraries found, using fallback path")
      set(CUDA_X64_LIB_PATH "/usr/local/cuda/lib64")
    endif()
  endif()
  
  set(CUDA_LINK_DIRS ${CUDA_X64_LIB_PATH})
  set(CUDLA_LIBRARY "")
  message(STATUS "✅ x86_64 detected - building without DLA support")
  message(STATUS "   Using CUDA library path: ${CUDA_X64_LIB_PATH}")
endif()

# ZMQ support (required for main executable and tests)
find_package(PkgConfig QUIET)
if(PkgConfig)
  pkg_check_modules(ZMQ QUIET libzmq)
endif()

find_path(ZMQ_INCLUDE_DIR zmq.h
  PATHS /usr/include /usr/local/include)
find_library(ZMQ_LIBRARY zmq
  PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)

if(NOT ZMQ_INCLUDE_DIR OR NOT ZMQ_LIBRARY)
  message(FATAL_ERROR "❌ libzmq is required but not found. Please install libzmq-dev (apt) or zeromq (brew)")
endif()

# Add ZMQ to main executable
message(STATUS "✅ ZMQ support enabled for main executable")

find_package(Eigen3 REQUIRED)


# Find glog (Google Logging Library)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GLOG REQUIRED libglog)
set(EXE_INCLUDES
  ${CMAKE_CURRENT_SOURCE_DIR}/include/
  ${ZMQ_INCLUDE_DIR}
  ${EIGEN3_INCLUDE_DIR}
  ${GLOG_INCLUDE_DIRS}
)


# Build a static library, used by both the main executable and the tests: 
add_library(g1_deploy_shared STATIC ${PROJECT_SRCS})
target_include_directories(g1_deploy_shared PUBLIC ${EXE_INCLUDES})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  # sparse_observation.cpp and sparse_timing.hpp reject nonfinite source data.
  # Preserve those checks in the shared implementation and all callers/tests.
  target_compile_options(g1_deploy_shared PUBLIC -fno-fast-math)
  target_link_options(g1_deploy_shared PUBLIC -fno-fast-math)
endif()

# List of libs to link for both the main executable and the tests
set(EXE_LIBS
  g1_deploy_shared
  audio_thread
  unitree_sdk2 ZLIB::ZLIB
  onnxruntime::onnxruntime TRTInference
  CUDA::cudart
  ${TensorRT_nvinfer_LIBRARY} ${TensorRT_nvonnxparser_LIBRARY}
  ${CUDLA_LIBRARY}
  ${ZMQ_LIBRARY}
  ${GLOG_LINK_LIBRARIES}
)


# build the main executable:
add_executable(${EXECUTABLE_NAME} ${CMAKE_CURRENT_SOURCE_DIR}/src/g1_deploy_onnx_ref.cpp)
if(ENABLE_ASAN)
  message(STATUS "Building ${EXECUTABLE_NAME} with AddressSanitizer")
  target_compile_options(${EXECUTABLE_NAME} PRIVATE -fsanitize=address -fno-omit-frame-pointer)
  target_link_options(${EXECUTABLE_NAME} PRIVATE -fsanitize=address)
endif()
target_include_directories(${EXECUTABLE_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include/ ${PROJECT_SOURCE_DIR}/src)

target_link_directories(${EXECUTABLE_NAME} PRIVATE ${CUDA_LINK_DIRS})
target_link_libraries(
  ${EXECUTABLE_NAME} PRIVATE ${PROJECT_NAME}
  ${EXE_LIBS}
)

# Setting our output directory and C++ standard
set_target_properties(
  ${EXECUTABLE_NAME}
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/"
             OUTPUT_NAME ${EXECUTABLE_NAME}
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS OFF)

# Optional ROS2 support for main executable and tests
if(rclcpp_FOUND AND std_msgs_FOUND)
  # Load ROS2 configuration (handles both main executable and tests)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ROS2.cmake)
  
  # Add ROS2 support to main executable (requires msgpack)
  target_include_directories(${EXECUTABLE_NAME} PRIVATE ${ROS2_INCLUDE_DIRS} ${MSGPACK_INCLUDE_DIRS})
  target_link_libraries(${EXECUTABLE_NAME} PRIVATE ${ROS2_LIBS} pthread)
  target_compile_definitions(${EXECUTABLE_NAME} PRIVATE HAS_ROS2=1)
  
  message(STATUS "✅ ROS2InputHandler support enabled with msgpack")
else()
  target_compile_definitions(${EXECUTABLE_NAME} PRIVATE HAS_ROS2=0)
  message(STATUS "ROS2 not found - building without ROS2InputHandler support")
endif()

# test executable (opt-in; requires network access to fetch GoogleTest):
option(BUILD_TESTS "Build the run_tests unit-test executable (downloads GoogleTest)" OFF)

if(BUILD_TESTS)
  include(FetchContent)

  # Only gtest is used (no gmock), so skip building gmock.
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

  # Download and make GoogleTest available
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
  )
  FetchContent_MakeAvailable(googletest)

  file(GLOB_RECURSE TEST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/unit_tests/*.cpp)

  add_executable(run_tests ${TEST_SRCS})
  target_link_directories(run_tests PRIVATE ${CUDA_LINK_DIRS})
  # FetchContent already defines GTest::gtest. unit_tests/test_main.cpp owns
  # main(), so do not also link gtest_main or rediscover a second GTest package.
  target_link_libraries(run_tests GTest::gtest ${EXE_LIBS})
  target_include_directories(run_tests PUBLIC ${EXE_INCLUDES} ${PROJECT_SOURCE_DIR}/src)

  # Setting our output directory and C++ standard
  set_target_properties(
    run_tests
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/"
               OUTPUT_NAME run_tests
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CXX_EXTENSIONS OFF)

  add_test(NAME controller_unit_tests COMMAND run_tests)
  get_filename_component(ANCHOR_TRT_RUNTIME_DIR "${TensorRT_nvinfer_LIBRARY}" DIRECTORY)
  set_tests_properties(controller_unit_tests PROPERTIES
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    ENVIRONMENT "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:CUDA::cudart>:${ANCHOR_TRT_RUNTIME_DIR}:$ENV{LD_LIBRARY_PATH}")
  message(STATUS "Controller unit tests enabled in the build and CTest")
else()
  message(STATUS "Tests disabled (BUILD_TESTS=OFF) - skipping GoogleTest download")
endif()

add_executable(motionbricks_planner_acceptance
  acceptance_tests/motionbricks_planner.cpp)
target_include_directories(motionbricks_planner_acceptance PRIVATE ${EXE_INCLUDES} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(motionbricks_planner_acceptance PRIVATE g1_deploy_shared onnxruntime::onnxruntime ZLIB::ZLIB TRTInference CUDA::cudart
  ${TensorRT_nvinfer_LIBRARY} ${TensorRT_nvonnxparser_LIBRARY})
set_target_properties(motionbricks_planner_acceptance PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

add_executable(motionbricks_backend_acceptance acceptance_tests/motionbricks_backends.cpp)
target_include_directories(motionbricks_backend_acceptance PRIVATE ${EXE_INCLUDES} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(motionbricks_backend_acceptance PRIVATE g1_deploy_shared onnxruntime::onnxruntime
  ZLIB::ZLIB TRTInference CUDA::cudart ${TensorRT_nvinfer_LIBRARY} ${TensorRT_nvonnxparser_LIBRARY})
set_target_properties(motionbricks_backend_acceptance PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)


set_target_properties(motionbricks_planner_acceptance motionbricks_backend_acceptance
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/")

# Offline reference projection: no robot communication or motor control.
add_executable(planner_noncross acceptance_tests/planner_noncross.cpp)
target_include_directories(planner_noncross PRIVATE ${EXE_INCLUDES} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(planner_noncross PRIVATE g1_deploy_shared)
set_target_properties(planner_noncross PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release/")
