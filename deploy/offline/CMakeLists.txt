# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

set(ANCHOR_CORE ${PROJECT_SOURCE_DIR}/src/g1/g1_deploy_onnx_ref)
find_package(Threads REQUIRED)
find_library(ANCHOR_ZMQ_LIBRARY NAMES zmq REQUIRED)
add_executable(anchor_deployment_control_test ${ANCHOR_CORE}/tests/test_deployment_control.cpp)
target_include_directories(anchor_deployment_control_test PRIVATE ${ANCHOR_CORE}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(anchor_deployment_control_test PRIVATE ${ANCHOR_ZMQ_LIBRARY} Threads::Threads)
add_executable(anchor_motor_command_safety_test ${ANCHOR_CORE}/tests/test_motor_command_safety.cpp)
target_include_directories(anchor_motor_command_safety_test PRIVATE ${ANCHOR_CORE}/include)
target_link_libraries(anchor_motor_command_safety_test PRIVATE Threads::Threads)
# Exercise the finite-value guard even if a future build enables fast math.
target_compile_options(anchor_motor_command_safety_test PRIVATE -ffast-math)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
  set(ANCHOR_NATIVE_PREFIX "${PROJECT_SOURCE_DIR}/thirdparty/native")
endif()
find_path(ANCHOR_GLOG_INCLUDE_DIR glog/logging.h HINTS "${ANCHOR_NATIVE_PREFIX}/include" REQUIRED)
find_library(ANCHOR_GLOG_LIBRARY NAMES glog HINTS "${ANCHOR_NATIVE_PREFIX}/lib" REQUIRED)
find_library(ANCHOR_GFLAGS_LIBRARY NAMES gflags HINTS "${ANCHOR_NATIVE_PREFIX}/lib" REQUIRED)
add_executable(anchor_managed_zmq_endpoint_test ${ANCHOR_CORE}/tests/test_managed_zmq_endpoint.cpp)
target_include_directories(anchor_managed_zmq_endpoint_test PRIVATE ${ANCHOR_CORE}/include ${ANCHOR_GLOG_INCLUDE_DIR})
target_link_libraries(anchor_managed_zmq_endpoint_test PRIVATE ${ANCHOR_ZMQ_LIBRARY}
    ${ANCHOR_GLOG_LIBRARY} ${ANCHOR_GFLAGS_LIBRARY} Threads::Threads)
target_compile_options(anchor_managed_zmq_endpoint_test PRIVATE -fno-fast-math)
add_executable(anchor_managed_planner_test ${ANCHOR_CORE}/tests/test_managed_planner.cpp)
target_include_directories(anchor_managed_planner_test PRIVATE ${ANCHOR_CORE}/include ${ANCHOR_GLOG_INCLUDE_DIR})
target_link_libraries(anchor_managed_planner_test PRIVATE ${ANCHOR_ZMQ_LIBRARY}
    ${ANCHOR_GLOG_LIBRARY} ${ANCHOR_GFLAGS_LIBRARY} Threads::Threads)
target_compile_options(anchor_managed_planner_test PRIVATE -UNDEBUG -fno-fast-math)
add_executable(anchor_state_logger_history_test ${ANCHOR_CORE}/tests/test_state_logger_history.cpp
    ${ANCHOR_CORE}/src/state_logger.cpp ${ANCHOR_CORE}/src/file_sink.cpp)
target_include_directories(anchor_state_logger_history_test PRIVATE ${ANCHOR_CORE}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(anchor_state_logger_history_test PRIVATE Threads::Threads)
target_compile_options(anchor_state_logger_history_test PRIVATE -UNDEBUG -fno-fast-math)
foreach(test_target anchor_managed_planner_test anchor_deployment_control_test anchor_motor_command_safety_test anchor_managed_zmq_endpoint_test anchor_state_logger_history_test)
  set_target_properties(${test_target} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release")
  add_test(NAME ${test_target} COMMAND ${test_target})
endforeach()
set(ANCHOR_OFFLINE_SOURCES offline_policy.cpp ${ANCHOR_CORE}/src/fk.cpp
    ${ANCHOR_CORE}/src/sparse_observation.cpp ${ANCHOR_CORE}/src/state_logger.cpp
    ${ANCHOR_CORE}/src/file_sink.cpp)
add_executable(anchor_offline_policy ${ANCHOR_OFFLINE_SOURCES})
target_include_directories(anchor_offline_policy PRIVATE ${ANCHOR_CORE}/include ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(anchor_offline_policy PRIVATE onnxruntime::onnxruntime)
target_compile_options(anchor_offline_policy PRIVATE -fno-fast-math)
set_target_properties(anchor_offline_policy PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release")
# Build the identical observation/command path against production engines.
if(ANCHOR_BUILD_PRODUCTION)
  add_executable(anchor_offline_policy_trt ${ANCHOR_OFFLINE_SOURCES})
  target_compile_definitions(anchor_offline_policy_trt PRIVATE ANCHOR_OFFLINE_TRT=1)
  target_include_directories(anchor_offline_policy_trt PRIVATE ${ANCHOR_CORE}/include
      ${PROJECT_SOURCE_DIR}/src ${TensorRT_INCLUDE_DIRS})
  target_link_libraries(anchor_offline_policy_trt PRIVATE TRTInference
      onnxruntime::onnxruntime CUDA::cudart)
  target_compile_options(anchor_offline_policy_trt PRIVATE -fno-fast-math)
  set_target_properties(anchor_offline_policy_trt PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/target/release")
endif()

find_package(Eigen3 REQUIRED)
foreach(planner_case reference_cycle translation_cycle translation_input turn_reference turn_input progress_retiming tuning keys)
  add_executable(anchor_planner_${planner_case}_test ${ANCHOR_CORE}/tests/test_planner_${planner_case}.cpp)
  target_include_directories(anchor_planner_${planner_case}_test PRIVATE ${ANCHOR_CORE}/include ${ANCHOR_GLOG_INCLUDE_DIR})
  target_link_libraries(anchor_planner_${planner_case}_test PRIVATE Eigen3::Eigen ${ANCHOR_GLOG_LIBRARY} ${ANCHOR_GFLAGS_LIBRARY} Threads::Threads)
  target_compile_options(anchor_planner_${planner_case}_test PRIVATE -UNDEBUG -fno-fast-math)
  add_test(NAME anchor_planner_${planner_case} COMMAND anchor_planner_${planner_case}_test)
endforeach()

add_executable(anchor_planner_idle_hold_test ${ANCHOR_CORE}/tests/test_planner_idle_hold.cpp
    ${ANCHOR_CORE}/src/fk.cpp ${ANCHOR_CORE}/src/sparse_observation.cpp)
target_include_directories(anchor_planner_idle_hold_test PRIVATE ${ANCHOR_CORE}/include)
target_link_libraries(anchor_planner_idle_hold_test PRIVATE Eigen3::Eigen)
target_compile_options(anchor_planner_idle_hold_test PRIVATE -UNDEBUG -fno-fast-math)
add_test(NAME anchor_planner_idle_hold_test COMMAND anchor_planner_idle_hold_test
    "${PROJECT_SOURCE_DIR}/../policy/anchor_1_release_v0/g1_29dof_validated_v1.xml")
