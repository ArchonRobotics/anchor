# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

# Standalone CPU contract target; no deployment/CUDA/DDS dependencies.
cmake_minimum_required(VERSION 3.14)
project(anchor_feedback_contract_cpu LANGUAGES CXX)

add_executable(feedback_diagnostics_cpu test_feedback_diagnostics_portable.cpp)
target_include_directories(feedback_diagnostics_cpu PRIVATE ../include)
target_compile_features(feedback_diagnostics_cpu PRIVATE cxx_std_20)
target_compile_options(feedback_diagnostics_cpu PRIVATE -O3 -ffast-math -UNDEBUG -Wall -Wextra -Werror)
enable_testing()
add_test(NAME feedback_diagnostics_cpu COMMAND feedback_diagnostics_cpu)

add_executable(planner_turn_input_cpu test_planner_turn_input.cpp)
target_include_directories(planner_turn_input_cpu PRIVATE ../include)
target_compile_features(planner_turn_input_cpu PRIVATE cxx_std_17)
target_compile_options(planner_turn_input_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror -fno-fast-math)
add_test(NAME planner_turn_input_cpu COMMAND planner_turn_input_cpu)

add_executable(planner_translation_input_cpu test_planner_translation_input.cpp)
target_include_directories(planner_translation_input_cpu PRIVATE ../include)
target_compile_features(planner_translation_input_cpu PRIVATE cxx_std_17)
target_compile_options(planner_translation_input_cpu PRIVATE -UNDEBUG -Wall -Wextra -Werror -fno-fast-math)
add_test(NAME planner_translation_input_cpu COMMAND planner_translation_input_cpu)

# Explicit opt-in: exercises the real msgpack/PUB path on localhost, no robot.
option(ANCHOR_TEST_ZMQ_WIRE "Build and run the localhost policy-state publisher test" OFF)
if(ANCHOR_TEST_ZMQ_WIRE)
  find_package(Threads REQUIRED)
  find_library(ZMQ_LIBRARY zmq REQUIRED)
  add_executable(policy_state_zmq_cpu test_policy_state_zmq.cpp ../src/state_logger.cpp ../src/file_sink.cpp)
  target_include_directories(policy_state_zmq_cpu PRIVATE ../include)
  target_compile_features(policy_state_zmq_cpu PRIVATE cxx_std_20)
  target_compile_options(policy_state_zmq_cpu PRIVATE -UNDEBUG)
  target_link_libraries(policy_state_zmq_cpu PRIVATE ${ZMQ_LIBRARY} Threads::Threads)
  add_test(NAME policy_state_zmq_cpu COMMAND policy_state_zmq_cpu)
endif()
