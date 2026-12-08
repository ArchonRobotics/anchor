# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic_deploy/src/audio_thread/CMakeLists.txt
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.

add_library(audio_thread audio_thread.cpp)
target_include_directories(audio_thread PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(audio_thread PRIVATE unitree_sdk2)
