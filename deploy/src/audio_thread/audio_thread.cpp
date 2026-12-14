// Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
// Upstream file: gear_sonic_deploy/src/audio_thread/audio_thread.cpp
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
// Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
// Archon modifications: Apache-2.0; see LICENSE.

#include "audio_thread.hpp"
#include <chrono>
#include <iostream>

static const std::string PLANNER_MODE = "Planner mode";
static const std::string POSE_MODE = "Pose mode";
static const std::string WARNING_STREAMING_DATA_ABSENT = "Streaming data absent";
static const std::string WARNING_MOTOR_ERROR = "Motor error detected";
static const std::string WARNING_LOW_STATE_LATE = "ROBOT DATA LATE";

AudioThread::AudioThread():
  client_() {
  client_.Init();
  client_.SetTimeout(10.0f);
  client_.SetVolume(100);
  thread_ = std::jthread([this](std::stop_token st) { loop(st); });
}

void AudioThread::SetCommand(const AudioCommand& command) {
  std::lock_guard<std::mutex> lock(command_mutex_);
  std::string prev_tts = std::move(command_.tts_message);
  command_ = command;

  if (command_.tts_message.empty()) {
    // No new tts, keep pending
    command_.tts_message = std::move(prev_tts);
  } else if (!prev_tts.empty()) {
    // Both have tts, concatenate
    command_.tts_message = prev_tts + ". " + command_.tts_message;
  }
}

void AudioThread::loop(std::stop_token st) {
  while (!st.stop_requested()) {
    AudioCommand command;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      command = command_;
      // Clear one-shot TTS so it's only spoken once
      command_.tts_message.clear();
    }
    // Standalone release keeps all robot alarms enabled; no panel heartbeat.
    const AlarmGate::Decision decision =
        gate_.Update(command, false, std::chrono::steady_clock::now());
    if (decision.streaming_data_absent) {
      client_.TtsMaker(WARNING_STREAMING_DATA_ABSENT, 1);
    }
    if (decision.motor_error) {
      client_.TtsMaker(WARNING_MOTOR_ERROR, 1);
    }
    if (decision.tts_message) {
      client_.TtsMaker(command.tts_message, 1);
    }
    if (decision.high_temperature) {
      client_.TtsMaker(command.high_temperature_message, 1);
    }
    if (decision.low_state_late) {
      client_.TtsMaker(WARNING_LOW_STATE_LATE, 1);
    }

    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}
