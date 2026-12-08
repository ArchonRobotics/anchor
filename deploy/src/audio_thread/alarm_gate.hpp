// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// 报警门：决定这一拍哪些报警该出声。
//
// 从 AudioThread 里拆出来的理由很直接 —— "出声"需要机器人的音频服务，"该不该
// 出声"不需要，拆开之后后者可以在任何机器上离线判分（alarm_gate_check.cpp）。
//
// 两条不显然的行为，都是静音开关带来的：
//   * 解除静音时清掉边沿锁：静音期间发生的故障一次都没播过，清锁之后只要故障
//     这一拍还在，上升沿判断就会补播一次；反过来，静音期间"出现又消失"的故障
//     在清锁那一拍并不成立，所以也不会凭空补播一条。
//   * 一次性 tts_message 通道永远放行：静音关的是"报警"，不是语音本身 ——
//     F 键的温度报告、以及后续的预设语音播报都走这条通道。

#include <chrono>

#include "audio_command.hpp"

class AlarmGate {
 public:
  // 这一拍要播什么。调用方只负责把对应的话交给 TtsMaker。
  struct Decision {
    bool streaming_data_absent = false;
    bool motor_error = false;
    bool low_state_late = false;
    bool high_temperature = false;
    bool tts_message = false;   // 一次性播报，不受静音开关影响
    bool muted = false;         // 这一拍的开关状态
    bool mute_changed = false;  // 开关刚跳变（调用方据此打一行日志）
  };

  // 高温是持续报警，用冷却间隔限速（其余三条是上升沿触发，天然只播一次）。
  static constexpr std::chrono::seconds kHighTempInterval{5};

  Decision Update(const AudioCommand& command, bool muted,
                  std::chrono::steady_clock::time_point now) {
    Decision decision;
    decision.muted = muted;
    decision.mute_changed = (muted != muted_last_);
    if (decision.mute_changed && !muted) {
      last_ = AudioCommand{};
    }
    muted_last_ = muted;

    if (!muted) {
      decision.streaming_data_absent =
          command.streaming_data_absent && !last_.streaming_data_absent;
      decision.motor_error = command.motor_error && !last_.motor_error;
      decision.low_state_late = command.low_state_late && !last_.low_state_late;
      if (command.high_temperature && !command.high_temperature_message.empty() &&
          now - last_high_temp_tts_ >= kHighTempInterval) {
        decision.high_temperature = true;
        last_high_temp_tts_ = now;
      }
    }
    // 边沿锁无条件跟着当前状态走。静音期间这一步其实观察不到（那一段一条都不
    // 播，解除静音时又整体清锁），不加分支是为了少一处只在某些拍才成立的状态。
    last_ = command;

    decision.tts_message = !command.tts_message.empty();
    return decision;
  }

 private:
  AudioCommand last_{};
  bool muted_last_ = false;
  // 默认构造 = epoch：第一次高温立刻播，不用先等一个冷却间隔。
  std::chrono::steady_clock::time_point last_high_temp_tts_{};
};
