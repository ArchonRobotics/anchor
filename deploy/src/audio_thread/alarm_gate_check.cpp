// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

// alarm_gate.hpp 的离线判分：把一整条时间线喂给报警门，逐拍核对该不该出声。
//
// 存在的理由：真正出声要机器人的音频服务，而这里所有值得出错的地方都在"该不该
// 出声"里 —— 静音期间冒出来的故障有没有被吞掉、解除静音会不会漏播、一次性播报
// 有没有被开关误伤。本文件可以独立编译运行。
//
// 手动运行：
//   g++ -std=c++20 -I deploy/src/audio_thread \
//       -o /tmp/alarm_gate_check deploy/src/audio_thread/alarm_gate_check.cpp
//   /tmp/alarm_gate_check   # 全过打印 [PASS] 若干行并返回 0

#include "alarm_gate.hpp"

#include <chrono>
#include <cstdio>
#include <string>

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
  std::printf("%s %s\n", condition ? "[PASS]" : "[FAIL]", what.c_str());
  if (!condition) {
    ++failures;
  }
}

using Clock = std::chrono::steady_clock;

AudioCommand StreamingAbsent() {
  AudioCommand command;
  command.streaming_data_absent = true;
  return command;
}

AudioCommand HighTemp() {
  AudioCommand command;
  command.high_temperature = true;
  command.high_temperature_message = "Warning! High temperature at Right Knee";
  return command;
}

}  // namespace

int main() {
  const Clock::time_point t0 = Clock::time_point{} + std::chrono::hours(1);

  // 1. 未静音：上升沿播一次，持续存在不重复。
  {
    AlarmGate gate;
    Check(gate.Update(StreamingAbsent(), false, t0).streaming_data_absent,
          "报警开启：数据流中断上升沿播一次");
    Check(!gate.Update(StreamingAbsent(), false, t0).streaming_data_absent,
          "报警开启：故障持续不重复播");
  }

  // 2. 静音：四条报警一条都不出声。
  {
    AlarmGate gate;
    AudioCommand all;
    all.streaming_data_absent = all.motor_error = all.low_state_late = true;
    all.high_temperature = true;
    all.high_temperature_message = "Warning! High temperature at Waist Roll";
    const AlarmGate::Decision d = gate.Update(all, true, t0);
    Check(!d.streaming_data_absent && !d.motor_error && !d.low_state_late &&
              !d.high_temperature,
          "静音：数据流中断/电机报错/状态延迟/高温全部不出声");
    Check(d.muted && d.mute_changed, "静音：跳变那一拍报告 mute_changed");
    Check(!gate.Update(all, true, t0).mute_changed,
          "静音：之后各拍不再重复报告跳变");
  }

  // 3. 静音期间冒出来的故障，解除静音后立刻补播（且只补一次）。
  {
    AlarmGate gate;
    gate.Update(AudioCommand{}, false, t0);          // 一切正常
    gate.Update(StreamingAbsent(), true, t0);        // 静音期间断流
    const AlarmGate::Decision resumed = gate.Update(StreamingAbsent(), false, t0);
    Check(resumed.streaming_data_absent, "解除静音：仍然存在的故障立刻补播");
    Check(!gate.Update(StreamingAbsent(), false, t0).streaming_data_absent,
          "解除静音：补播之后不重复");
  }

  // 4. 静音期间出现又消失的故障，解除后不该凭空播一条。
  {
    AlarmGate gate;
    gate.Update(StreamingAbsent(), true, t0);   // 静音里断流
    gate.Update(AudioCommand{}, true, t0);      // 静音里恢复
    Check(!gate.Update(AudioCommand{}, false, t0).streaming_data_absent,
          "解除静音：静音期间已恢复的故障不补播");
  }

  // 5. 高温冷却：未静音时按 kHighTempInterval 限速；静音期间不推进冷却，
  //    所以解除静音那一拍立刻播。
  {
    AlarmGate gate;
    Check(gate.Update(HighTemp(), false, t0).high_temperature,
          "高温：第一次立刻播");
    Check(!gate.Update(HighTemp(), false, t0 + std::chrono::seconds(1)).high_temperature,
          "高温：冷却间隔内不重复");
    Check(gate.Update(HighTemp(), false, t0 + AlarmGate::kHighTempInterval).high_temperature,
          "高温：过了冷却间隔再播");
  }
  {
    AlarmGate gate;
    Check(!gate.Update(HighTemp(), true, t0).high_temperature, "高温：静音不播");
    Check(gate.Update(HighTemp(), false, t0 + std::chrono::milliseconds(100))
              .high_temperature,
          "高温：解除静音立刻播（静音期间不推进冷却）");
  }

  // 6. 一次性播报通道不受开关影响 —— 静音关的是报警，不是语音本身。
  {
    AlarmGate gate;
    AudioCommand preset;
    preset.tts_message = "Hottest motors: Right Knee 71";
    Check(gate.Update(preset, true, t0).tts_message,
          "静音：一次性播报（温度报告 / 预设语音）照常出声");
    Check(!gate.Update(AudioCommand{}, true, t0).tts_message,
          "静音：没有一次性播报时不出声");
  }

  std::printf("%s (%d failed)\n", failures == 0 ? "ALL PASS" : "FAILURES", failures);
  return failures == 0 ? 0 : 1;
}
