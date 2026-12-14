// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.

#pragma once
// AudioThread 的输入报文。单独一个头文件是为了不带 unitree SDK 的依赖 ——
// 报警门（alarm_gate.hpp）只对这些标志位做判断，因此可以在没有机器人、没有音频
// 服务的机器上编译和测试。

#include <string>

struct AudioCommand {
  bool streaming_data_absent = false;
  bool motor_error = false;
  bool low_state_late = false;
  std::string tts_message;  // One-shot TTS message (spoken once when non-empty)
  bool high_temperature = false;             // Continuous warning while true
  std::string high_temperature_message;      // Spoken every poll while high_temperature is true
};
