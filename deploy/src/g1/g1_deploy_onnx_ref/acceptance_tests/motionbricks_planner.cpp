// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
// Planner integration provenance and MotionBricks third-party terms: see NOTICE.

#include "locomotion_planner_motionbricks.hpp"
#include <filesystem>

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage: motionbricks_planner_acceptance MODEL.onnx OUTPUT_DIR [tensorrt]\n";
    return 1;
  }
  std::filesystem::create_directories(argv[2]);
  PlannerConfig c;
  c.version = 0;
  c.model_path = argv[1];
  c.tuning = PlannerTuning::Load(c.model_path + ".tuning.json");
  c.motion_look_ahead_steps = c.tuning.look_ahead_frames;
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "motionbricks_probe");
  Ort::AllocatorWithDefaultOptions alloc;
  LocomotionPlannerMotionBricks p(env, alloc, c, argc == 4 && std::string(argv[3]) == "tensorrt");
  if (!p.Initialize({1., 0., 0., 0.}, default_angles)) return 2;
  std::array<float, 144> original;
  std::copy_n(p.GetContextBuffer(), 144, original.begin());
  std::array<float, 1332> idle;
  std::copy_n(p.GetMujocoQposBuffer(), 1332, idle.begin());
  for (int d = 0; d < 5; ++d) {
    std::copy(original.begin(), original.end(), p.GetContextBuffer());
    std::array<float, 3> movement = {0, 0, 0};
    if (d) movement[(d > 2) ? 1 : 0] = (d == 2 || d == 4) ? -1 : 1;
    p.UpdateInputTensors(d ? 1 : 0, .3, -1, movement, {1, 0, 0}, 0);
    auto start = std::chrono::steady_clock::now();
    p.RunInference();
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    if (p.GetNumPredFrames() != 37) return 3;
    const float* q = p.GetMujocoQposBuffer();
    for (int i = 0; i < 144; ++i)
      if (std::abs(q[i] - original[i]) > 1e-5) return 4;
    for (int i = 0; i < 37 * 36; ++i)
      if (!std::isfinite(q[i])) return 5;
    for (int f = 0; f < 37; ++f) {
      float norm = 0;
      for (int j = 3; j < 7; ++j) norm += q[f * 36 + j] * q[f * 36 + j];
      if (std::abs(norm - 1) > 1e-4) return 6;
    }
    cnpy::npy_save(std::string(argv[2]) + "/probe_" + std::to_string(d) + ".npy", q, {37, 36}, "w");
    std::cout << "PROBE dir=" << d << " us=" << us << " end_xy=" << q[36 * 36] << "," << q[36 * 36 + 1] << std::endl;
  }
  if (!p.Initialize({1., 0., 0., 0.}, default_angles)) return 7;
  for (int i = 0; i < 1332; ++i)
    if (std::abs(p.GetMujocoQposBuffer()[i] - idle[i]) > 1e-5) return 8;
  // A rotated context/command should produce the rotated trajectory.
  for (const auto& movement : std::array<std::array<float, 3>, 4>{{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}}) {
    std::copy(original.begin(), original.end(), p.GetContextBuffer());
    std::array<float, 1332> forward;
    p.UpdateInputTensors(1, .2, -1, movement, {1, 0, 0}, 0);
    p.RunInference();
    std::copy_n(p.GetMujocoQposBuffer(), 1332, forward.begin());
    constexpr float yaw = .7f;
    Eigen::Quaternionf rotation(Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()));
    std::copy(original.begin(), original.end(), p.GetContextBuffer());
    for (int f = 0; f < 4; ++f) {
      float* q = p.GetContextBuffer() + 36 * f;
      Eigen::Vector3f pos = rotation * Eigen::Vector3f(q[0], q[1], q[2]);
      Eigen::Quaternionf quat = rotation * Eigen::Quaternionf(q[3], q[4], q[5], q[6]);
      for (int j = 0; j < 3; ++j) q[j] = pos[j];
      q[3] = quat.w();
      q[4] = quat.x();
      q[5] = quat.y();
      q[6] = quat.z();
    }
    const auto rotated_movement = rotation * Eigen::Vector3f(movement[0], movement[1], 0);
    p.UpdateInputTensors(1, .2, -1, {rotated_movement.x(), rotated_movement.y(), 0},
                         {std::cos(yaw), std::sin(yaw), 0}, 0);
    p.RunInference();
    for (int f = 0; f < 37; ++f) {
      const float* q = p.GetMujocoQposBuffer() + 36 * f;
      const float* ref = forward.data() + 36 * f;
      Eigen::Vector3f pos = rotation * Eigen::Vector3f(ref[0], ref[1], ref[2]);
      if ((pos - Eigen::Vector3f(q[0], q[1], q[2])).norm() > .001) return 9;
      for (int j = 7; j < 36; ++j)
        if (std::abs(q[j] - ref[j]) > .001) return 10;
    }
  }
  // Unsupported action modes must not inherit a moving command.
  std::copy(original.begin(), original.end(), p.GetContextBuffer());
  p.UpdateInputTensors(11, .8, -1, {1, 0, 0}, {1, 0, 0}, 0);
  p.RunInference();
  if (p.GetModeValue() != 0 || std::abs(p.GetMujocoQposBuffer()[36 * 36]) > 1e-5) return 11;
  // A tilted/asymmetric measured startup pose must remain the first context;
  // a configured neutral target should remove, not retain, its lateral bias.
  auto asymmetric = default_angles;
  asymmetric[13] = .1;
  asymmetric[15] += .2;
  asymmetric[25] += .3;
  if (!p.Initialize({1., 0., 0., 0.}, asymmetric)) return 12;
  for (int j = 0; j < 29; ++j)
    if (std::abs(p.GetMujocoQposBuffer()[7 + j] - asymmetric[j]) > 1e-5) return 13;
  std::ifstream profile(c.model_path + ".locomotion.json");
  if (profile && nlohmann::json::parse(profile).value("symmetric_standing_pose", false)) {
    const float* end = p.GetMujocoQposBuffer() + 36 * 36 + 7;
    if (std::abs(end[13]) > 1e-5 || std::abs(end[15] - end[22]) > 1e-5 ||
        std::abs(end[18] - end[25]) > 1e-5) return 14;
  }
  cnpy::npy_save(std::string(argv[2]) + "/asymmetric_idle.npy", p.GetMujocoQposBuffer(), {37, 36}, "w");
  std::cout << "PROBE PASS yaw equivariance, unsupported-mode stop; boundary timing, quaternion norms, four "
               "directions, reinitialization, asymmetric startup transition"
            << std::endl;
}
