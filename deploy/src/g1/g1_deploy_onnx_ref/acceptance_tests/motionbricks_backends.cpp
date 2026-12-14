// Copyright (c) 2026 Archon Robotics.
// License: Apache-2.0; see LICENSE.
// Planner integration provenance and MotionBricks third-party terms: see NOTICE.

#include "locomotion_planner_motionbricks.hpp"
#include <filesystem>

// Identical inputs for both backends, including contexts produced by earlier ORT
// predictions. Compare RAW outputs before smoothing/endpoint correction can hide errors.
int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::cerr << "Usage: motionbricks_backend_acceptance MODEL.onnx OUTPUT_DIR [REFERENCE.onnx]\n";
    return 1;
  }
  std::string reference_path = argv[1];
  bool has_reference = false;
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--", 0) != 0 && !has_reference) { reference_path = arg; has_reference = true; }
    else { std::cerr << "Invalid acceptance argument: " << arg << std::endl; return 1; }
  }
  std::filesystem::create_directories(argv[2]);
  PlannerConfig c;
  c.version = 0;
  c.model_path = argv[1];
  c.tuning = PlannerTuning::Load(c.model_path + ".tuning.json");
  c.motion_look_ahead_steps = c.tuning.look_ahead_frames;
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "motionbricks_backends");
  Ort::AllocatorWithDefaultOptions alloc;
  PlannerConfig reference = c;
  reference.model_path = reference_path;
  LocomotionPlannerMotionBricks ort(env, alloc, reference), trt(env, alloc, c, true);
  nlohmann::json cases = nlohmann::json::array();
  bool passed = true;
  double max_raw = 0, max_processed = 0, max_contacts = 0;
  std::vector<float> raw_ort, raw_trt, processed_ort, processed_trt;
  auto compare = [&](const std::string& name, double ort_ms, double trt_ms) {
    double raw = 0, processed = 0, contact = 0;
    bool finite = true;
    for (size_t i = 0; i < ort.GetRawQpos().size(); ++i) {
      finite &= std::isfinite(ort.GetRawQpos()[i]) && std::isfinite(trt.GetRawQpos()[i]);
      raw = std::max(raw, double(std::abs(ort.GetRawQpos()[i] - trt.GetRawQpos()[i])));
    }
    for (int i = 0; i < 37 * 36; ++i) {
      finite &= std::isfinite(ort.GetMujocoQposBuffer()[i]) && std::isfinite(trt.GetMujocoQposBuffer()[i]);
      processed = std::max(processed, double(std::abs(ort.GetMujocoQposBuffer()[i] - trt.GetMujocoQposBuffer()[i])));
    }
    for (size_t i = 0; i < ort.GetRawContacts().size(); ++i) {
      finite &= std::isfinite(ort.GetRawContacts()[i]) && std::isfinite(trt.GetRawContacts()[i]);
      contact = std::max(contact, double(std::abs(ort.GetRawContacts()[i] - trt.GetRawContacts()[i])));
    }
    const bool same_inputs = ort.GetBackendContext() == trt.GetBackendContext() &&
                             ort.GetBackendTarget() == trt.GetBackendTarget();
    const bool ok = finite && same_inputs && raw <= .001 && processed <= .001 && contact <= .01 &&
                    ort.GetRawTokenCount() == trt.GetRawTokenCount();
    passed &= ok;
    max_raw = std::max(max_raw, raw);
    max_processed = std::max(max_processed, processed);
    max_contacts = std::max(max_contacts, contact);
    cases.push_back({{"name", name}, {"passed", ok}, {"finite", finite},
        {"same_pose_inputs", same_inputs}, {"raw_max_abs", raw},
        {"processed_max_abs", processed}, {"contacts_max_abs", contact}, {"ort_ms", ort_ms}, {"trt_ms", trt_ms}});
    if (!ok) {
      const nlohmann::json inputs = {{"case", name},
          {"ort_context", ort.GetBackendContext()}, {"trt_context", trt.GetBackendContext()},
          {"ort_target", ort.GetBackendTarget()}, {"trt_target", trt.GetBackendTarget()},
          {"ort_token_count", ort.GetRawTokenCount()}, {"trt_token_count", trt.GetRawTokenCount()}};
      std::ofstream(std::string(argv[2]) + "/failed_inputs_" + std::to_string(cases.size()-1) + ".json")
          << inputs.dump(2) << '\n';
    }
    raw_ort.insert(raw_ort.end(), ort.GetRawQpos().begin(), ort.GetRawQpos().end());
    raw_trt.insert(raw_trt.end(), trt.GetRawQpos().begin(), trt.GetRawQpos().end());
    processed_ort.insert(processed_ort.end(), ort.GetMujocoQposBuffer(), ort.GetMujocoQposBuffer() + 37 * 36);
    processed_trt.insert(processed_trt.end(), trt.GetMujocoQposBuffer(), trt.GetMujocoQposBuffer() + 37 * 36);
    std::cout << name << " raw=" << raw << " processed=" << processed << " ms=" << ort_ms << "/" << trt_ms << std::endl;
  };
  auto infer = [](auto& planner) {
    const auto start = std::chrono::steady_clock::now();
    planner.RunInference();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  for (int scenario = 0; scenario < 3; ++scenario) {
    auto joints = default_angles;
    const double yaw = scenario * .7;
    if (scenario == 2) { joints[13] = .1; joints[15] += .2; joints[25] += .3; }
    const std::array<double, 4> quaternion = {std::cos(yaw / 2), 0, 0, std::sin(yaw / 2)};
    if (!ort.Initialize(quaternion, joints) || !trt.Initialize(quaternion, joints)) return 2;
    compare("initialize_" + std::to_string(scenario), 0, 0);
    std::array<float, 144> initial;
    std::copy_n(ort.GetContextBuffer(), 144, initial.begin());
    for (int direction = 0; direction < 5; ++direction) {
      std::array<float, 144> context = initial;
      for (int step = 0; step < 8; ++step) {
        const int mode = step == 7 || direction == 0 ? 0 : (step == 6 ? 2 : 1);
        const float speed = step == 6 ? .8f : (step == 5 ? .3f : (step == 4 ? .5f : .2f));
        Eigen::Vector3f movement = Eigen::Vector3f::Zero();
        if (direction) movement[direction > 2 ? 1 : 0] = direction == 2 || direction == 4 ? -1 : 1;
        movement = Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()) * movement;
        for (auto* planner : {&ort, &trt}) {
          std::copy(context.begin(), context.end(), planner->GetContextBuffer());
          planner->UpdateInputTensors(mode, speed, -1, {movement.x(), movement.y(), 0},
              {float(std::cos(yaw)), float(std::sin(yaw)), 0}, 0);
        }
        const auto ort_ms = infer(ort), trt_ms = infer(trt);
        compare(std::to_string(scenario) + "/" + std::to_string(direction) + "/" + std::to_string(step), ort_ms, trt_ms);
        std::copy_n(ort.GetMujocoQposBuffer() + 27 * 36, 144, context.begin());
      }
    }
  }
  // Exercise optional continuous-turn conditioning, both directions across
  // +/-pi, including the transition back to the unchanged stopped branch.
  for (double sign : {-1., 1.}) for (double speed : {0., .5}) {
    double yaw = sign*3.1;
    const std::array<double,4> quaternion={std::cos(yaw/2),0,0,std::sin(yaw/2)};
    if (!ort.Initialize(quaternion,default_angles) || !trt.Initialize(quaternion,default_angles)) return 2;
    std::array<float,144> context;
    std::copy_n(ort.GetContextBuffer(),144,context.begin());
    for (auto* planner : {&ort,&trt})
      planner->ObserveCommandHeading({std::cos(yaw),std::sin(yaw),0},.1);
    for (int step=0;step<8;++step) {
      for (int tick=0;tick<4;++tick) {
        if(step<7) yaw+=sign*.05;
        for(auto* planner : {&ort,&trt})
          planner->ObserveCommandHeading({std::cos(yaw),std::sin(yaw),0},.1);
      }
      const double v=step<7 ? speed : 0.;
      for(auto* planner : {&ort,&trt}) {
        std::copy(context.begin(),context.end(),planner->GetContextBuffer());
        planner->UpdateInputTensors(v>0 ? 1 : 0,v,-1,
            {float(v>0 ? std::cos(yaw) : 0),float(v>0 ? std::sin(yaw) : 0),0},
            {float(std::cos(yaw)),float(std::sin(yaw)),0},0);
      }
      const auto ort_ms=infer(ort),trt_ms=infer(trt);
      compare("turn/"+std::to_string(sign)+"/"+std::to_string(speed)+"/"+std::to_string(step),ort_ms,trt_ms);
      std::copy_n(ort.GetMujocoQposBuffer()+15*36,144,context.begin());
    }
  }
  const std::string out = argv[2];
  cnpy::npy_save(out + "/raw_ort.npy", raw_ort.data(), {cases.size(), 64, 36}, "w");
  cnpy::npy_save(out + "/raw_trt.npy", raw_trt.data(), {cases.size(), 64, 36}, "w");
  cnpy::npy_save(out + "/processed_ort.npy", processed_ort.data(), {cases.size(), 37, 36}, "w");
  cnpy::npy_save(out + "/processed_trt.npy", processed_trt.data(), {cases.size(), 37, 36}, "w");
  const nlohmann::json report = {{"passed", passed}, {"raw_max_abs", max_raw},
      {"tensorrt_compiled",NV_TENSORRT_VERSION},{"tensorrt_loaded",getInferLibVersion()},
      {"processed_max_abs", max_processed}, {"contacts_max_abs", max_contacts},
      {"qpos_atol", .001}, {"contacts_atol", .01}, {"cases", cases}};
  std::ofstream(out + "/comparison.json") << report.dump(2) << '\n';
  std::cout << (passed ? "PASS" : "FAIL") << " cases=" << cases.size()
            << " raw_max_abs=" << max_raw << std::endl;
  return passed ? 0 : 3;
}
