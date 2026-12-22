#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""CPU source gate; no model, vendor SDK, CUDA, simulator or robot is required."""
import ast
from pathlib import Path
import subprocess
import sys
import unittest

from package_release import ROOT, approved_entries, audit_git_tracking


def main():
    entries = approved_entries(ROOT)
    audit_git_tracking(ROOT)
    for name, info in entries.items():
        if info["type"] != "file":
            continue
        if name.endswith(".py"):
            ast.parse((ROOT/name).read_bytes(), filename=name)
        elif name.endswith(".sh"):
            subprocess.run(["bash", "-n", str(ROOT/name)], check=True)
    sys.path[:0] = [str(ROOT), str(ROOT/"tests"), str(ROOT/"deploy/scripts")]
    names = ["test_prepare_dependencies", "test_prepare_lerobot", "test_unitree_remote",
             "test_docs_site", "test_fetch_resources", "test_download_resources", "test_release_launchers", "test_public_package", "test_clean_install", "test_optional_noitom",
             "test_deploy_launcher", "test_control_client", "test_compare_deploy_inference",
             "test_replay_deploy_capture", "test_robot_setup", "test_teleop", "test_offline_library",
             "test_planner_preparation", "test_prepare_planner_profile", "test_model_runtime_defaults", "test_feedback_recipe_v6", "test_feedback_recipe_v7", "test_require_cuda_graph",
             "test_deploy_policy.SelectionTests.test_unsupported_contract_is_rejected_by_all_python_entrypoints",
             "test_deploy_policy.SelectionTests.test_default_feedback_and_architecture_mismatch"]
    # These installed-runtime cases live in the complete PC test group. Keep the
    # source gate independent of robot resources, MuJoCo and the deployment venv.
    installed_runtime = {
        # Profile validation imports the full Torch-backed human mapper.
        "test_teleop.TeleopTests.test_operator_profile_requires_capture_and_complete_skeleton_before_launch",
        # This captures/validates SMPL-FK using the separately delivered rest-joint NPZ.
        "test_teleop.TeleopTests.test_manual_calibration_captures_operator_and_selects_matching_live_mode",
        "test_teleop.TeleopTests.test_bundled_profile_matches_current_smpl_fk_geometry",
        "test_robot_setup.RobotSetupTests.test_headless_import_does_not_require_pc_video_or_retarget_packages",
        "test_robot_setup.RobotSetupTests.test_sim_lock_matches_validated_physics_and_unitree_video_is_optional",
        "test_teleop.TeleopTests.test_isaac_keeps_virtual_environment_interpreter_symlink",
        "test_teleop.TeleopTests.test_missing_calibration_fails_before_controller_launch",
        "test_teleop.TeleopTests.test_planner_rollout_rejects_unsupported_speed_before_starting",
        "test_teleop.TeleopTests.test_planner_validation_requires_resources_but_not_pico_calibration",
        "test_teleop.TeleopTests.test_hybrid_offline_acceptance_needs_resources_but_not_operator_calibration",
    }
    def source_cases(tests):
        for test in tests:
            if isinstance(test, unittest.TestSuite):
                yield from source_cases(test)
            elif test.id() not in installed_runtime:
                yield test
    suite = unittest.TestSuite(source_cases(unittest.defaultTestLoader.loadTestsFromNames(names)))
    suite.addTests(unittest.defaultTestLoader.discover(
        str(ROOT/"deploy/src/g1/g1_deploy_onnx_ref/tests"), pattern="test_*_cpu.py"))
    suite.addTests(unittest.TestLoader().discover(
        str(ROOT/"deploy/src/TRTInference"), pattern="test_copy178_cpu.py"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("Installed-runtime cases (run separately): " + ", ".join(sorted(installed_runtime)))
    print("EXCLUDED: model/native fixtures, GPU/TensorRT, MuJoCo/Isaac, LeRobot integration, real hardware. "
          "Run the separate groups in docs/validation.md.")
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
