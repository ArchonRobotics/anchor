# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Launcher argument/ordering checks with fake tools; no controller or SDK starts."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DeployLauncherTests(unittest.TestCase):
    def test_selected_recipe_reaches_both_validation_and_controller(self):
        for recipe in ("feedback_diagnostics_batch1_opt1_r1", "feedback_debug178_batch1_opt1_r1", "feedback_copy178_batch1_opt1_r1"):
            for args in (("--feedback-decoder-recipe", recipe), (f"--feedback-decoder-recipe={recipe}",)):
                result, calls = self.launch("sim", *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                for options in (calls[1][1], calls[-1][1]):
                    self.assertEqual(options.count("--feedback-decoder-recipe"), 1)
                    self.assertEqual(options[options.index("--feedback-decoder-recipe")+1], recipe)
        for args in (("--feedback-decoder-recipe",), ("--feedback-decoder-recipe=",),
                     ("--feedback-decoder-recipe", "invalid")):
            result, calls = self.launch("sim", *args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(calls, [])

    def test_identity_default_reaches_validator_and_controller(self):
        for options, expected in (((), "feedback_copy178_batch1_opt1_r1"),
                                  (("--checkpoint", "policy/custom-feedback"), "feedback_diagnostics_batch1_opt1_r1")):
            result, calls = self.launch("sim", *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            for arguments in (calls[1][1], calls[-1][1]):
                self.assertEqual(arguments[arguments.index("--feedback-decoder-recipe") + 1], expected)

    def test_validate_only_never_runs_controller_or_realtime_scheduler(self):
        for mode in (("sim",), ("real", "eth_robot")):
            result, calls = self.launch(*mode, "--validate-only")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("controller_started=false", result.stderr)
            self.assertTrue(any("validate_feedback_engine.py" in str(c) for c in calls))
            self.assertTrue(any("bind_feedback_runtime.py" in str(c) for c in calls))
            self.assertFalse(any(c[0] in ("chrt", "anchor_g1_controller") for c in calls))
            result, calls = self.launch(*mode, "--validate-only", fail_validation=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(any("bind_feedback_runtime.py" in str(c) for c in calls))
            self.assertFalse(any(c[0] in ("chrt", "anchor_g1_controller") for c in calls))

    def launch(self, *args, fail_validation=False, fail_realtime=False, fail_planner=False):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project = folder / "release"
            target = project / "deploy/target/release"
            target.mkdir(parents=True)
            (project / ".deps/tensorrt/lib").mkdir(parents=True)
            commands = folder / "bin"
            commands.mkdir()
            shutil.copyfile(ROOT / "deploy/deploy.sh", project / "deploy/deploy.sh")
            scripts = project / "deploy/scripts"
            scripts.mkdir()
            for name in ("select_policy.py", "bind_feedback_runtime.py", "model_runtime_defaults.py", "validate_feedback_engine.py"):
                shutil.copyfile(ROOT / "deploy/scripts" / name, scripts / name)
            for name, contract in (("policy/anchor_1_release_v0", "deployment_contract: anchor_feedback_v1\nerror_source: reference\n"),
                                   ("policy/custom-feedback", "deployment_contract: anchor_feedback_v1\nerror_source: reference\n"),
                                   ("custom models", "")):
                models = project / name
                models.mkdir(parents=True)
                (models / "observation_config.yaml").write_text(contract)
                if contract:
                    diagnostics = json.loads((ROOT / "policy/anchor_1_release_v0/model_manifest.json").read_text())["feedback_diagnostics"]
                    (models / "feedback_contract.json").write_text(json.dumps({"feedback_diagnostics": diagnostics}))
                for role in ("encoder", "decoder"):
                    (models / (f"{role}.onnx" if contract else f"model_step_000042_{role}.onnx")).write_bytes(name.encode())
            (project / "config").mkdir()
            names = ("encoder.onnx", "decoder.onnx", "feedback_contract.json")
            identity = {name: hashlib.sha256((project / "policy/anchor_1_release_v0" / name).read_bytes()).hexdigest() for name in names}
            (project / "config/model_runtime_defaults.json").write_text(json.dumps({"schema": "anchor_model_runtime_defaults_v1", "profiles": [{"model": "fixture", "sha256": identity, "decoder_recipe": "feedback_copy178_batch1_opt1_r1"}]}))
            for suffix in ("", ".targets.npy", ".locomotion.json", ".tuning.json"):
                (project / ("planner.onnx" + suffix)).touch()
            trace = folder / "calls.jsonl"
            recorder = (
                f"#!{sys.executable}\n"
                "import json,os,sys\n"
                "from pathlib import Path\n"
                "if not any('model_runtime_defaults.py' in arg for arg in sys.argv):\n"
                " with open(os.environ['LAUNCHER_TEST_TRACE'], 'a') as output:\n"
                "  output.write(json.dumps([Path(sys.argv[0]).name, sys.argv[1:]])+'\\n')\n"
            )
            tools = {
                commands / "python": recorder + (
                    "if any(name in sys.argv[1] for name in ('select_policy.py', 'model_runtime_defaults.py')):\n"
                    " import runpy\n"
                    " sys.path.insert(0,str(Path(sys.argv[1]).parent))\n"
                    " sys.argv=sys.argv[1:]\n"
                    " runpy.run_path(sys.argv[0],run_name='__main__')\n"
                    " sys.exit(0)\n"
                    "if 'validate_feedback_engine.py' in sys.argv[1]:\n"
                    " sys.exit(int(os.environ['LAUNCHER_TEST_VALIDATION_FAILURE']))\n"
                    "assert 'bind_feedback_runtime.py' in sys.argv[1]\n"
                    "print('/unused/bound-runtime.yaml')\n"
                ),
                commands / "chrt": recorder + (
                    "if os.environ['LAUNCHER_TEST_REALTIME_FAILURE']=='1': sys.exit(77)\n"
                    "assert sys.argv[1:3]==['-f','10']\n"
                    "os.execv(sys.argv[3],sys.argv[3:])\n"
                ),
                target / "anchor_g1_controller": recorder,
                target / "motionbricks_backend_acceptance": recorder + f"sys.exit({int(fail_planner)})\n",
                target / "motionbricks_planner_acceptance": recorder + f"sys.exit({int(fail_planner)})\n",
            }
            for path, text in tools.items():
                path.write_text(text)
                path.chmod(0o755)
            env = dict(os.environ, PATH=f"{commands}:{os.environ['PATH']}",
                       ANCHOR_PYTHON=str(commands / "python"),
                       TensorRT_ROOT=str(project / ".deps/tensorrt"),
                       LAUNCHER_TEST_TRACE=str(trace),
                       LAUNCHER_TEST_VALIDATION_FAILURE=str(int(fail_validation)),
                       LAUNCHER_TEST_REALTIME_FAILURE=str(int(fail_realtime)))
            result = subprocess.run(["bash", str(project / "deploy/deploy.sh"), *args],
                                    cwd=project, env=env, text=True, capture_output=True, timeout=10)
            calls = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
            return result, calls

    def test_planner_gate_precedes_controller_and_failure_stops_launch(self):
        for backend, runner in (("motionbricks-tensorrt", "motionbricks_backend_acceptance"),
                                ("motionbricks-onnxruntime", "motionbricks_planner_acceptance")):
            for fail in (False, True):
                result, calls = self.launch("sim", "--controller-mode=planner", "--planner-file=planner.onnx",
                                            "--planner-backend", backend, fail_planner=fail)
                self.assertEqual(result.returncode, int(fail), result.stderr)
                names = [name for name, _ in calls]
                self.assertIn(runner, names)
                self.assertEqual("anchor_g1_controller" in names, not fail)
                if not fail:
                    options = calls[-1][1]
                    self.assertIn("--managed-control", options)
                    self.assertEqual(options[options.index("--controller-mode")+1], "planner")
                    self.assertTrue(options[options.index("--planner-file")+1].endswith("/planner.onnx"))

    def test_hybrid_validates_planner_before_controller(self):
        for fail in (False, True):
            result, calls = self.launch("sim", "--controller-mode", "hybrid",
                "--planner-file", "planner.onnx", fail_planner=fail)
            if fail:
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any("anchor_g1_controller" in str(c[0]) for c in calls))
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("hybrid", calls[-1][1])

    def test_invalid_planner_selection_is_rejected_before_start(self):
        for mode in (("real", "robot-test-interface"), ("sim",)):
            result, calls = self.launch(*mode, "--controller-mode", "planner", "--planner-file", "missing.onnx")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(calls, [])
        for args in (("--controller-mode=invalid",), ("--planner-file=planner.onnx",),
                     ("--motion-file=motion.npz",),
                     ("--controller-mode=planner", "--planner-file=planner.onnx", "--planner-backend=invalid")):
            result, calls = self.launch("sim", *args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(calls, [])

    def test_real_planner_and_offline_preserve_numeric_gate_and_realtime(self):
        for mode, extra in (("planner", ("--planner-file", "planner.onnx")), ("offline", ())):
            result, calls = self.launch("real", "robot-test-interface", "--controller-mode", mode, *extra)
            self.assertEqual(result.returncode, 0, result.stderr)
            names = [name for name, _ in calls]
            self.assertIn("chrt", names)
            self.assertTrue(calls[1][1][0].endswith("validate_feedback_engine.py"))
            self.assertIn("--reuse-acceptance-interface", calls[1][1])
            self.assertEqual(calls[1][1][calls[1][1].index("--reuse-acceptance-interface")+1], "robot-test-interface")
            options = calls[-1][1]
            self.assertEqual(options[options.index("--controller-mode")+1], mode)
            self.assertEqual(options[options.index("--sparse-reference-frame")+1], "relocate")
            self.assertNotIn("--simulation", options)

    def test_sim_rt_uses_loopback_and_realtime_after_numeric_gate(self):
        result, calls = self.launch("sim-rt", "--sparse-reference-frame", "global")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([name for name, _ in calls], ["python", "python", "python", "chrt", "anchor_g1_controller"])
        self.assertTrue(calls[1][1][0].endswith("validate_feedback_engine.py"))
        self.assertEqual(calls[1][1][calls[1][1].index("--reuse-acceptance-interface")+1], "auto")
        self.assertTrue(calls[2][1][0].endswith("bind_feedback_runtime.py"))
        options = calls[-1][1]
        self.assertEqual(options[0], "lo")
        self.assertIn("--simulation", options)
        self.assertIn("--disable-crc-check", options)
        self.assertNotIn("--allow-non-realtime", options)
        self.assertEqual(options.count("--sparse-reference-frame"), 1)
        self.assertEqual(options[options.index("--sparse-reference-frame")+1], "global")

    def test_sim_and_real_keep_their_existing_scheduling_and_interfaces(self):
        for mode, interface in (("sim", "lo"), ("real", "robot-test-interface")):
            with self.subTest(mode=mode):
                result, calls = self.launch(mode, *([interface] if mode == "real" else []))
                self.assertEqual(result.returncode, 0, result.stderr)
                options = calls[-1][1]
                self.assertEqual(options[0], interface)
                self.assertEqual(options[options.index("--sparse-reference-frame")+1],
                                 "relocate" if mode == "real" else "global")
                for flag in ("--simulation", "--disable-crc-check", "--allow-non-realtime"):
                    self.assertEqual(flag in options, mode == "sim")
                self.assertEqual(any(name == "chrt" for name, _ in calls), mode == "real")

    def test_sim_rt_rejects_realtime_bypass_before_validation_or_launch(self):
        for flag in ("--allow-non-realtime", "--allow-non-realtime=true"):
            result, calls = self.launch("sim-rt", flag)
            self.assertEqual(result.returncode, 2)
            self.assertIn("requires realtime scheduling", result.stderr)
            self.assertEqual(calls, [])

    def test_simulator_identity_is_forwarded_and_forbidden_on_real_hardware(self):
        for value in ("mujoco", "isaacsim"):
            for args in (("--simulation-backend", value), (f"--simulation-backend={value}",)):
                result, calls = self.launch("sim", *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                options = calls[-1][1]
                self.assertEqual(options[0], "lo")
                self.assertEqual(options.count("--simulation-backend"), 1)
                self.assertEqual(options[options.index("--simulation-backend")+1], value)
                result, calls = self.launch("real", "robot-test-interface", *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("requires sim or sim-rt", result.stderr)
                self.assertEqual(calls, [])
        for args in (("--simulation-backend",), ("--simulation-backend", "invalid"),
                     ("--simulation-backend=",), ("--simulation-backend=invalid",)):
            result, calls = self.launch("sim", *args)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(calls, [])

    def test_reference_frame_aliases_and_invalid_values(self):
        for flag in ("--sparse-reference-frame", "--frame"):
            for frame in ("global", "relocate"):
                result, calls = self.launch("sim", f"{flag}={frame}")
                self.assertEqual(result.returncode, 0, result.stderr)
                options = calls[-1][1]
                self.assertEqual(options.count("--sparse-reference-frame"), 1)
                self.assertEqual(options[options.index("--sparse-reference-frame")+1], frame)
                self.assertIn(f"Reference frame: {frame}", result.stderr)
            for args in ((flag,), (flag, "invalid"), (flag+"=",)):
                result, calls = self.launch("sim", *args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(calls, [])

    def test_failed_numeric_gate_or_realtime_setup_never_starts_controller(self):
        for validation in (True, False):
            with self.subTest(validation_failure=validation):
                result, calls = self.launch("sim-rt", fail_validation=validation,
                                            fail_realtime=not validation)
                self.assertEqual(result.returncode, 1 if validation else 77)
                self.assertNotIn("anchor_g1_controller", [name for name, _ in calls])
                if validation:
                    self.assertEqual(len(calls), 2)

    def test_custom_legacy_pair_and_relative_motion_paths_survive_chdir(self):
        result, calls = self.launch("sim", "--checkpoint", "custom models/model_step_000042",
                                    "--obs-architecture=legacy", "--motion-data", "my motions")
        self.assertEqual(result.returncode, 0, result.stderr)
        options = calls[-1][1]
        self.assertTrue(options[1].endswith("/custom models/model_step_000042_decoder.onnx"))
        self.assertTrue(options[2].endswith("/my motions"))
        self.assertTrue(options[options.index("--encoder-file")+1].endswith("/custom models/model_step_000042_encoder.onnx"))
        self.assertNotIn("--error-source", options)
        self.assertIn("--managed-control", options)
        self.assertIn("Offline validation completed", result.stderr)

    def test_source_override_is_explicit_and_invalid_selections_fail_before_validation(self):
        result, calls = self.launch("sim", "--error-source=reference")
        self.assertEqual(result.returncode, 0, result.stderr)
        options = calls[-1][1]
        self.assertEqual(options[options.index("--error-source")+1], "reference")
        for args in (("--obs-architecture", "legacy"), ("--checkpoint", "missing"),
                     ("--obs-config", "missing.yaml"), ("--error-source", "reconstract"),
                     ("--checkpoint", "custom models/model_step_000042", "--error-source", "reference"),
                     ("--checkpoint",), ("--encoder-file", "unmatched.onnx")):
            result, calls = self.launch("sim", *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(any("validate_feedback_engine.py" in a[0] for _, a in calls))


if __name__ == "__main__":
    unittest.main()
