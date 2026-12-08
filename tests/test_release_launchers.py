# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Exercise shell routing without starting models, DDS or hardware."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseLaunchersTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="anchor launcher ")
        self.addCleanup(self.temporary.cleanup)
        self.cwd = Path(self.temporary.name)
        self.python = self.cwd / "capture arguments"
        self.python.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                               f"if sys.argv[1] == 'scripts/offline_library.py': os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
                               "print(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd()}))\n")
        self.python.chmod(0o755)
        self.library = self.cwd / "motion library"
        self.library.mkdir()
        self.motion = self.library / "squat.npz"
        self.motion.write_bytes(b"routing test only; never passed to a controller")
        (self.library / "manifest.json").write_text(json.dumps({
            "schema": "anchor_offline_library_v1", "motions": [{
                "id": "09", "name": "深蹲", "slug": "squat", "file": "squat.npz",
                "frames": 782, "fps": 50, "sha256": hashlib.sha256(self.motion.read_bytes()).hexdigest(),
            }],
        }))

    def launch(self, target, name, *args):
        return subprocess.run([str(ROOT / "scripts" / target / (name + ".sh")), *args],
                              cwd=self.cwd, env={**os.environ, "ANCHOR_PYTHON": str(self.python)},
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)

    def arguments(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(result.stdout)
        self.assertEqual(record["cwd"], str(ROOT))
        self.assertEqual(record["args"][:2], ["scripts/teleop.py", "start"])
        return record["args"]

    @staticmethod
    def option(args, key):
        # argparse keeps the last occurrence of these single-value options.
        return args[len(args) - 1 - args[::-1].index(key) + 1]

    def test_all_entrypoints_select_the_release_model_source_and_frame(self):
        for target in ("mujoco", "isaac_sim", "real"):
            for preset in ("anchor0", "anchor1_reconstruct", "anchor1_reference",
                           "super-anchor1_reconstruct", "super-anchor1_reference"):
                for source in ("planner", "offline", "teleop"):
                    with self.subTest(target=target, preset=preset, source=source):
                        extra = ["eth_robot"] if target == "real" else []
                        args = self.arguments(self.launch(target, f"{preset}_{source}", *extra))
                        self.assertEqual(self.option(args, "--mode"), "real" if target == "real" else "sim")
                        self.assertEqual(self.option(args, "--simulator"), "isaacsim" if target == "isaac_sim" else "mujoco")
                        self.assertEqual(self.option(args, "--interface"), "eth_robot" if target == "real" else "lo")
                        self.assertEqual(self.option(args, "--controller-mode"), source)
                        self.assertEqual(self.option(args, "--frame"), "relocate" if target == "real" else "global")
                        model = "anchor0_g1/model_step_059000" if preset == "anchor0" else "super-anchor1"
                        self.assertEqual(self.option(args, "--checkpoint"), str(ROOT / "policy" / model))
                        if preset == "anchor0":
                            self.assertNotIn("--error-source", args)
                            self.assertEqual(self.option(args, "--obs-architecture"), "legacy")
                        else:
                            self.assertNotIn("--feedback-decoder-recipe", args)
                            expected = "reference" if preset.endswith("reference") else "reconstructed"
                            self.assertEqual(self.option(args, "--error-source"), expected)
                        if source == "offline":
                            self.assertTrue(self.option(args, "--motion-file").endswith("data/offline/pico/467934a8f194d951980b/hprime.npz"))
                        if source == "planner":
                            self.assertTrue(self.option(args, "--planner-file").endswith("artifacts/planner/motionbricks/mmm_v6_g1_fp32_trt103.onnx"))
                        if preset.startswith("super-"):
                            old = self.arguments(self.launch(target, f"{preset.removeprefix('super-')}_{source}", *extra))
                            self.assertEqual(args, old)
            actual = self.arguments(self.launch(target, "anchor1_planner_ref", *(["eth_robot"] if target == "real" else [])))
            self.assertEqual(self.option(actual, "--error-source"), "reference")
            self.assertEqual(self.option(actual, "--controller-mode"), "planner")

    def test_anchor_1_release_v0_selects_reference_by_default_and_keeps_platform_routing(self):
        for target in ("mujoco", "isaac_sim", "real"):
            for suffix, feedback in (("_reference", "reference"), ("_reconstruct", "reconstructed")):
                for source in ("offline", "planner", "teleop"):
                    with self.subTest(target=target, suffix=suffix, source=source):
                        name = f"anchor_1_release_v0{suffix}_{source}"
                        extra = ["eth_robot"] if target == "real" else []
                        if source == "offline":
                            extra += ["--motion-file", str(self.motion)]
                        args = self.arguments(self.launch(target, name, *extra))
                        self.assertEqual(self.option(args, "--checkpoint"), str(ROOT / "policy/anchor_1_release_v0"))
                        self.assertEqual(self.option(args, "--error-source"), feedback)
                        self.assertNotIn("--feedback-decoder-recipe", args)
                        self.assertEqual(self.option(args, "--frame"), "relocate" if target == "real" else "global")
                        self.assertEqual(self.option(args, "--controller-mode"), "hybrid" if source == "teleop" else source)
                        self.assertEqual(self.option(args, "--mode"), "real" if target == "real" else "sim")
                        self.assertEqual(self.option(args, "--interface"), "eth_robot" if target == "real" else "lo")
                        overridden = self.arguments(self.launch(target, name, *extra,
                            "--frame", "relocate", "--error-source", "reconstructed", "--mode", "real",
                            "--interface", "eth9", "--controller-mode", "other"))
                        self.assertEqual(self.option(overridden, "--frame"), "relocate")
                        self.assertEqual(self.option(overridden, "--error-source"), "reconstructed")
                        self.assertEqual(self.option(overridden, "--controller-mode"), "hybrid" if source == "teleop" else source)
                        self.assertEqual(self.option(overridden, "--mode"), "real" if target == "real" else "sim")
                        self.assertEqual(self.option(overridden, "--interface"), "eth_robot" if target == "real" else "lo")

    def test_pnl_entry_fixes_source_and_preserves_reference_model(self):
        for platform in ("real", "mujoco", "isaac_sim"):
            for suffix, feedback in (("reference", "reference"), ("reconstruct", "reconstructed")):
                args = self.arguments(self.launch(platform, f"anchor_1_release_v0_{suffix}_pnl",
                    *(["eth_robot"] if platform == "real" else []), "--teleop-source", "pico",
                    "--controller-mode", "planner", "--validate-only"))
                self.assertEqual(self.option(args, "--teleop-source"), "pnl")
                self.assertEqual(self.option(args, "--controller-mode"), "hybrid")
                self.assertEqual(self.option(args, "--error-source"), feedback)
                self.assertEqual(self.option(args, "--checkpoint"), str(ROOT / "policy/anchor_1_release_v0"))
                self.assertIn("--validate-only", args)

    def test_overrides_and_paths_with_spaces_are_forwarded_without_changing_routing(self):
        args = self.arguments(self.launch("mujoco", "anchor1_reconstruct_offline",
            "--frame", "relocate", "--motion-file", "/custom takes/dance $literal.npz",
            "--checkpoint", "/custom models/model", "--mode", "real", "--interface", "eth9",
            "--controller-mode", "planner"))
        self.assertEqual(self.option(args, "--frame"), "relocate")
        self.assertEqual(self.option(args, "--motion-file"), "/custom takes/dance $literal.npz")
        self.assertEqual(self.option(args, "--checkpoint"), "/custom models/model")
        self.assertEqual(self.option(args, "--mode"), "sim")
        self.assertEqual(self.option(args, "--interface"), "lo")
        self.assertEqual(self.option(args, "--controller-mode"), "offline")
        args = self.arguments(self.launch("real", "anchor0_planner", "enp2s0", "--frame", "global",
                                         "--planner-file", "/models/custom planner.onnx"))
        self.assertEqual(self.option(args, "--frame"), "global")
        self.assertEqual(self.option(args, "--interface"), "enp2s0")
        self.assertEqual(self.option(args, "--planner-file"), "/models/custom planner.onnx")

    def test_preset_checkpoint_override_does_not_inherit_a_recipe(self):
        args = self.arguments(self.launch("mujoco", "anchor_1_release_v0_reference_offline",
            "--motion-file", str(self.motion), "--checkpoint", "/other/super-anchor1"))
        self.assertEqual(self.option(args, "--checkpoint"), "/other/super-anchor1")
        self.assertNotIn("--feedback-decoder-recipe", args)
        args = self.arguments(self.launch("mujoco", "anchor_1_release_v0_reference_offline",
            "--motion-file", str(self.motion), "--feedback-decoder-recipe", "feedback_diagnostics_batch1_opt1_r1"))
        self.assertEqual(args.count("--feedback-decoder-recipe"), 1)
        self.assertEqual(self.option(args, "--feedback-decoder-recipe"), "feedback_diagnostics_batch1_opt1_r1")

    def test_release_library_lists_without_interface_and_routes_one_verified_motion(self):
        name = "anchor_1_release_v0_reference_offline"
        result = self.launch("real", name, "eth_robot", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1])["args"],
                         ["scripts/teleop.py", "start", "--help"])
        result = self.launch("real", name, "--list-motions", "--motion-library", str(self.library))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("09  深蹲  15.64s  squat", result.stdout)
        self.assertNotIn("scripts/teleop.py", result.stdout)
        for key in ("09", "深蹲", "squat"):
            args = self.arguments(self.launch("real", name, "eth_robot", "--motion", key,
                "--motion-library", str(self.library), "--validate-only", "--interface", "eth9"))
            self.assertEqual(self.option(args, "--motion-library"), str(self.library))
            self.assertEqual(self.option(args, "--motion"), key)
            self.assertEqual(self.option(args, "--interface"), "eth_robot")
            self.assertEqual(self.option(args, "--controller-mode"), "offline")
            self.assertIn("--validate-only", args)
            self.assertNotIn("--motion-file", args)

    def test_release_library_never_starts_controller_without_a_valid_unambiguous_selection(self):
        name = "anchor_1_release_v0_reference_offline"
        for options in (["--motion"],
                        ["--motion", "09", "--motion-file", str(self.motion)],
                        ["--list-motions", "--motion", "09"]):
            with self.subTest(options=options):
                result = self.launch("real", name, "eth_robot", "--motion-library", str(self.library), *options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
        args = self.arguments(self.launch("real", name, "eth_robot"))
        self.assertEqual(self.option(args, "--motion-library"), str(ROOT / "data/offline/anchor_1_release_v0"))
        self.assertNotIn("--motion-file", args)
        self.assertNotIn("--motion", args)

    def test_release_explicit_file_bypasses_library_and_retains_quoted_path(self):
        for option in (["--motion-file", "/custom takes/dance $literal.npz"],
                       ["--motion-file=/custom takes/dance $literal.npz"]):
            args = self.arguments(self.launch("real", "anchor_1_release_v0_reference_offline",
                "eth_robot", "--motion-library", "/missing/library", *option, "--validate-only"))
            self.assertNotIn("scripts/offline_library.py", args)
            for item in option:
                self.assertIn(item, args)
            self.assertEqual(self.option(args, "--controller-mode"), "offline")

    def test_real_requires_interface_and_help_never_starts_controller(self):
        names = [f"anchor_1_release_v0{suffix}_{source}" for suffix in ("_reference", "_reconstruct")
                 for source in ("offline", "planner", "teleop")] + ["anchor1_reference_offline", "anchor1_reference_teleop"] + [
            f"super-anchor1_{feedback}_{source}" for feedback in ("reference", "reconstruct")
            for source in ("offline", "planner", "teleop")]
        for name in names:
            for options in ([], ["lo"], ["lo0"], ["--frame", "global"]):
                with self.subTest(name=name, options=options):
                    result = self.launch("real", name, *options)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("NETWORK_INTERFACE", result.stderr)
                    self.assertEqual(result.stdout, "")
            for target in ("mujoco", "isaac_sim", "real"):
                with self.subTest(target=target, name=name):
                    result = self.launch(target, name, "--help")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"scripts/{target}/{name}.sh", result.stdout)
                    self.assertEqual(json.loads(result.stdout.splitlines()[-1])["args"],
                                     ["scripts/teleop.py", "start", "--help"])

    def test_super_anchor1_options_override_defaults_but_not_platform_or_source(self):
        for target in ("mujoco", "isaac_sim", "real"):
            for feedback in ("reference", "reconstruct"):
                for source, option in (("offline", "--motion-file"), ("planner", "--planner-file"),
                                       ("teleop", "--scaler-config")):
                    with self.subTest(target=target, feedback=feedback, source=source):
                        extra = ["eth_robot"] if target == "real" else []
                        args = self.arguments(self.launch(target, f"super-anchor1_{feedback}_{source}", *extra,
                            option, "/custom inputs/path $literal", "--checkpoint", "/custom models/model",
                            "--frame", "global" if target == "real" else "relocate",
                            "--mode", "sim" if target == "real" else "real", "--interface", "eth9",
                            "--simulator", "mujoco" if target == "isaac_sim" else "isaacsim",
                            "--controller-mode", "teleop" if source == "planner" else "planner"))
                        self.assertEqual(self.option(args, option), "/custom inputs/path $literal")
                        self.assertEqual(self.option(args, "--checkpoint"), "/custom models/model")
                        self.assertEqual(self.option(args, "--frame"), "global" if target == "real" else "relocate")
                        self.assertEqual(self.option(args, "--mode"), "real" if target == "real" else "sim")
                        self.assertEqual(self.option(args, "--simulator"), "isaacsim" if target == "isaac_sim" else "mujoco")
                        self.assertEqual(self.option(args, "--interface"), "eth_robot" if target == "real" else "lo")
                        self.assertEqual(self.option(args, "--controller-mode"), source)

    def test_model_manifests_match_source_and_separately_delivered_resources(self):
        resources = json.loads((ROOT / "config/runtime_resources.json").read_text())["entries"]
        for model in ("anchor0_g1", "anchor1", "super-anchor1", "anchor_1_release_v0"):
            directory = ROOT / "policy" / model
            manifest = json.loads((directory / "model_manifest.json").read_text())
            self.assertEqual(manifest["model"], model)
            for name, identity in manifest["files"].items():
                relative = f"policy/{model}/{name}"
                if relative in resources:
                    self.assertEqual(resources[relative]["sha256"], identity["sha256"])
                    self.assertEqual(resources[relative]["bytes"], identity["bytes"])
                else:
                    raw = (directory / name).read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), identity["sha256"])
                    self.assertEqual(len(raw), identity["bytes"])


if __name__ == "__main__":
    unittest.main()
