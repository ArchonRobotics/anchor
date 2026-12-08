# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Regression checks for capture clocks and release model identity."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_pico", ROOT / "scripts/prepare_pico.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
spec = importlib.util.spec_from_file_location("verify_native_cpu", ROOT / "scripts/verify_native_cpu.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class CaptureTests(unittest.TestCase):
    def test_zero_body_clock_uses_recorded_capture_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            poses = np.zeros((3, 24, 7))
            poses[..., 6] = 1
            np.savez(path, raw_body=poses, raw_body_timestamp_ns=[0, 0, 0],
                     timestamp_ns=[1_000_000_000, 1_000_000_000, 1_020_000_000])
            _, stamps, report = prepare.read_recordings(path)
            self.assertEqual(len(stamps), 2)
            self.assertEqual(report["duplicates_removed"], 1)
            self.assertEqual(report["sources"][0]["clock"], "timestamp_ns")

    def test_clock_reset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            poses = np.zeros((2, 24, 7))
            poses[..., 6] = 1
            np.savez(path, raw_body=poses, timestamp_ns=[1_020_000_000, 1_000_000_000])
            with self.assertRaisesRegex(ValueError, "backwards"):
                prepare.read_recordings(path)


class NativeManifestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        artifact = self.directory / "encoder.onnx"
        artifact.write_bytes(b"model identity fixture")
        self.manifest = {
            "architecture": "feedback", "model": "super-anchor1", "step": 20000,
            "step_unit": "wm_joint_updates",
            "checkpoint_sha256": "26daf1dd4b04703302982407b6370806fa4344fbf8e0db15e1ef5d7b5b452492",
            "files": {artifact.name: {"sha256": native.sha256(artifact), "bytes": artifact.stat().st_size}},
        }
        self.contract = {"global_step": self.manifest["step"],
                         "step_unit": self.manifest["step_unit"],
                         "checkpoint_sha256": self.manifest["checkpoint_sha256"]}

    def write_manifest(self):
        path = self.directory / "model_manifest.json"
        path.write_text(json.dumps(self.manifest))
        return path

    def test_portable_and_explicit_old_prefix_keep_their_own_identity(self):
        path = self.write_manifest()
        self.assertEqual(native.load_model_manifest(self.directory, self.contract), (path, self.manifest))
        self.manifest.update(model="anchor1", step=77000,
                             checkpoint_sha256="37b97fb23220335fa45792c7edeb67a62076169d675600c9087f2b488a049453")
        self.manifest.pop("step_unit")
        self.contract = {"global_step": 77000, "checkpoint_sha256": self.manifest["checkpoint_sha256"]}
        self.write_manifest()
        self.assertEqual(native.load_model_manifest(self.directory / "model_step_077000", self.contract),
                         (path, self.manifest))

    def test_manifest_contract_mismatches_are_rejected(self):
        self.write_manifest()
        for field, changed in (("global_step", 77000), ("step_unit", "ppo_steps"),
                               ("checkpoint_sha256", "0" * 64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity differs"):
                native.load_model_manifest(self.directory, self.contract | {field: changed})

    def test_wrong_super_checkpoint_and_modified_artifact_are_rejected(self):
        self.manifest["step"] = self.contract["global_step"] = 97000
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "documented 20000"):
            native.load_model_manifest(self.directory, self.contract)
        self.manifest["step"] = self.contract["global_step"] = 20000
        self.write_manifest()
        (self.directory / "encoder.onnx").write_bytes(b"changed model")
        with self.assertRaisesRegex(ValueError, "artifact fingerprint mismatch"):
            native.load_model_manifest(self.directory, self.contract)


class NativeRecipeRoutingTests(unittest.TestCase):
    def test_cpu_recipe_is_rejected_before_loading_models(self):
        with patch.object(native, "resolve_policy", side_effect=AssertionError("model access")):
            with self.assertRaisesRegex(ValueError, "requires --backend tensorrt"):
                native.run("cpu", feedback_decoder_recipe="feedback_debug178_batch1_opt1_r1")

    def test_selected_recipe_reaches_every_cpp_case_and_actual_mismatch_is_rejected(self):
        from validate_feedback_engine import DECODER_RECIPES, DIAGNOSTIC_OUTPUTS, decoder_recipe
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "deploy/target/release/anchor_offline_policy_trt"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"mocked binary identity")
            package = dict(models={role: root / (role + ".onnx") for role in ("encoder", "decoder")},
                           fk=root / "fk.xml", config=root / "config.yaml", diagnostics=DIAGNOSTIC_OUTPUTS, samples=1)
            arrays = {"encoder_input": np.zeros((1, 327), np.float32), "native_token": np.zeros((1, 64), np.float32)}
            for mode, selector in (("reference", 1), ("reconstructed", 0)):
                arrays[f"decoder_{mode}_input"] = np.zeros((1, 1319), np.float32)
                arrays[f"decoder_{mode}_input"][0, -1] = selector
                for name, width in {"action": 29, **DIAGNOSTIC_OUTPUTS}.items():
                    arrays[f"{mode}_native_{name}"] = np.zeros((1, width), np.float32)
            commands = []
            wrong_recipe = False
            def runner(command, **kwargs):
                commands.append(command)
                mode = command[7]
                self.assertEqual(command[-2], "--feedback-decoder-recipe")
                selection = DECODER_RECIPES[1] if wrong_recipe else command[-1]
                metadata = dict(schema="anchor_offline_policy_v1", onnxruntime="1.16.3", backend="tensorrt",
                    deployment_contract="anchor_feedback_v1", decoder_width=1319, feedback_diagnostics=True,
                    error_source=mode, decoder_recipe=selection, decoder_compile_recipe=decoder_recipe(True, selection)[0],
                    decoder_engine=dict(path="engine.trt", sha256="a" * 64, payload_sha256="b" * 64, header="c" * 64))
                request = json.loads(kwargs["input"])
                row = dict(tick=0, token=[0.] * 64, encoder_input=request["encoder_input"],
                           decoder_input=request["decoder_input"])
                row.update({name: [0.] * width for name, width in {"action": 29, **DIAGNOSTIC_OUTPUTS}.items()})
                return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(metadata)+"\n"+json.dumps(row)+"\n")
            with patch.object(native, "ROOT", root), patch.object(native.subprocess, "run", side_effect=runner):
                for selection in (None, DECODER_RECIPES[2]):
                    commands.clear()
                    self.assertTrue(native.cpp_checks(package, arrays, "tensorrt", selection)["passed"])
                    self.assertEqual(len(commands), 4)
                    self.assertTrue(all(command[-1] == (selection or DECODER_RECIPES[1]) for command in commands))
                wrong_recipe = True
                with self.assertRaisesRegex(ValueError, "recipe differs"):
                    native.cpp_checks(package, arrays, "tensorrt", DECODER_RECIPES[2])


if __name__ == "__main__":
    unittest.main()
