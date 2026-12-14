# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Published metadata must retain immutable payloads and strict native gates."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from bind_feedback_runtime import validate_public_metadata, bind_config, scalar_fields
from validate_feedback_engine import load_package

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "policy/anchor_1_release_v0"


class PublicMetadataTests(unittest.TestCase):
    def test_prefix_portable_and_target_configs_keep_the_same_numeric_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            # Exercise custom step-prefix support using the release payloads.
            step = json.loads((MODEL / "feedback_contract.json").read_text())["global_step"]
            checkpoint = directory / f"model_step_{step:06d}"
            for role in ("encoder.onnx", "decoder.onnx", "feedback_contract.json", "numeric_fixture.npz", "numeric_manifest.json"):
                (directory / f"{checkpoint.name}_{role}").symlink_to(MODEL / role)
            source = MODEL / "observation_config.yaml"
            text = source.read_text()
            fk_name = scalar_fields(text)["reference_fk_model"]
            fk = directory / "_assets/feedback_fk" / fk_name
            fk.parent.mkdir(parents=True)
            fk.symlink_to(MODEL / fk_name)
            config = directory / "observation_config.yaml"
            text = text.replace("anchor_feedback_portable_v1", "anchor_feedback_prefix_v1")
            text = text.replace("deployment_manifest: feedback_contract.json\n", "")
            config.write_text(text.replace(fk_name, str(fk.relative_to(directory))))
            prefix = load_package(config, checkpoint, directory)
            portable = load_package(source, MODEL, ROOT)
            bound = bind_config(source, directory / "bound", encoder_backend="tensorrt", checkpoint=MODEL, repo_root=ROOT)
            target = load_package(bound, MODEL, ROOT)
            self.assertEqual(scalar_fields(bound.read_text())["deployment_package"], "anchor_feedback_target_v1")
            self.assertEqual(prefix["arrays"], portable["arrays"])
            self.assertEqual(prefix["arrays"], target["arrays"])
            with self.assertRaisesRegex(ValueError, "Portable package requires"):
                load_package(source, checkpoint, ROOT)
            with self.assertRaisesRegex(ValueError, "Step-prefix package requires"):
                load_package(config, directory, directory)

    def test_shipped_package_keeps_native_fixture(self):
        package = load_package(MODEL / "observation_config.yaml", MODEL, ROOT)
        self.assertEqual(package["samples"], 16)
        self.assertEqual(package["manifest"]["fixture"]["sha256"],
                         json.loads((MODEL / "model_manifest.json").read_text())["files"]["numeric_fixture.npz"]["sha256"])

    def test_rejects_private_metadata_and_missing_lineage(self):
        original = json.loads((MODEL / "feedback_contract.json").read_text())
        for mutation in (
            lambda value: value.pop("public_metadata_schema"),
            lambda value: value["provenance"].update(original_file_sha256="bad"),
            lambda value: value.update(original_training_curriculum={}),
            lambda value: value["models"]["encoder"].update(path="/private/encoder.onnx"),
            lambda value: value["provenance"].update(computation_graph_unchanged=False),
            lambda value: value["provenance"]["models_after_sha256"].update(encoder="0" * 64),
            lambda value: value["provenance"].update(inference_artifacts_unchanged=True),
        ):
            value = copy.deepcopy(original)
            mutation(value)
            with self.assertRaises(ValueError):
                validate_public_metadata(value)

    def test_contract_hash_and_numeric_gate_stay_strict(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for source in MODEL.iterdir():
                if source.is_file():
                    (directory / source.name).symlink_to(source)
            manifest_path = directory / "numeric_manifest.json"
            original = json.loads(manifest_path.read_text())
            manifest_path.unlink()
            for field, value, message in (("contract_sha256", "0" * 64, "contract SHA256"),
                                          ("gates", {**original["gates"], "action_atol": 1e-3}, "atol=1e-4")):
                modified = copy.deepcopy(original)
                modified[field] = value
                manifest_path.write_text(json.dumps(modified))
                with self.assertRaisesRegex(ValueError, message):
                    load_package(directory / "observation_config.yaml", directory, ROOT)


if __name__ == "__main__":
    unittest.main()
