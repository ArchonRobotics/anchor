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
MODEL = ROOT / "policy/anchor1_g1"
PREFIX = "model_step_059000"


class PublicMetadataTests(unittest.TestCase):
    def test_prefix_portable_and_target_configs_keep_the_same_numeric_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for role in ("encoder.onnx", "decoder.onnx", "feedback_contract.json", "numeric_fixture.npz", "numeric_manifest.json"):
                (directory/role).symlink_to(MODEL/(PREFIX+"_"+role))
            fields = scalar_fields((MODEL/"observation_config.yaml").read_text())
            (directory/"reference.xml").symlink_to(ROOT/fields["reference_fk_model"])
            config = directory/"observation_config.yaml"
            text = (MODEL/"observation_config.yaml").read_text().replace("anchor_feedback_prefix_v1", "anchor_feedback_portable_v1")
            text = text.replace(fields["reference_fk_model"], "reference.xml")
            config.write_text('deployment_manifest: feedback_contract.json\n'+text)
            prefix = load_package(MODEL/"observation_config.yaml", MODEL/PREFIX, ROOT)
            portable = load_package(config, directory, ROOT)
            bound = bind_config(config, directory/"bound", encoder_backend="tensorrt", checkpoint=directory, repo_root=ROOT)
            target = load_package(bound, directory, ROOT)
            self.assertEqual(scalar_fields(bound.read_text())["deployment_package"], "anchor_feedback_target_v1")
            self.assertEqual(prefix["arrays"], portable["arrays"])
            self.assertEqual(prefix["arrays"], target["arrays"])
            with self.assertRaisesRegex(ValueError, "Portable package requires"):
                load_package(config, MODEL/PREFIX, ROOT)
            with self.assertRaisesRegex(ValueError, "Step-prefix package requires"):
                load_package(MODEL/"observation_config.yaml", directory, ROOT)

    def test_shipped_package_keeps_native_fixture(self):
        package = load_package(MODEL / "observation_config.yaml", MODEL / PREFIX, ROOT)
        self.assertEqual(package["samples"], 16)
        self.assertEqual(package["manifest"]["fixture"]["sha256"],
                         "575dc3696f5568879614035d6f3e47012e3b2767e2be703d0c8b37d2be36725a")

    def test_rejects_private_metadata_and_missing_lineage(self):
        original = json.loads((MODEL / (PREFIX + "_feedback_contract.json")).read_text())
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
            manifest_path = directory / (PREFIX + "_numeric_manifest.json")
            original = json.loads(manifest_path.read_text())
            manifest_path.unlink()
            for field, value, message in (("contract_sha256", "0" * 64, "contract SHA256"),
                                          ("gates", {**original["gates"], "action_atol": 1e-3}, "atol=1e-4")):
                modified = copy.deepcopy(original)
                modified[field] = value
                manifest_path.write_text(json.dumps(modified))
                with self.assertRaisesRegex(ValueError, message):
                    load_package(directory / "observation_config.yaml", directory / PREFIX, ROOT)


if __name__ == "__main__":
    unittest.main()
