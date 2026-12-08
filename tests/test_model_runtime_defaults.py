# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Identity-bound runtime defaults; no weights, GPU or controller needed."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/scripts"))
import model_runtime_defaults as defaults
import offline_decoder_recipe as offline
import validate_feedback_engine as validator


class ModelRuntimeDefaultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = {role: self.root / (role + ".onnx") for role in ("encoder", "decoder")}
        self.contract = self.root / "feedback_contract.json"
        for name, path in {**self.models, "contract": self.contract}.items():
            path.write_bytes(name.encode())
        self.profile = self.root / "defaults.json"
        identity = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [*self.models.values(), self.contract]}
        self.document = {"schema": "anchor_model_runtime_defaults_v1", "profiles": [{"model": "informational-label", "sha256": identity, "decoder_recipe": defaults.GRAPH_REQUIRED_RECIPE}]}
        self.profile.write_text(json.dumps(self.document))

    def resolve(self, selection=None):
        return defaults.resolve_model_recipe(True, selection, models=self.models, contract=self.contract, profile_path=self.profile)

    def test_three_actual_sha_match_selects_v7_independent_of_directory_name(self):
        self.assertEqual(self.resolve(), defaults.GRAPH_REQUIRED_RECIPE)
        for changed in [*self.models.values(), self.contract]:
            original = changed.read_bytes()
            changed.write_bytes(original + b"different")
            self.assertEqual(self.resolve(), validator.DEFAULT_DECODER_RECIPE)
            changed.write_bytes(original)
        self.assertEqual(self.resolve(), defaults.GRAPH_REQUIRED_RECIPE)

    def test_explicit_recipe_legacy_and_cpu_keep_prior_semantics(self):
        for recipe in validator.DECODER_RECIPES:
            self.assertEqual(self.resolve(recipe), recipe)
            with self.assertRaises(ValueError):
                defaults.resolve_model_recipe(False, recipe)
            with self.assertRaises(ValueError):
                offline.resolve_recipe("cpu", True, recipe)
        self.assertIsNone(defaults.resolve_model_recipe(False))
        self.assertIsNone(offline.resolve_recipe("cpu", True, models={}, contract="does-not-exist"))
        self.assertEqual(defaults.resolve_model_recipe(True), validator.DEFAULT_DECODER_RECIPE)
        self.assertEqual(validator.decoder_recipe(True), validator.decoder_recipe(True, validator.DEFAULT_DECODER_RECIPE))

    def test_invalid_duplicate_and_partial_profiles_fail_closed(self):
        for update in (lambda doc: doc["profiles"].append(copy.deepcopy(doc["profiles"][0])),
                       lambda doc: doc["profiles"][0]["sha256"].pop("decoder.onnx"),
                       lambda doc: doc["profiles"][0].update(decoder_recipe="unknown"),
                       lambda doc: doc.update(schema="unknown")):
            document = copy.deepcopy(self.document)
            update(document)
            self.profile.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                self.resolve()
        with self.assertRaises(ValueError):
            defaults.resolve_model_recipe(True, models=self.models)

    def test_offline_and_validator_use_same_identity_resolver(self):
        with patch.object(defaults, "PROFILE_PATH", self.profile), patch.object(validator, "diagnostic_outputs", return_value={"action": 29}):
            package = {"contract": {}, "models": self.models, "contract_path": self.contract}
            validator.select_decoder_recipe(package, None)
            self.assertEqual(package["decoder_recipe"], defaults.GRAPH_REQUIRED_RECIPE)
            self.assertEqual(offline.resolve_recipe("tensorrt", True, models=self.models, contract=self.contract), package["decoder_recipe"])
            validator.select_decoder_recipe(package, validator.DEFAULT_DECODER_RECIPE)
            self.assertEqual(package["decoder_recipe"], validator.DEFAULT_DECODER_RECIPE)

    def test_checked_in_profile_and_metadata_are_consistent(self):
        profile = defaults._profiles(defaults.PROFILE_PATH)[0]
        manifest = json.loads((ROOT / "policy/anchor_1_release_v0/model_manifest.json").read_text())
        self.assertEqual(profile["model"], manifest["model"])
        self.assertEqual(profile["decoder_recipe"], manifest["decoder_recipe"])
        self.assertEqual(profile["sha256"], {key: manifest["files"][key]["sha256"] for key in defaults.IDENTITY_FILES})
        self.assertEqual(set(defaults.identity_paths()), {"model_runtime_defaults", "model_runtime_resolver"})
        for path in defaults.identity_paths().values():
            self.assertTrue(path.is_file())

    def test_receipt_freshness_binds_profile_and_resolver_bytes(self):
        class ReachedBoundConfig(RuntimeError):
            pass
        config = self.root / "config.yaml"
        config.write_text("fixture")
        package = dict(contract={"checkpoint_sha256": "c" * 64, "global_step": 12000},
                       contract_path=self.contract, manifest_path=config, fixture_path=config,
                       fk=config, config=config, models=self.models, fields={})
        with patch.object(defaults, "PROFILE_PATH", self.profile):
            paths = dict(contract=self.contract, manifest=config, fixture=config, FK_XML=config,
                         config=config, source_config=config,
                         **{role + "_onnx": path for role, path in self.models.items()},
                         **defaults.identity_paths())
            receipt = dict(schema="anchor_feedback_target_engine_acceptance_v1", passed=True,
                compile_recipe=validator.package_recipe(package), recipe_revision=validator.RECIPE_REVISION,
                controller_started=False, checkpoint_sha256="c" * 64, global_step=12000,
                gates=dict(token_bit_exact=True, action_atol=validator.ATOL, action_rtol=0, all_finite=True),
                graph_acceptance=dict(passed=True, fallback_verified=True, reinitialize_verified=True),
                precision="float32", tf32=False, fp16=False,
                identity={key: dict(path=str(path), sha256=validator.sha256(path)) for key, path in paths.items()})
            with patch.object(validator, "scalar_fields", side_effect=ReachedBoundConfig):
                # Exercise the actual freshness path through all bound file identities.
                with self.assertRaises(ReachedBoundConfig):
                    validator.receipt_matches_current(package, receipt, self.root / "deploy")
                self.profile.write_text(self.profile.read_text() + " ")
                self.assertFalse(validator.receipt_matches_current(package, receipt, self.root / "deploy"))
