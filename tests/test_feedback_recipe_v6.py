# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Versioned recipe gates must reject incomplete fusion-boundary evidence."""
import copy
import argparse
import contextlib
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy/scripts"))
import validate_feedback_engine as validator
import offline_decoder_recipe as offline_recipe


class FeedbackRecipeV6Tests(unittest.TestCase):
    def setUp(self):
        names = [f"boundary_{i:03d}" for i in range(178)]
        self.expected = {"boundary_names": names, "reduction_output_names": names[:88],
                         "producer_names": names[88:176], "extra_names": names[175:]}
        self.inventory = {
            "compile_recipe": validator.DIAGNOSTIC_V6_RECIPE, "precision": "FP32", "TF32": False,
            "builder_optimization_level": 1, "fk_boundary_count": 178, "input_names": ["obs_dict"],
            "host_copied_outputs": ["action", *validator.DIAGNOSTIC_OUTPUTS],
            "output_names": [*names, "action", *validator.DIAGNOSTIC_OUTPUTS],
            "debug_tensor_count": 178, "debug_tensor_names": names, "debug_emission_enabled": False,
            "boundary_tensors": [{"name": name, "dtype": "FLOAT", "address_bound": True,
                                  "shape": [1, 2325 if i == 0 else 1],
                                  "buffer_bytes": 9300 if i == 0 else 4} for i, name in enumerate(names)],
            "total_boundary_bytes": 10008,
            **{key: value for key, value in self.expected.items() if key != "boundary_names"},
        }

    def validate(self, inventory, selection=validator.DECODER_RECIPES[2]):
        with patch.object(validator, "onnx_fk_boundaries", return_value=self.expected):
            return validator.validate_boundaries(inventory, Path("unused.onnx"), True, selection)

    def test_defaults_and_old_recipes_keep_distinct_profiles_and_cache_names(self):
        old4, old5, new6 = [validator.decoder_recipe(True, choice) for choice in validator.DECODER_RECIPES[:3]]
        self.assertEqual(old4, (validator.DIAGNOSTIC_V4_RECIPE, validator.DIAGNOSTIC_V4_PREFIX, 0, (1, 8, 16)))
        self.assertEqual(old5, (validator.DIAGNOSTIC_RECIPE, validator.DIAGNOSTIC_PREFIX, 1, (1, 1, 1)))
        self.assertEqual(validator.decoder_recipe(True), old5)
        self.assertEqual(validator.DEFAULT_DECODER_RECIPE, validator.DECODER_RECIPES[1])
        self.assertEqual(len({old4[1], old5[1], new6[1]}), 3)
        self.assertEqual(validator.decoder_recipe(False), (validator.RECIPE, validator.DECODER_PREFIX, 0, (1, 8, 16)))

    def test_v6_requires_exact_debug_set_and_disabled_emission(self):
        self.validate(self.inventory)
        for key, value in [("debug_tensor_count", 0), ("debug_tensor_names", self.expected["boundary_names"][:-1]),
                           ("debug_tensor_names", ["unknown"] + self.expected["boundary_names"][1:]),
                           ("debug_emission_enabled", True), ("debug_emission_enabled", None)]:
            with self.subTest(key=key, value=value):
                invalid = copy.deepcopy(self.inventory)
                invalid[key] = value
                with self.assertRaises(ValueError):
                    self.validate(invalid)

    def test_v4_and_v5_still_forbid_debug_tensors(self):
        for selection in validator.DECODER_RECIPES[:2]:
            old = copy.deepcopy(self.inventory)
            old["compile_recipe"], _, old["builder_optimization_level"], _ = validator.decoder_recipe(True, selection)
            with self.assertRaises(ValueError):
                self.validate(old, selection)
            old["debug_tensor_count"] = 0
            old.pop("debug_tensor_names")
            old.pop("debug_emission_enabled")
            self.validate(old, selection)

    def test_v6_cannot_claim_cache_isolation_with_missing_negative_checks(self):
        package = {"contract": {}, "decoder_recipe": validator.DECODER_RECIPES[2]}
        evidence = {"performed": False, "returned_original": True, "v6_cache_isolation": {
            "corrupt_header_rejected": True, "wrong_recipe_rejected": True,
            "rebuilt_v6": True, "original_unchanged": True}}
        with patch.object(validator, "diagnostic_outputs", return_value=validator.DIAGNOSTIC_OUTPUTS):
            validator.validate_recipe_switch(evidence, package, {}, {})
            for key in evidence["v6_cache_isolation"]:
                invalid = copy.deepcopy(evidence)
                invalid["v6_cache_isolation"][key] = False
                with self.assertRaises(ValueError):
                    validator.validate_recipe_switch(invalid, package, {}, {})


class OfflineRecipeSelectionTests(unittest.TestCase):
    def test_explicit_selection_and_legacy_defaults(self):
        self.assertEqual(offline_recipe.resolve_recipe("tensorrt", True), validator.DEFAULT_DECODER_RECIPE)
        self.assertIsNone(offline_recipe.resolve_recipe("cpu", True))
        self.assertIsNone(offline_recipe.resolve_recipe("tensorrt", False))
        for choice in validator.DECODER_RECIPES:
            self.assertEqual(offline_recipe.resolve_recipe("tensorrt", True, choice), choice)
            self.assertEqual(offline_recipe.recipe_arguments(choice), ["--feedback-decoder-recipe", choice])
            with self.assertRaisesRegex(ValueError, "requires --backend tensorrt"):
                offline_recipe.resolve_recipe("cpu", True, choice)
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                offline_recipe.resolve_recipe("tensorrt", False, choice)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            offline_recipe.resolve_recipe("tensorrt", True, "unknown")
        parser = argparse.ArgumentParser()
        offline_recipe.add_recipe_argument(parser)
        self.assertIsNone(parser.parse_args([]).feedback_decoder_recipe)
        self.assertEqual(parser.parse_args(["--feedback-decoder-recipe=" + validator.DECODER_RECIPES[2]]).feedback_decoder_recipe,
                         validator.DECODER_RECIPES[2])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
            parser.parse_args(["--feedback-decoder-recipe", validator.DEFAULT_DECODER_RECIPE,
                               "--feedback-decoder-recipe=" + validator.DECODER_RECIPES[2]])
        self.assertEqual(rejected.exception.code, 2)

    def test_actual_engine_recipe_must_match_and_have_identity(self):
        selected = validator.DECODER_RECIPES[2]
        meta = dict(decoder_recipe=selected, decoder_compile_recipe=validator.decoder_recipe(True, selected)[0],
                    decoder_engine=dict(path="engine.trt", sha256="a" * 64, payload_sha256="b" * 64, header="c" * 64))
        offline_recipe.validate_recipe_metadata(meta, selected)
        for field, changed in [("decoder_recipe", validator.DEFAULT_DECODER_RECIPE),
                               ("decoder_compile_recipe", validator.DIAGNOSTIC_RECIPE), ("decoder_engine", {})]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                offline_recipe.validate_recipe_metadata({**meta, field: changed}, selected)
        offline_recipe.validate_recipe_metadata({}, None)  # CPU and legacy outputs retain their ABI.

    def test_cpp_named_flag_preserves_old_positional_abi_and_rejects_bad_options(self):
        compiler = shutil.which("c++") or shutil.which("g++")
        self.assertIsNotNone(compiler, "C++ compiler is required for the source CLI check")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, binary = folder / "cli.cpp", folder / "cli"
            source.write_text(r'''#include "FeedbackDecoderRecipeCLI.h"
#include <iostream>
int main(int argc, char** argv) {
  try {
    auto choice = anchor::trt::ParseDecoderRecipeArgument(argc, argv);
    std::cout << anchor::trt::GetDiagnosticDecoderPolicy(choice.recipe).selector << "\n";
    for (int i=1; i<argc; ++i) std::cout << argv[i] << "\n";
    if (argv[argc] != nullptr) return 3;
    return 0;
  } catch (const std::exception&) { return 2; }
}
''')
            subprocess.run([compiler, "-std=c++17", "-I", str(root / "deploy/src"), str(source), "-o", str(binary)], check=True)
            positional = ["--numeric", "encoder.onnx", "decoder.onnx", "fk.xml", "config.yaml", "relocate", "reference"]
            def run(*args):
                return subprocess.run([str(binary), *args], text=True, capture_output=True)
            old = run(*positional)
            self.assertEqual(old.returncode, 0, old.stderr)
            self.assertEqual(old.stdout.splitlines(), [validator.DEFAULT_DECODER_RECIPE, *positional])
            for choice in validator.DECODER_RECIPES:
                for args in ([*positional, "--feedback-decoder-recipe", choice],
                             ["--feedback-decoder-recipe=" + choice, *positional]):
                    result = run(*args)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.splitlines(), [choice, *positional])
            for tail in (["--feedback-decoder-recipe"], ["--feedback-decoder-recipe="],
                         ["--feedback-decoder-recipe", "unknown"],
                         ["--feedback-decoder-recipe", validator.DECODER_RECIPES[2],
                          "--feedback-decoder-recipe=" + validator.DEFAULT_DECODER_RECIPE]):
                self.assertEqual(run(*positional, *tail).returncode, 2)


if __name__ == "__main__":
    unittest.main()
