# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Reject fallback, stale plugins, and incomplete consumer routes in V7 evidence."""
import copy
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy/scripts"))
import validate_feedback_engine as validator


class CopyRecipeTests(unittest.TestCase):
    def test_recipe_has_distinct_identity_and_old_default(self):
        recipes = [validator.decoder_recipe(True, s) for s in validator.DECODER_RECIPES]
        self.assertEqual(len({r[0] for r in recipes}), 4)
        self.assertEqual(len({r[1] for r in recipes}), 4)
        self.assertEqual(recipes[3][2:], (1, (1, 1, 1)))
        self.assertEqual(validator.decoder_recipe(True), recipes[1])

    def test_plugin_code_changes_invalidate_cache_header(self):
        metadata = {"GPU": {"name": "test_GPU"}, "TensorRT_version": "10.13.3.9"}
        with patch.object(validator, "sha256", return_value="a" * 64), \
                patch.object(validator, "copy_barrier_implementation_sha", return_value="b" * 64):
            original = validator.expected_header(Path("decoder.onnx"), "decoder", "tensorrt", metadata, {}, True, validator.DECODER_RECIPES[3])
        with patch.object(validator, "sha256", return_value="a" * 64), \
                patch.object(validator, "copy_barrier_implementation_sha", return_value="c" * 64):
            changed = validator.expected_header(Path("decoder.onnx"), "decoder", "tensorrt", metadata, {}, True, validator.DECODER_RECIPES[3])
        self.assertNotEqual(original, changed)
        digest = "a" * 64
        for value in ("test_GPU", "0", validator.DIAGNOSTIC_V7_RECIPE + "10.13.3.9", ":copy178:" + "b"*64):
            digest = hashlib.sha256((digest + value).encode()).hexdigest()
        self.assertEqual(original, digest)

    def test_consumer_paths_and_plugin_identity_fail_closed(self):
        names = [f"boundary_{i:04d}" for i in range(178)]
        evidence = dict(plugin_name="AnchorFeedbackExactD2DCopy", plugin_version="1",
                        plugin_namespace="anchor_feedback", policy=validator.COPY_BARRIER_POLICY,
                        implementation_sha256="a"*64, count=178, original_layer_count=178,
                        all_original_consumers_rerouted=True, remaining_original_consumers=0,
                        routes=[dict(boundary=name, raw_tensor=f"__anchor_copy178_raw_{i:04d}", copy_layer=f"anchor_copy178_{i:04d}",
                                     original_consumers=[dict(layer_index=i, layer_name=f"consumer_{i}", input_index=0)])
                                for i, name in enumerate(names)])
        with patch.object(validator, "copy_barrier_implementation_sha", return_value="a"*64):
            validator.validate_copy_barriers(evidence, names)
            cases = []
            for key, value in [("implementation_sha256", "b"*64), ("count", 177),
                               ("all_original_consumers_rerouted", False), ("remaining_original_consumers", 1),
                               ("policy", "alias_no_op"), ("count", True), ("original_layer_count", 177)]:
                bad = copy.deepcopy(evidence); bad[key] = value; cases.append(bad)
            for mutate in (lambda v: v["routes"].pop(),
                           lambda v: v["routes"][0].update(original_consumers=[]),
                           lambda v: v["routes"][0].update(raw_tensor=names[0]),
                           lambda v: v["routes"][0].update(boundary=names[1]),
                           lambda v: v["routes"][0]["original_consumers"][0].update(layer_index=1)):
                bad = copy.deepcopy(evidence); mutate(bad); cases.append(bad)
            for bad in cases:
                with self.subTest(bad=bad.get("implementation_sha256")), self.assertRaises(ValueError):
                    validator.validate_copy_barriers(bad, names)

    def test_graph_ready_required_in_both_requested_phases_and_all_orders(self):
        evidence = {"phases": []}
        for phase in validator.GRAPH_PHASES:
            status = "fallback" if phase == "fallback" else "disabled" if phase.endswith("graph_off") else "ready"
            state = dict(status=status, nodes=200 if status == "ready" else 0,
                         reason="explicit acceptance fallback" if status == "fallback" else "")
            evidence["phases"].append(dict(name=phase, orders=[dict(name=order, graph={r: dict(state) for r in ("encoder", "decoder")})
                                                             for order in validator.GRAPH_ORDERS]))
        validator.require_ready_graph_phases(evidence)
        for phase_index in (1, 4):
            for order_index in range(3):
                for role in ("encoder", "decoder"):
                    bad = copy.deepcopy(evidence)
                    bad["phases"][phase_index]["orders"][order_index]["graph"][role] = dict(status="fallback", nodes=0, reason="capture unsupported")
                    with self.assertRaises(ValueError):
                        validator.require_ready_graph_phases(bad)
        with self.assertRaises(ValueError):
            validator.require_ready_graph_phases({"phases": []})

    def test_cache_probe_cannot_skip_plugin_identity_rejection(self):
        package = dict(contract={}, decoder_recipe=validator.DECODER_RECIPES[3])
        evidence = dict(performed=False, returned_original=True, v7_cache_isolation={
            "corrupt_header_rejected": True, "wrong_recipe_rejected": True,
            "rebuilt_v7": True, "original_unchanged": True,
            "wrong_plugin_identity_rejected": True, "plugin_creator_mismatch_rejected": True})
        with patch.object(validator, "diagnostic_outputs", return_value=validator.DIAGNOSTIC_OUTPUTS):
            validator.validate_recipe_switch(evidence, package, {}, {})
            for key in evidence["v7_cache_isolation"]:
                bad = copy.deepcopy(evidence); bad["v7_cache_isolation"][key] = False
                with self.assertRaises(ValueError):
                    validator.validate_recipe_switch(bad, package, {}, {})


if __name__ == "__main__":
    unittest.main()
