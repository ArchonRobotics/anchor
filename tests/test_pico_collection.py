# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Boundary tests for data that may become a training example."""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deploy.utils.data_collection.pico_collection import (
    BODY_FIELDS, DropFrame, FrameBuilder, add_extensions, load_extensions,
)


def fixture():
    config = {
        "policy_state_schema": "anchor_policy_state_v1", "policy_state_schema_version": 1,
        "policy_state_same_tick_available": True, "policy_state_clock_id": "test-clock",
        "control_frequency": 50,
        "policy_state_joint_metadata_json": json.dumps({
            "joint_names": [f"joint_{i}" for i in range(29)],
            "action_joint_names": [f"joint_{i}" for i in range(29)]}),
        "feedback_diagnostics_available": True, "feedback_diagnostics_schema_version": 1,
        "feedback_diagnostics_schema": "anchor_feedback_diagnostics_v1",
        "feedback_diagnostics_outputs": "feedback_reconstructed_near:180,feedback_selected_near:180,feedback_error:144",
        "feedback_deployment_session_id": "test-session", "error_source": "reconstructed",
        "feedback_decoder_onnx_sha256": "a"*64, "feedback_encoder_onnx_sha256": "b"*64,
        "feedback_contract_sha256": "c"*64, "feedback_observation_config_sha256": "d"*64,
        "reference_fk_model_sha256": "e"*64, "encoder_file": "test.onnx", "is_using_encoder": True,
    }
    message = {wire: [0]*width for wire, (_, width, _) in BODY_FIELDS.items()}
    decoder = np.arange(1319, dtype=np.float32)/1000
    decoder[-1] = 0
    message.update({
        "index": 4, "policy_state_schema_version": 1, "policy_state_same_tick": True,
        "feedback_state_index": [4], "feedback_schema_version": [1], "feedback_diagnostics_valid": [1],
        "feedback_control_tick": [4], "feedback_error_source": [0], "feedback_inference_time_s": [1.01],
        "feedback_deployment_session_id": "test-session", "feedback_decoder_input": decoder.tolist(),
        "feedback_reconstructed_near": [0]*180, "feedback_selected_near": [0]*180,
        "feedback_error": [0]*144, "feedback_raw_action": [0]*29,
        "feedback_clipped_action": [0]*29, "feedback_q_target": [0]*29,
        "state_time_monotonic_ns": 1_000_000_000, "publish_time_monotonic_ns": 1_010_000_000,
        "state_time_unix_ns": 1793952000123456789, "publish_time_unix_ns": 1793952000133456789,
        "base_quat": [1, 0, 0, 0], "body_torso_quat": [1, 0, 0, 0], "sparse_has_live_window": [1],
    })
    return config, message


class CollectionTests(unittest.TestCase):
    def test_documented_extension_preserves_core_and_declares_synthetic_values(self):
        config, message = fixture()
        builder = FrameBuilder(config)
        frame, context = builder.build(message, 2_000_000_000, 3_000_000_000)
        core = {key: value.copy() for key, value in frame.items()}
        adapters, features = load_extensions(["examples.collection_extension:make_adapter"], builder.features)
        try:
            result = add_extensions(frame, context, adapters)
            self.assertEqual(set(result), set(features))
            self.assertTrue(adapters[0].metadata["synthetic"])
            self.assertEqual(result["observation.extension.example.value"].item(), context.control_tick)
            self.assertTrue(result["observation.extension.example.valid"].item())
            self.assertEqual(result["observation.extension.example.source_monotonic_ns"].item(), context.source_monotonic_ns)
            for key, expected in core.items():
                np.testing.assert_array_equal(result[key], expected)
            for key, spec in adapters[0].features.items():
                self.assertEqual(result[key].shape, spec["shape"])
                self.assertEqual(result[key].dtype, np.dtype(spec["dtype"]))
        finally:
            for adapter in adapters:
                adapter.close()

    def test_simulator_sensor_semantics_and_values_are_preserved_without_relabeling(self):
        semantics = {
            "isaacsim_dds_bridge": "PhysX link-origin finite differences; local R^T * (a_world - gravity_world)",
            "mujoco_dds_bridge": "World-frame base qacc; torso acceleration unavailable",
            "unitree_dds": "Each hardware IMU's local proper acceleration",
        }
        for producer, acceleration in semantics.items():
            with self.subTest(producer=producer):
                config, message = fixture()
                config.update(producer_kind=producer, policy_state_acceleration_semantics=acceleration)
                if producer == "isaacsim_dds_bridge":
                    config.update(policy_state_effort_semantics="Last explicit PD command; not an effort sensor",
                                  policy_state_motor_error_semantics="Hardware faults are not simulated; zero-filled")
                message.update(base_accel=[1., 2., 9.81], body_torso_accel=[3., 4., 9.7],
                               motor_torque=list(range(29)))
                builder = FrameBuilder(config)
                frame, _ = builder.build(message, 2_000_000_000, 3_000_000_000)
                self.assertEqual(builder.metadata["robot_config"], config)
                self.assertEqual(builder.metadata["acceleration_semantics"], acceleration)
                np.testing.assert_array_equal(frame["observation.imu_acceleration"],
                                              np.array(message["base_accel"], np.float32))
                np.testing.assert_array_equal(frame["observation.torso_imu_acceleration"],
                                              np.array(message["body_torso_accel"], np.float32))
                np.testing.assert_array_equal(frame["observation.effort"],
                                              np.array(message["motor_torque"], np.float32))
                changed = dict(config, producer_kind="different_simulator")
                with self.assertRaisesRegex(ValueError, "identity"):
                    builder.check_config(changed)

    def test_exact_token_slices_and_nanosecond_precision(self):
        config, message = fixture()
        builder = FrameBuilder(config)
        frame, context = builder.build(message, 2_000_000_000, 1793952000143456789)
        self.assertEqual(set(frame), set(builder.features))
        np.testing.assert_array_equal(frame["action"], np.array(message["feedback_decoder_input"][:64], np.float32))
        np.testing.assert_array_equal(frame["observation.raw_proprio"], np.array(message["feedback_decoder_input"][388:1318], np.float32))
        self.assertEqual(frame["observation.collection.state_time_unix_ns"].item(), 1793952000123456789)
        self.assertEqual(context.control_tick, 4)

    def test_reject_mixed_tick_malformed_stale_or_nonfinite(self):
        changes = [
            {"feedback_state_index": [5]}, {"policy_state_same_tick": False},
            {"body_q": [0]*28}, {"base_quat": [0]*4}, {"body_dq": [float("nan")]*29},
            {"publish_time_monotonic_ns": 2_000_000_000},
            {"state_time_unix_ns": 1793952000123456789.0},
            {"feedback_error_source": [1]}, {"feedback_diagnostics_valid": [0]},
        ]
        for change in changes:
            with self.subTest(change=change):
                config, message = fixture()
                message.update(change)
                with self.assertRaises(DropFrame):
                    FrameBuilder(config).build(message, 2_000_000_000, 3_000_000_000)

    def test_duplicate_hold_and_session_change(self):
        config, message = fixture()
        builder = FrameBuilder(config)
        builder.build(message, 2_000_000_000, 3_000_000_000)
        with self.assertRaisesRegex(DropFrame, "duplicate"):
            builder.build(message, 2_000_000_001, 3_000_000_001)
        message["sparse_has_live_window"] = [0]
        with self.assertRaisesRegex(DropFrame, "hold_window"):
            FrameBuilder(config).build(message, 2_000_000_000, 3_000_000_000)
        FrameBuilder(config, include_hold=True).build(message, 2_000_000_000, 3_000_000_000)
        message["feedback_deployment_session_id"] = "restarted"
        with self.assertRaisesRegex(ValueError, "session changed"):
            FrameBuilder(config).build(message, 2_000_000_000, 3_000_000_000)
        other = copy.deepcopy(config)
        other["feedback_decoder_onnx_sha256"] = "f"*64
        with self.assertRaisesRegex(ValueError, "identity"):
            builder.check_config(other)

    def test_numeric_extension_rejects_nonfinite_and_nonnumeric_features(self):
        config, message = fixture()
        builder = FrameBuilder(config)
        key = "observation.extension.confidence"
        adapter = SimpleNamespace(
            features={key: {"dtype": "float32", "shape": (1,), "names": ["confidence"]}},
            sample=lambda context: {key: np.array([.5], np.float32)}, close=Mock(),
        )
        factory = SimpleNamespace(make_adapter=lambda: adapter)
        with patch("deploy.utils.data_collection.pico_collection.importlib.import_module", return_value=factory):
            adapters, features = load_extensions(["test_numeric:make_adapter"], builder.features)
        frame, context = builder.build(message, 2_000_000_000, 3_000_000_000)
        frame = add_extensions(frame, context, adapters)
        self.assertEqual(set(frame), set(features))
        np.testing.assert_array_equal(frame[key], np.array([.5], np.float32))
        sample = adapters[0].sample(context)
        sample[key][0] = np.nan
        adapters[0].sample = lambda context: sample
        with self.assertRaisesRegex(DropFrame, "Nonfinite"):
            add_extensions({}, context, adapters)
        adapter.features[key]["dtype"] = "image"
        with patch("deploy.utils.data_collection.pico_collection.importlib.import_module", return_value=factory):
            with self.assertRaisesRegex(ValueError, "numeric vectors"):
                load_extensions(["test_numeric:make_adapter"], builder.features)
        adapter.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
