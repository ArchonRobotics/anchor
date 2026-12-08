# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Trace integrity and official LeRobot round trips for both sim2sim architectures."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from deploy.utils.data_collection.sim_dataset import export_simulation, load_source, sha256


def source_fixture(root, *, feedback=False):
    root.mkdir()
    count, warmup, width = 6, 2, 1319 if feedback else 994
    qpos = np.zeros((count, 36), dtype=np.float64)
    qpos[:, 2:4] = [.76, 1]
    qpos[:, 7:] = np.arange(count)[:, None] * .012345678901
    qvel = np.arange(count * 35, dtype=np.float64).reshape(count, 35) * .00123456789
    action = np.full((count, 29), .125, dtype=np.float64)
    action[:, 0] = np.arange(count) / 16
    decoder = np.zeros((count, width), dtype=np.float64)
    decoder[:, :64] = np.arange(count)[:, None] / 8
    proprio = decoder[:, 388:1318] if feedback else decoder[:, 64:]
    proprio[:, 27:30] = qvel[:, 3:6].astype(np.float32)
    proprio[:, 291:320] = qpos[:, 7:].astype(np.float32)
    proprio[:, 581:610] = qvel[:, 6:].astype(np.float32)
    proprio[1:, 871:900] = action[:-1]
    torque = np.arange(count * 29, dtype=np.float64).reshape(count, 29) * .012345678901
    trace = {"qpos": qpos, "qvel": qvel, "action": action, "clipped_action": action.copy(),
             "token": decoder[:, :64].copy(), "encoder_input": np.zeros((count, 327)), "decoder_input": decoder,
             "q_target": action.copy(), "target_positions": np.zeros((count, 5, 3)),
             "robot_positions": np.zeros((count, 5, 3)), "torque": torque,
             "state_torque": np.concatenate([np.zeros((1, 29)), torque[:-1]]),
             "source_frame": np.r_[np.full(warmup, -1), np.arange(count - warmup)].astype(np.int64),
             "simulation_time_ns": np.arange(count, dtype=np.int64) * 20_000_000,
             "control_tick": np.arange(count, dtype=np.int64)}
    if feedback:
        trace.update(feedback_reconstructed_near=np.zeros((count, 180)),
                     feedback_selected_near=np.zeros((count, 180)), feedback_error=np.zeros((count, 144)))
        decoder[:, -1] = 1
    receipt = {"schema": "anchor_release_sim2sim_v1", "trace_schema": "anchor_sim2sim_trace_v2", "passed": True,
               "policy_hz": 50, "physics_hz": 200, "simulator": "mujoco",
               "reference_frame": "relocate" if feedback else "global",
               "warmup_ticks": warmup, "requested_motion_ticks": count - warmup, "completed_ticks": count,
               "completed_motion_ticks": count - warmup, "recorded_state_samples": count,
               "numeric_max_abs_error": {"token": 0., "fixed_token_action": 0., "end_to_end_action": 0.},
               "numeric_validation": {"samples": 1}, "numeric_atol": 1e-4, "numeric_rtol": 0,
               "sha256": {"model.onnx": "a" * 64}, "track_sha256": "b" * 64,
               "obs_architecture": "feedback" if feedback else "legacy", "error_source": "reference" if feedback else None,
               "joint_names": [f"joint_{index}" for index in range(29)],
               "engine": {"decoder_width": width, "backend": "onnxruntime_cpu", "feedback_diagnostics": feedback,
                          "mujoco_to_isaaclab": list(range(29)), "isaaclab_to_mujoco": list(range(29)),
                          "default_angles": [0.] * 29, "action_scale": [1.] * 29}}
    save_fixture(root, trace, receipt)
    return trace, receipt


def save_fixture(root, trace, receipt):
    np.savez_compressed(root / "trace.npz", **trace)
    receipt["trace_sha256"] = sha256(root / "trace.npz")
    (root / "acceptance.json").write_text(json.dumps(receipt))


class SourceTests(unittest.TestCase):
    def test_both_architectures_and_settling_preserve_actual_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            for feedback in (False, True):
                root = Path(temp) / str(feedback)
                trace, receipt = source_fixture(root, feedback=feedback)
                features, columns, metadata = load_source(root)
                self.assertEqual(len(columns["action"]), 4)
                self.assertEqual(len(columns), 25 if feedback else 22)
                np.testing.assert_array_equal(columns["observation.state"], trace["qpos"][2:, 7:])
                np.testing.assert_array_equal(columns["action.policy.q_target"], trace["q_target"][2:])
                np.testing.assert_array_equal(columns["observation.applied_torque"], trace["state_torque"][2:])
                np.testing.assert_array_equal(columns["observation.collection.control_tick"].ravel(), np.arange(2, 6))
                self.assertEqual(features["observation.state"]["dtype"], "float64")
                self.assertEqual(features["action"]["dtype"], "float32")
                self.assertEqual(features["observation.collection.simulation_time_ns"]["dtype"], "int64")
                self.assertEqual(metadata["source_acceptance"], receipt)
                _, settled, _ = load_source(root, include_settle=True)
                np.testing.assert_array_equal(settled["observation.collection.source_frame"].ravel(), [-1, -1, 0, 1, 2, 3])

    def test_rejects_failed_incomplete_old_and_unvalidated_sources(self):
        mutations = [lambda r: r.update(passed=False), lambda r: r.update(error="cleanup failed"),
                     lambda r: r.update(reference_frame="unsupported_frame"),
                     lambda r: r.update(trace_schema="v1"), lambda r: r.update(completed_ticks=5),
                     lambda r: r["numeric_validation"].update(samples=0),
                     lambda r: r["numeric_max_abs_error"].update(token=.001),
                     lambda r: r.update(trace_sha256="0" * 64)]
        with tempfile.TemporaryDirectory() as temp:
            for index, mutate in enumerate(mutations):
                with self.subTest(index=index):
                    source = Path(temp) / str(index)
                    _, receipt = source_fixture(source)
                    mutate(receipt)
                    (source / "acceptance.json").write_text(json.dumps(receipt))
                    output = Path(temp) / (str(index) + "_dataset")
                    with self.assertRaises(ValueError):
                        export_simulation(source, output, "test")
                    self.assertFalse(output.exists())

    def test_rejects_malformed_or_misaligned_trace_even_with_updated_hash(self):
        def alter(trace, name, value):
            trace[name][2, ...] = value
        mutations = [lambda t: t.update(q_target=t["q_target"][:, :28]),
                     lambda t: alter(t, "qpos", np.nan), lambda t: alter(t, "control_tick", 1),
                     lambda t: alter(t, "simulation_time_ns", 41_000_000),
                     lambda t: alter(t, "source_frame", 1), lambda t: alter(t, "state_torque", 7.),
                     lambda t: alter(t, "token", 4.), lambda t: alter(t, "qvel", 8.),
                     lambda t: alter(t, "q_target", 0.),
                     lambda t: t.update(simulation_time_ns=t["simulation_time_ns"].astype(np.float64)),
                     lambda t: t.update(feedback_error=np.zeros((6, 144)))]
        with tempfile.TemporaryDirectory() as temp:
            for index, mutate in enumerate(mutations):
                with self.subTest(index=index):
                    source = Path(temp) / str(index)
                    trace, receipt = source_fixture(source)
                    mutate(trace)
                    save_fixture(source, trace, receipt)
                    with self.assertRaises((ValueError, AssertionError)):
                        load_source(source)

    def test_does_not_overwrite_and_validates_export_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_fixture(root / "source")
            output = root / "existing"
            output.mkdir()
            marker = output / "keep"
            marker.write_text("keep")
            with self.assertRaises(FileExistsError):
                export_simulation(root / "source", output, "test")
            self.assertEqual(marker.read_text(), "keep")
            for task, seconds in (("", 1), ("test", 0), ("test", float("nan")), ("test", float("inf"))):
                with self.subTest(task=task, seconds=seconds), self.assertRaises(ValueError):
                    export_simulation(root / "source", root / "new", task, episode_seconds=seconds)
            self.assertFalse((root / "new").exists())


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "Run with run_collection.sh for the official reader")
class OfficialRoundTripTests(unittest.TestCase):
    def test_both_architectures_exact_values_statistics_and_episode_clocks(self):
        with tempfile.TemporaryDirectory() as temp:
            for feedback in (False, True):
                source, output = Path(temp) / (str(feedback) + "_source"), Path(temp) / (str(feedback) + "_dataset")
                source_fixture(source, feedback=feedback)
                report = export_simulation(source, output, "测试 ref motion", episode_seconds=.06, include_settle=feedback)
                self.assertTrue(report["passed"])
                self.assertEqual(report["episode_lengths"], [3, 3] if feedback else [3, 1])
                self.assertEqual(report["numeric_columns_checked"], 30 if feedback else 27)
                self.assertTrue(report["all_stats_recomputed"])
                self.assertEqual(json.loads((output / "meta/collection_report.json").read_text()), report)
                self.assertEqual(report["source_trace_sha256"], sha256(source / "trace.npz"))

    def test_failed_readback_is_never_marked_passed(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "source", Path(temp) / "dataset"
            source_fixture(source)
            with mock.patch("deploy.utils.data_collection.sim_dataset.verify_dataset", side_effect=ValueError("injected readback mismatch")):
                with self.assertRaisesRegex(ValueError, "readback mismatch"):
                    export_simulation(source, output, "test")
            report = json.loads((output / "meta/collection_report.json").read_text())
            self.assertFalse(report["passed"])
            self.assertIn("readback mismatch", report["error"])


if __name__ == "__main__":
    unittest.main()
