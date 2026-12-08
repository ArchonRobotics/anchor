# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Real CPU inference lifecycle regression; no DDS, GUI, robot, or private take.

The robot state is fixed. These checks prove input gating and reference selection,
not physical balance, realtime scheduling, or the production DDS lifecycle.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "deploy/scripts"))
from sim2sim import receive
from bind_feedback_runtime import bind_config
from select_policy import resolve_policy


class PolicyLifecycleTests(unittest.TestCase):
    def test_real_policy_prepare_pause_resume_timeout_eof_stop(self):
        self.exercise_policy(ROOT / "policy/super-anchor1",
                             ROOT / "policy/super-anchor1/observation_config.yaml", True)

    def test_release_v0_both_feedback_sources(self):
        for source in ("reference", "reconstructed"):
            with self.subTest(source=source):
                self.exercise_policy(ROOT / "policy/anchor_1_release_v0",
                    ROOT / "policy/anchor_1_release_v0/observation_config.yaml", True, source)

    @unittest.skipUnless(os.environ.get("ANCHOR_TEST_LEGACY_CHECKPOINT"), "Set ANCHOR_TEST_LEGACY_CHECKPOINT to test original legacy weights")
    def test_legacy_policy_prepare_pause_resume_timeout_eof_stop(self):
        self.exercise_policy(Path(os.environ["ANCHOR_TEST_LEGACY_CHECKPOINT"]),
                             ROOT / "config/observation_sparse_994.yaml", False)

    def exercise_policy(self, prefix, source_config, feedback, error_source="reconstructed"):
        policy = resolve_policy(prefix, source_config, repo_root=ROOT)
        binary = ROOT / "deploy/target/release/anchor_offline_policy"
        self.assertTrue(binary.is_file(), "Build the CPU adapter: scripts/build_cpp.sh cpu")
        deadline = time.monotonic() + 50
        decoder_width = 1319 if feedback else 994
        with tempfile.TemporaryDirectory(prefix="anchor-policy-lifecycle-") as tmp:
            folder = Path(tmp)
            config = bind_config(
                source_config, folder / "runtime_config",
                encoder_backend="tensorrt", checkpoint=prefix, repo_root=ROOT)
            with (folder / "controller.log").open("w") as log:
                process = subprocess.Popen(
                    [str(binary), str(policy["encoder"]), str(policy["decoder"]),
                     str(ROOT / "_assets/feedback_fk/g1_29dof_validated_v1.xml"),
                     str(config), "relocate"] + ([error_source] if feedback else []),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    text=True, bufsize=1, cwd=ROOT)
                try:
                    def read():
                        remaining = deadline - time.monotonic()
                        self.assertGreater(remaining, 0, "CPU lifecycle exceeded its 50 second budget")
                        return receive(process, timeout=min(remaining, 15))

                    meta = read()
                    self.assertEqual(meta["backend"], "onnxruntime_cpu")
                    self.assertEqual(meta["deployment_contract"], "anchor_feedback_v1" if feedback else "")
                    self.assertEqual(meta["decoder_width"], decoder_width)
                    self.assertTrue(meta["managed_lifecycle_supported"])
                    # Five repeated legal VR-5 frames; no personal recording.
                    pose = [[0., 0., .8], [.2, .2, 1.], [.2, -.2, 1.],
                            [0., .1, .08], [0., -.1, .08]]
                    request = {"root_pos": [0., 0., .8], "root_quat": [1., 0., 0., 0.],
                               "ang_vel": [0.] * 3, "q": meta["default_angles"], "dq": [0.] * 29,
                               "positions": pose * 5, "orientations": [[1., 0., 0., 0.]] * 25,
                               "managed_lifecycle": True}

                    def step(action=None, *, source_valid=True):
                        packet = dict(request, source_valid=source_valid)
                        if action is not None:
                            packet["control_action"] = action
                        process.stdin.write(json.dumps(packet, allow_nan=False) + "\n")
                        process.stdin.flush()
                        response = read()
                        target = np.asarray(response["q_target"])
                        self.assertEqual(target.shape, (29,))
                        self.assertTrue(np.isfinite(target).all())
                        if response["policy_executed"]:
                            for field, width in (("token", 64), ("action", 29), ("decoder_input", decoder_width)):
                                values = np.asarray(response[field])
                                self.assertEqual(values.shape, (width,))
                                self.assertTrue(np.isfinite(values).all())
                        return response

                    def standing(response):
                        self.assertEqual(response["lifecycle_state"], "STANDING")
                        self.assertFalse(response["requested_run"])
                        self.assertEqual(response["reference_state"], "standing")
                        self.assertTrue(response["policy_executed"])

                    def start_to_human():
                        response = step("start")
                        self.assertTrue(response["control_result"]["accepted"])
                        self.assertEqual(response["lifecycle_state"], "PREPARING")
                        successful_standing = 0
                        saw_wait_source = False
                        for _ in range(55):
                            self.assertTrue(response["policy_executed"])
                            self.assertTrue(response["requested_run"])
                            if response["reference_state"] == "human":
                                self.assertGreaterEqual(successful_standing, 50)
                                self.assertTrue(saw_wait_source)
                                self.assertEqual(response["lifecycle_state"], "TRACKING")
                                return
                            self.assertEqual(response["reference_state"], "standing")
                            self.assertIn(response["lifecycle_state"], ("PREPARING", "WAIT_SOURCE"))
                            saw_wait_source |= response["lifecycle_state"] == "WAIT_SOURCE"
                            successful_standing += 1
                            response = step()
                        self.fail("A fresh source did not become TRACKING after preparation")

                    first = step("start")
                    self.assertFalse(first["control_result"]["accepted"])
                    self.assertEqual(first["control_result"]["reason"], "not_ready")
                    self.assertEqual(first["lifecycle_state"], "INIT")
                    self.assertFalse(first["policy_executed"])
                    for _ in range(149):
                        response = step()
                        self.assertEqual(response["lifecycle_state"], "INIT")
                        self.assertFalse(response["policy_executed"])
                        self.assertEqual(response["reference_state"], "default_pd")
                    ready = step()
                    self.assertEqual(ready["lifecycle_state"], "READY")
                    self.assertFalse(ready["requested_run"])
                    self.assertFalse(ready["policy_executed"])

                    start_to_human()
                    paused = step("pause")
                    self.assertTrue(paused["control_result"]["accepted"])
                    standing(paused)
                    # Expire the old source watchdog while reception is closed.
                    # Resume must reset it when the newly prepared gate opens.
                    for _ in range(35):
                        standing(step())
                    start_to_human()

                    first_lost_tick = None
                    for missing_tick in range(1, 32):
                        response = step(source_valid=False)
                        if response["reference_state"] == "standing":
                            if first_lost_tick is None:
                                first_lost_tick = missing_tick
                            standing(response)
                        else:
                            self.assertEqual(response["reference_state"], "human")
                    self.assertIsNotNone(first_lost_tick)
                    self.assertGreaterEqual(first_lost_tick, 25, "Source hold fired before 500 ms")
                    for _ in range(35):
                        standing(step())  # Restored data alone cannot reauthorize motion.

                    start_to_human()
                    eof = step("eof")
                    self.assertTrue(eof["control_result"]["accepted"])
                    standing(eof)
                    for _ in range(12):
                        standing(step())
                    stopped = step("stop")
                    self.assertTrue(stopped["control_result"]["accepted"])
                    self.assertEqual(stopped["lifecycle_state"], "STOPPED")
                    self.assertEqual(stopped["reference_state"], "damping")
                    self.assertFalse(stopped["requested_run"])
                    self.assertFalse(stopped["policy_executed"])
                    np.testing.assert_array_equal(stopped["kp"], np.zeros(29))
                    np.testing.assert_array_equal(stopped["kd"], np.full(29, 8))
                    rejected = step("start")
                    self.assertFalse(rejected["control_result"]["accepted"])
                    self.assertEqual(rejected["lifecycle_state"], "STOPPED")
                finally:
                    try:
                        process.stdin.close()
                    except (BrokenPipeError, OSError):
                        pass
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)
                    process.stdout.close()
                self.assertEqual(process.returncode, 0, "CPU adapter must exit cleanly on stdin EOF")


if __name__ == "__main__":
    unittest.main()
