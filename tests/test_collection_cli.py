# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Real official LeRobot reader + collector transport/failure integration tests."""
import copy
import importlib.util
import json
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import msgpack
import numpy as np
import zmq

from test_pico_collection import fixture
if importlib.util.find_spec("lerobot") is None:
    raise unittest.SkipTest("Run with run_collection.sh for the official LeRobot reader")

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path(__file__).resolve().parents[1]


def packet_at(base, tick):
    packet = copy.deepcopy(base)
    packet.update(index=tick, feedback_state_index=[tick], feedback_control_tick=[tick],
                  feedback_inference_time_s=[1+tick*.02], state_time_monotonic_ns=1_000_000_000+tick*20_000_000,
                  publish_time_monotonic_ns=1_001_000_000+tick*20_000_000)
    return packet


class CollectorIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="anchor-collection-test-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def replay(self, config, packets):
        source = self.root / "source.jsonl"
        with source.open("w") as out:
            out.write(json.dumps({"topic": "robot_config", "data": config})+"\n")
            for packet in packets:
                out.write(json.dumps({"topic": "g1_debug", "data": packet})+"\n")
        command = [sys.executable, str(ROOT / "scripts/record_pico.py"), "--output", str(self.root/"dataset"),
                   "--task", "test collection", "--replay", str(source)]
        return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)

    def load(self):
        return LeRobotDataset("local/dataset", root=self.root/"dataset",
                              video_backend="pyav", tolerance_s=1e-4)

    def test_gap_duplicate_and_hold_never_form_fake_contiguous_rows(self):
        config, base = fixture()
        packets = [packet_at(base, i) for i in (1, 2, 4, 5, 5, 6, 7, 8)]
        packets[6]["sparse_has_live_window"] = [0]
        result = self.replay(config, packets)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        data = self.load()
        self.assertEqual(len(data), 6)
        self.assertEqual([data.meta.episodes[i]["length"] for i in range(4)], [2, 2, 1, 1])
        ticks = [int(data[i]["observation.feedback_v1.control_tick"]) for i in range(6)]
        self.assertEqual(ticks, [1, 2, 4, 5, 6, 8])
        for i in range(6):
            row = data[i]
            np.testing.assert_array_equal(row["action"].numpy(), row["observation.feedback_v1.decoder_input"][:64].numpy())
        report = json.loads((self.root/"dataset/meta/collection_report.json").read_text())
        self.assertEqual(report["rejected"], {"duplicate_or_reordered_tick": 1, "hold_window": 1})

    def test_session_change_fails_and_preserves_valid_segment(self):
        config, base = fixture()
        packets = [packet_at(base, 1), packet_at(base, 2)]
        packets[1]["feedback_deployment_session_id"] = "new-session"
        result = self.replay(config, packets)
        self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
        self.assertEqual(len(self.load()), 1)
        report = json.loads((self.root/"dataset/meta/collection_report.json").read_text())
        self.assertFalse(report["passed"])
        self.assertIn("session changed", report["error"])

    def test_body_token_example_is_numeric_and_marks_synthetic(self):
        from examples.lerobot_body_example import example_frame

        result = subprocess.run(
            [sys.executable, str(ROOT / "examples/lerobot_body_example.py"),
             "--output", str(self.root / "dataset"), "--frames", "2"],
            cwd=ROOT, text=True, capture_output=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        data = self.load()
        self.assertEqual(len(data), 2)
        self.assertEqual(data.meta.camera_keys, [])
        self.assertEqual(set(data.features), {"observation.state", "action", "timestamp",
                                             "frame_index", "episode_index", "index", "task_index"})
        for index in range(2):
            for key, value in example_frame(index).items():
                np.testing.assert_array_equal(data[index][key].numpy(), value)
        meta = json.loads((self.root/"dataset/meta/data_collection.json").read_text())
        self.assertTrue(meta["synthetic"])

    def test_live_local_zmq_uses_same_collector(self):
        self.live_local_zmq()

    def test_sigterm_finishes_current_episode(self):
        self.live_local_zmq(stop_signal=True)

    def live_local_zmq(self, stop_signal=False):
        config, base = fixture()
        context = zmq.Context()
        publisher = context.socket(zmq.PUB)
        publisher.setsockopt(zmq.LINGER, 0)
        port = publisher.bind_to_random_port("tcp://127.0.0.1")
        process = subprocess.Popen([sys.executable, str(ROOT/"scripts/record_pico.py"), "--output",
                                    str(self.root/"dataset"), "--task", "local ZMQ test", "--port", str(port),
                                    "--duration", "10" if stop_signal else ".2", "--startup-timeout", "20"],
                                   cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic()+30
            tick = 1
            ready_at = None
            signaled = False
            while process.poll() is None and time.monotonic() < deadline:
                publisher.send(b"robot_config"+msgpack.packb(config, use_bin_type=True))
                publisher.send(b"g1_debug"+msgpack.packb(packet_at(base, tick), use_bin_type=True))
                tick += 1
                if stop_signal and (self.root/"dataset/meta/collection_events.jsonl").exists():
                    if ready_at is None:
                        ready_at = time.monotonic()
                    if not signaled and time.monotonic()-ready_at > .15:
                        process.send_signal(signal.SIGTERM)
                        signaled = True
                time.sleep(.02)
            if process.poll() is None:
                process.kill()
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 0, stdout+stderr)
            data = self.load()
            self.assertGreater(len(data), 3)
            ticks = np.array([int(data[i]["observation.feedback_v1.control_tick"]) for i in range(len(data))])
            np.testing.assert_array_equal(np.diff(ticks), 1)
            if stop_signal:
                report = json.loads((self.root/"dataset/meta/collection_report.json").read_text())
                self.assertEqual(report["termination"], "SIGTERM")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            publisher.close()
            context.term()


if __name__ == "__main__":
    unittest.main()
