# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Remote viewing must copy real simulator state without driving a second simulation."""
import json
import struct
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import mujoco
import numpy as np
import zmq

from deploy.scripts import run_sim_loop
from deploy.utils.mujoco_sim.configs import SimLoopConfig
from deploy.utils.mujoco_sim.remote_view import SCHEMA, SimViewServer, apply_state
from deploy.utils.mujoco_sim.wireless_input import SimWirelessInput
from scripts.unitree_remote import decode_packet, notification_handles


class FakeSocket:
    def __init__(self, request=None, backpressure=False):
        self.request, self.reply, self.backpressure = request, None, backpressure
        self.reads = 0

    def recv_multipart(self, flags):
        assert flags == zmq.DONTWAIT
        self.reads += 1
        if self.request is None:
            raise zmq.Again()
        request, self.request = self.request, None
        return [json.dumps(request).encode()]

    def send(self, value, flags):
        assert flags == zmq.DONTWAIT
        if self.backpressure:
            raise zmq.Again()
        self.reply = json.loads(value)


class RemoteViewTests(unittest.TestCase):
    def test_r3_ble_packet_maps_buttons_axes_and_rejects_uncalibrated_input(self):
        values, battery = decode_packet(struct.pack("<4fH2B", .25, -.5, .75, -1., 16 | 2, 100, 28))
        self.assertEqual(values, dict(keys=18, lx=.25, rx=-.5, ry=.75, ly=-1.))
        self.assertEqual(battery, 100)
        damaged = struct.pack("<4fH2B", .25, -1.39, float("nan"), -.5, 16, 100, 0)
        limited, _ = decode_packet(damaged, ignore_right_stick=True)
        self.assertEqual(limited, dict(keys=16, lx=.25, ly=-.5, rx=0., ry=0.))
        with self.assertRaises(ValueError):
            decode_packet(struct.pack("<4fH2B", 1.39, 0., 0., 0., 0, 100, 0), ignore_right_stick=True)
        for data in (bytes(19), struct.pack("<4fH2B", 0., -1.39, 0., 0., 0, 100, 0),
                     struct.pack("<4fH2B", float("nan"), 0., 0., 0., 0, 100, 0)):
            with self.assertRaises(ValueError):
                decode_packet(data)
        descriptors = """handle = 0x000d, uuid = 00002902-0000-1000-8000-00805f9b34fb
handle = 0x0023, uuid = 0000ffe1-0000-1000-8000-00805f9b34fb
handle = 0x0024, uuid = 00002902-0000-1000-8000-00805f9b34fb"""
        self.assertEqual(notification_handles(descriptors), (35, 36))
        for text in ("", descriptors.replace("00002902", "00002803"), descriptors + "\n" + descriptors):
            with self.assertRaises(ValueError):
                notification_handles(text)

    def test_wireless_lowstate_layout_expiry_and_invalid_input(self):
        remote = SimWirelessInput()
        self.assertEqual(remote.read(), bytes(40))
        with patch("deploy.utils.mujoco_sim.wireless_input.time.monotonic", return_value=1.):
            remote.receive(SimpleNamespace(keys=1 << 4, lx=.25, ly=-.5, rx=.75, ry=-1.))
            packet = remote.read()
        self.assertEqual(len(packet), 40)
        self.assertEqual(struct.unpack("<2BH5f16x", packet), (254, 239, 16, .25, .75, -1., 0., -.5))
        with patch("deploy.utils.mujoco_sim.wireless_input.time.monotonic", return_value=1.5):
            self.assertEqual(remote.read(), remote.STALE)
            remote.receive(SimpleNamespace(keys=0, lx=0., ly=0., rx=0., ry=0.))
            self.assertEqual(struct.unpack_from("<H", remote.read(), 2)[0], 0)
            remote.receive(SimpleNamespace(keys=0, lx=float("nan"), ly=0., rx=0., ry=0.))
            self.assertEqual(remote.read(), remote.STALE)

    def server(self, request=None, backpressure=False):
        server = SimViewServer.__new__(SimViewServer)
        server.signature, server.session, server.pending = "model", "session", None
        server.socket = FakeSocket(request, backpressure)
        return server

    def test_support_is_explicit_idempotent_and_cannot_modify_joints(self):
        data = SimpleNamespace(qpos=np.array([1., 2.]), qvel=np.zeros(2), time=5.)
        band = SimpleNamespace(enable=True)
        for _ in range(2):
            server = self.server({"op": "support", "enabled": False, "session": "session"})
            server.poll(data, band)
            self.assertFalse(band.enable)
            self.assertEqual(server.socket.reply["qpos"], [1., 2.])
            self.assertFalse(server.socket.reply["support_enabled"])
        server = self.server({"op": "support", "enabled": "false", "session": "session"})
        server.poll(data, band)
        self.assertFalse(server.socket.reply["ok"])
        server = self.server({"op": "set_qpos", "qpos": [0, 0]})
        server.poll(data, band)
        self.assertFalse(server.socket.reply["ok"])
        np.testing.assert_array_equal(data.qpos, [1, 2])
        band.enable = True
        server = self.server({"op": "support", "enabled": False, "session": "previous-simulator"})
        server.poll(data, band)
        self.assertTrue(band.enable)
        self.assertFalse(server.socket.reply["ok"])

    def test_missing_or_slow_viewer_does_not_wait_or_drain_unbounded_requests(self):
        data = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2), time=0.)
        server = self.server()
        server.poll(data, None)
        self.assertIsNone(server.pending)
        server = self.server({"op": "state"}, backpressure=True)
        for _ in range(10):
            server.poll(data, None)
        self.assertEqual(server.socket.reads, 1)
        server.socket.backpressure = False
        server.poll(data, None)
        self.assertIsNone(server.pending)
        self.assertEqual(server.socket.reply["sim_time"], 0.)

    def test_snapshot_copies_pose_and_time_but_never_steps_physics(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>')
        data = mujoco.MjData(model)
        pose = data.qpos.copy(); pose[:3] = [1, 2, 3]
        reply = dict(ok=True, schema=SCHEMA, model_signature="model", session="session",
                     sim_time=12.5, support_enabled=False, qpos=pose.tolist(), qvel=[0.]*model.nv)
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("Viewer must not simulate")):
            apply_state(model, data, reply, "model")
        np.testing.assert_array_equal(data.qpos, pose)
        self.assertEqual(data.time, 12.5)
        for replacement in ({"schema": "unsupported_contract"}, {"model_signature": "other"}, {"qpos": [0.]},
                            {"sim_time": float("nan")}, {"qvel": [float("nan")]*model.nv}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                apply_state(model, data, {**reply, **replacement}, "model")

    def test_multipart_request_is_rejected_without_breaking_rep_state(self):
        endpoint = "inproc://sim-view-" + str(uuid.uuid4())
        context = zmq.Context.instance()
        with context.socket(zmq.REP) as socket, context.socket(zmq.REQ) as client:
            socket.bind(endpoint); client.connect(endpoint)
            server = self.server(); server.socket = socket
            data = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2), time=0.)
            client.send_multipart([b'{"op":"state"}', b'extra'])
            self.assertTrue(socket.poll(100))
            server.poll(data, None)
            self.assertFalse(client.recv_json()["ok"])
            client.send_json({"op": "state"})
            self.assertTrue(socket.poll(100))
            server.poll(data, None)
            self.assertTrue(client.recv_json()["ok"])
            client.send(b'[' * 1100 + b'0' + b']' * 1100)
            self.assertTrue(socket.poll(100))
            server.poll(data, None)
            self.assertFalse(client.recv_json()["ok"])
            client.send_json({"op": "state"})
            self.assertTrue(socket.poll(100))
            server.poll(data, None)
            self.assertTrue(client.recv_json()["ok"])

    def test_robot_network_and_wrong_scene_rejected_before_dds(self):
        config = SimLoopConfig()
        config.interface = "eth0"
        with patch.object(run_sim_loop, "init_channel") as channel:
            with self.assertRaisesRegex(ValueError, "loopback"):
                run_sim_loop.main(config)
        channel.assert_not_called()
        for changes in ({"mujoco_robot_model": "dex3"}, {"mujoco_scene": Path("other.xml")},
                        {"remote_view_port": 0}):
            config = SimLoopConfig(remote_view_port=5560)
            for name, value in changes.items():
                setattr(config, name, value)
            with patch.object(run_sim_loop, "init_channel") as channel, self.assertRaises(ValueError):
                run_sim_loop.main(config)
            channel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
