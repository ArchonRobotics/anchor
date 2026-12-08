# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Isaac transport, frame conversion and PD checks without loading Kit in unittest."""
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from isaac_bridge import IsaacBridge, JsonSocket, apply_state, joint_indices, rotation_matrix
import isaac_sim_worker as worker
from isaac_sim_worker import Physics, isaac_version, link_imu, motor_properties, prepare_urdf


class VersionTests(unittest.TestCase):
    def test_pip_version_is_read_once_without_loading_isaac(self):
        with patch.object(worker.importlib.metadata, "version", return_value="5.1.0.0") as version, \
                patch.object(worker.importlib.util, "find_spec") as find_spec:
            self.assertEqual(isaac_version(), "5.1.0.0")
            version.assert_called_once_with("isaacsim")
            find_spec.assert_not_called()

    def test_standalone_version_comes_from_installation_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "python_packages/isaacsim/__init__.py"
            package.parent.mkdir(parents=True)
            package.touch()
            installed = "5.1.0-rc.19+release.26219.9c81211b.gl"
            (root / "VERSION").write_text(installed+"\n")
            with patch.object(worker.importlib.metadata, "version", side_effect=worker.importlib.metadata.PackageNotFoundError), \
                    patch.object(worker.importlib.util, "find_spec", return_value=SimpleNamespace(origin=str(package))):
                self.assertEqual(isaac_version(), installed)
                (root / "VERSION").write_text("6.0.0\n")
                with self.assertRaisesRegex(RuntimeError, "targets Isaac Sim 5.1; found 6.0.0"):
                    isaac_version()
                (root / "VERSION").unlink()
                with self.assertRaisesRegex(RuntimeError, "Cannot read Isaac Sim version"):
                    isaac_version()

    def test_unsupported_pip_version_fails_before_app_start(self):
        with patch.object(worker.importlib.metadata, "version", return_value="4.5.0.0"):
            with self.assertRaisesRegex(RuntimeError, "targets Isaac Sim 5.1; found 4.5.0.0"):
                isaac_version()


class BridgeTests(unittest.TestCase):
    def test_transport_preserves_buffered_packets_and_reports_eof_timeout_error(self):
        a, b = socket.socketpair()
        with a, b:
            wire = JsonSocket(a)
            b.sendall(b'{"tick": 1}\n{"tick": 2}\n')
            self.assertEqual(wire.receive(), {"tick": 1})
            self.assertEqual(wire.receive(), {"tick": 2})
            with self.assertRaises(TimeoutError):
                wire.receive(timeout=.001)
            b.sendall(json.dumps({"error": "bad asset"}).encode()+b"\n")
            with self.assertRaisesRegex(RuntimeError, "bad asset"):
                wire.receive()
            b.close()
            with self.assertRaises(EOFError):
                wire.receive()

    def test_joint_order_is_name_based_and_rejects_extra_or_missing_dofs(self):
        expected = [f"j{i}" for i in range(29)]
        actual = expected[::2]+expected[1::2]
        indices = joint_indices(actual, expected)
        self.assertEqual([actual[i] for i in indices], expected)
        for invalid in (actual[:-1], actual+["finger"], actual[:-1]+[actual[0]]):
            with self.assertRaises(ValueError):
                joint_indices(invalid, expected)

    def test_state_is_atomic_and_rejects_stale_clock_and_nonfinite_values(self):
        data = SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35), ctrl=np.zeros(29), time=0.)
        packet = dict(qpos=[0, 0, .76, 1, 0, 0, 0]+[0]*29,
                      qvel=[0]*35, torque=[1]*29, time=.02, physics_steps=4)
        apply_state(data, packet, 4)
        self.assertEqual(data.time, .02)
        np.testing.assert_equal(data.ctrl, 1)
        for bad in (dict(physics_steps=0), dict(time=.01), dict(qvel=[float("nan")]*35),
                    dict(qpos=[0]*36), dict(torque=[0]*28)):
            with self.assertRaises(ValueError):
                apply_state(data, {**packet, **bad}, 4)
            self.assertEqual(data.time, .02)

    def test_live_bridge_sends_full_pd_and_tracks_single_physics_step(self):
        packet = dict(qpos=[0, 0, .76, 1, 0, 0, 0]+[0]*29,
                      qvel=[0]*35, torque=[1]*29, time=.005, physics_steps=1,
                      base_acceleration=[0, 0, 9.81])
        sent = []
        bridge = IsaacBridge.__new__(IsaacBridge)
        bridge.steps = 0
        bridge.wire = SimpleNamespace(send=sent.append, receive=lambda: packet)
        data = SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35), ctrl=np.zeros(29), time=0.)
        values = [np.full(29, value) for value in (.1, 2., .3, .4, .5)]
        result = bridge.step_command(*values[:3], data, dq_target=values[3], tau_ff=values[4],
                                     support_enabled=True)
        self.assertIs(result, packet)
        self.assertEqual(bridge.steps, 1)
        self.assertEqual(data.time, .005)
        self.assertEqual(sent[0]["dq_target"], [.4]*29)
        self.assertEqual(sent[0]["tau_ff"], [.5]*29)
        self.assertEqual(sent[0]["substeps"], 1)
        self.assertIs(sent[0]["support_enabled"], True)
        for invalid in ({"substeps": True}, {"substeps": 0}, {"support_enabled": 1}):
            with self.assertRaises(ValueError):
                bridge.step_command(*values[:3], data, dq_target=values[3], tau_ff=values[4],
                                     **({"support_enabled": False} | invalid))
        self.assertEqual(len(sent), 1)

    def test_urdf_meshes_resolve_without_modifying_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "robot_description"
            source = root / "urdf/g1_brainco/main.urdf"
            source.parent.mkdir(parents=True)
            mesh = root / "meshes/pelvis.stl"
            mesh.parent.mkdir()
            mesh.write_bytes(b"fixture")
            original = '<robot><link><visual><geometry><mesh filename="package://robot_description/meshes/pelvis.stl"/></geometry></visual></link></robot>'
            source.write_text(original)
            output = Path(tmp) / "import.urdf"
            hashes = prepare_urdf(source, output)
            self.assertEqual(source.read_text(), original)
            self.assertEqual(ET.parse(output).find(".//mesh").get("filename"), str(mesh))
            self.assertEqual(set(hashes), {str(source), str(mesh)})
            mesh.unlink()
            with self.assertRaises(FileNotFoundError):
                prepare_urdf(source, output)

    def test_physx_loop_maps_torques_and_recomputes_each_substep(self):
        physics = Physics.__new__(Physics)
        physics.app = SimpleNamespace(is_running=lambda: True)
        physics.indices = np.arange(28, -1, -1)
        physics.limits = np.tile([-2., 2.], (29, 1))
        physics.steps, physics.render = 0, False
        q, dq, efforts = np.zeros((1, 29)), np.zeros((1, 29)), []

        def effort(value, joint_indices):
            np.testing.assert_equal(joint_indices, physics.indices)
            efforts.append(value.copy())

        def step(render):
            self.assertFalse(render)
            q[:] += .1

        physics.world = SimpleNamespace(is_playing=lambda: True, step=step)
        physics.robot = SimpleNamespace(get_joint_positions=lambda: q, get_joint_velocities=lambda: dq,
                                        set_joint_efforts=effort)
        physics.state = lambda: {"physics_steps": physics.steps}
        result = physics.step(dict(q_target=[.25]*28+[10.], kp=[10.]*29, kd=[1.]*29))
        self.assertEqual(result, {"physics_steps": 4})
        np.testing.assert_allclose([v[0, 0] for v in efforts], [2., 1.5, .5, -.5], atol=1e-12)
        np.testing.assert_equal([v[0, -1] for v in efforts], [2.]*4)

    def test_root_velocity_uses_body_angular_axes_and_pelvis_origin(self):
        physics = Physics.__new__(Physics)
        quaternion = np.array([2**-.5, 0, 0, 2**-.5])
        rot = rotation_matrix(quaternion)
        omega = np.array([1., 2., 3.])
        physics.root_com = np.array([.1, 0, 0])
        physics.indices = np.arange(28, -1, -1)
        physics.steps, physics.torque = 4, np.zeros(29)
        physics.robot = SimpleNamespace(
            get_world_poses=lambda: (np.array([[1., 2, .76]]), quaternion[None]),
            get_velocities=lambda: np.concatenate((np.cross(omega, rot@physics.root_com), omega))[None],
            get_joint_positions=lambda: np.arange(29)[None],
            get_joint_velocities=lambda: np.arange(29)[None])
        state = physics.state()
        np.testing.assert_allclose(state["qvel"][:3], 0., atol=1e-12)
        np.testing.assert_allclose(state["qvel"][3:6], [2, -1, 3], atol=1e-12)
        np.testing.assert_equal(state["qpos"][7:], np.arange(28, -1, -1))
        self.assertEqual(state["time"], .02)

    def test_live_pd_support_sensors_and_render_have_independent_rates(self):
        physics = Physics.__new__(Physics)
        physics.app = SimpleNamespace(is_running=lambda: True)
        physics.indices = np.arange(29)
        physics.limits = np.tile([-2., 2.], (29, 1))
        physics.steps, physics.render, physics.live_imu = 0, True, True
        calls, efforts = [], []
        physics.pin_support = lambda: calls.append("support")
        physics.update_imu = lambda: calls.append("imu")
        physics.world = SimpleNamespace(is_playing=lambda: True,
                                        step=lambda render: calls.append("step"),
                                        render=lambda: calls.append("render"))
        physics.robot = SimpleNamespace(get_joint_positions=lambda: np.zeros((1, 29)),
                                        get_joint_velocities=lambda: np.full((1, 29), .1),
                                        set_joint_efforts=lambda value, joint_indices: efforts.append(value.copy()))
        physics.state = lambda: {"physics_steps": physics.steps}
        request = dict(q_target=[.25]*29, kp=[2.]*29, kd=[3.]*29,
                       dq_target=[.2]*29, tau_ff=[.5]*29, substeps=1, support_enabled=True)
        self.assertEqual(physics.step(request), {"physics_steps": 1})
        self.assertEqual(calls, ["support", "step", "support", "imu"])
        np.testing.assert_allclose(efforts[0], 1.3)
        for _ in range(3):
            physics.step({**request, "support_enabled": False, "tau_ff": [100.]*29})
        self.assertEqual(physics.steps, 4)
        self.assertEqual(calls.count("support"), 2)
        self.assertEqual(calls.count("imu"), 4)
        self.assertEqual(calls.count("render"), 1)
        np.testing.assert_array_equal(efforts[-1], np.full((1, 29), 2.))
        for invalid in ({"kp": [-1.]*29}, {"kd": [-1.]*29}, {"substeps": 2},
                        {"support_enabled": 1}, {"dq_target": [0.]*28}, {"tau_ff": [np.nan]*29}):
            with self.assertRaises(ValueError):
                physics.step({**request, **invalid})
        self.assertEqual(physics.steps, 4)

    def test_support_pins_only_root_pose_and_velocity(self):
        physics = Physics.__new__(Physics)
        physics.support_pose = np.array([1., 2., .76, 1., 0., 0., 0.])
        poses, velocities = [], []
        physics.robot = SimpleNamespace(set_world_poses=lambda p, q: poses.append((p, q)),
                                        set_velocities=velocities.append)
        physics.pin_support()
        np.testing.assert_array_equal(poses[0][0], [[1., 2., .76]])
        np.testing.assert_array_equal(poses[0][1], [[1., 0., 0., 0.]])
        np.testing.assert_array_equal(velocities[0], np.zeros((1, 6)))

    def test_imu_corrects_com_velocity_and_proper_acceleration_in_local_axes(self):
        quaternion = np.array([2**-.5, 0, 0, 2**-.5])
        rotation = rotation_matrix(quaternion)
        origin_velocity, omega, com = np.array([.3, -.2, .1]), np.array([0., 0., 2.]), np.array([.1, 0., 0.])
        transform = np.r_[[1., 2., 3.], quaternion[[1, 2, 3, 0]]]
        velocity = np.r_[origin_velocity + np.cross(omega, rotation@com), omega]
        q, angular, acceleration, linear = link_imu(transform, velocity, com,
                                                   origin_velocity-.005*np.array([1., 2., 3.]))
        np.testing.assert_allclose(q, quaternion)
        np.testing.assert_allclose(angular, [0., 0., 2.], atol=1e-12)
        np.testing.assert_allclose(linear, origin_velocity, atol=1e-12)
        np.testing.assert_allclose(acceleration, [2., -1., 12.81], atol=1e-12)
        np.testing.assert_allclose(link_imu(transform, velocity, com)[2], [0., 0., 9.81])

    def test_live_imu_updates_per_physics_step_and_state_reads_do_not_differentiate(self):
        physics = Physics.__new__(Physics)
        physics.indices, physics.imu_indices = np.arange(29), [0, 1]
        physics.imu_coms = np.zeros((2, 3))
        physics.previous_imu_linear = physics.previous_joint_velocity = None
        transforms = np.array([[[0., 0., .76, 0., 0., 0., 1.], [0., 0., 1., 0., 0., 0., 1.]]])
        velocities, dq = np.zeros((1, 2, 6)), np.zeros((1, 29))
        physics.robot = SimpleNamespace(_physics_view=SimpleNamespace(
            get_link_transforms=lambda: transforms, get_link_velocities=lambda: velocities),
            get_joint_velocities=lambda: dq)
        physics.update_imu()
        np.testing.assert_allclose(physics.imu_state["base_acceleration"], [0., 0., 9.81])
        np.testing.assert_array_equal(physics.imu_state["body_ddq"], np.zeros(29))
        velocities[0, 0, :3], velocities[0, 1, :3] = [.005, 0., 0.], [0., .01, 0.]
        dq[:] = .015
        physics.update_imu()
        np.testing.assert_allclose(physics.imu_state["base_acceleration"], [1., 0., 9.81])
        np.testing.assert_allclose(physics.imu_state["torso_acceleration"], [0., 2., 9.81])
        np.testing.assert_allclose(physics.imu_state["body_ddq"], 3.)
        physics.live_imu, physics.steps, physics.torque = True, 2, np.zeros(29)
        physics.root_com = np.zeros(3)
        physics.robot.get_world_poses = lambda: (transforms[:, 0, :3], np.array([[1., 0., 0., 0.]]))
        physics.robot.get_velocities = lambda: velocities[:, 0]
        physics.robot.get_joint_positions = lambda: np.zeros((1, 29))
        self.assertEqual(physics.state(), physics.state())
        np.testing.assert_allclose(physics.state()["base_acceleration"], [1., 0., 9.81])

    def test_rotor_parameters_match_gear_sonic_g1_groups(self):
        armature, velocity = motor_properties(["left_hip_pitch_joint", "waist_yaw_joint", "left_ankle_roll_joint",
                                               "waist_pitch_joint", "right_shoulder_roll_joint", "left_wrist_yaw_joint"])
        np.testing.assert_allclose(armature, [.025101925, .010177520, .00721945, .00721945, .003609725, .00425])
        np.testing.assert_equal(velocity, [20, 32, 37, 37, 37, 22])


if __name__ == "__main__":
    unittest.main()
