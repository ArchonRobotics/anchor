# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Live DDS command/sensor contracts and lifecycle without Isaac or a robot network."""
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import isaac_sim_live as live


def motor_command():
    return SimpleNamespace(motor_cmd=[SimpleNamespace(q=index/10, dq=.2, tau=.3, kp=10., kd=1.)
                                     for index in range(35)])


def sensors():
    return dict(body_ddq=np.arange(29).tolist(), base_acceleration=[1., 2., 9.81],
                torso_quaternion=[1., 0., 0., 0.], torso_angular_velocity=[.1, .2, .3],
                torso_acceleration=[4., 5., 9.81])


class CommandTests(unittest.TestCase):
    def test_complete_command_is_copied_and_stale_commands_damp(self):
        buffer = live.LatestCommand()
        waiting, status = buffer.snapshot(now=0)
        self.assertEqual(status, "waiting")
        self.assertTrue(all(not value.any() for value in waiting.values()))
        message = motor_command()
        buffer.receive(message, now=1)
        message.motor_cmd[0].q = 99
        fresh, status = buffer.snapshot(now=1.2)
        self.assertEqual(status, "fresh")
        self.assertEqual(fresh["q_target"].shape, (29,))
        self.assertEqual(fresh["q_target"][0], 0)
        self.assertEqual(fresh["dq_target"][0], .2)
        self.assertEqual(fresh["tau_ff"][0], .3)
        fresh["kp"][:] = 0
        self.assertTrue((buffer.snapshot(now=1.2)[0]["kp"] == 10).all())
        damping, status = buffer.snapshot(now=1.251)
        self.assertEqual(status, "stale")
        self.assertTrue((damping["kd"] == 5).all())
        self.assertTrue(all(not damping[key].any() for key in ("q_target", "dq_target", "tau_ff", "kp")))
        buffer.receive(motor_command(), now=2)
        self.assertEqual(buffer.snapshot(now=2)[1], "fresh")
        self.assertEqual(buffer.received, 2)

    def test_bad_commands_latch_a_failure_instead_of_reusing_old_data(self):
        for field, value in (("q", float("nan")), ("dq", float("inf")), ("tau", float("inf")),
                             ("kp", -1), ("kd", -1)):
            with self.subTest(field=field):
                buffer = live.LatestCommand()
                message = motor_command()
                setattr(message.motor_cmd[5], field, value)
                buffer.receive(message, now=1)
                buffer.receive(motor_command(), now=2)
                with self.assertRaisesRegex(ValueError, "Invalid DDS lowcmd"):
                    buffer.snapshot(now=2)
        buffer = live.LatestCommand()
        buffer.receive(SimpleNamespace(motor_cmd=[]))
        with self.assertRaisesRegex(ValueError, "29 body motor"):
            buffer.snapshot()


class SensorTests(unittest.TestCase):
    def test_rejects_missing_invalid_and_non_normalized_sensor_data(self):
        for mutate in (lambda p: p.pop("torso_acceleration"),
                       lambda p: p.update(body_ddq=[0.]*28),
                       lambda p: p.update(base_acceleration=[0., float("nan"), 0.]),
                       lambda p: p.update(torso_quaternion=[2., 0., 0., 0.])):
            packet = sensors()
            mutate(packet)
            with self.assertRaises((KeyError, ValueError)):
                live.validate_sensors(packet)

    def test_dds_uses_loopback_and_publishes_actual_body_torso_and_root_values(self):
        channels = []

        class Channel:
            def __init__(self, topic, message_type):
                self.topic, self.messages, self.closed = topic, [], False
                channels.append(self)

            def Init(self, *args):
                self.init_args = args

            def Write(self, message):
                self.messages.append(copy.deepcopy(message))

            def Close(self):
                self.closed = True

        with patch("unitree_sdk2py.core.channel.ChannelFactoryInitialize") as initialize, \
                patch("unitree_sdk2py.core.channel.ChannelPublisher", Channel), \
                patch("unitree_sdk2py.core.channel.ChannelSubscriber", Channel):
            commands = live.LatestCommand()
            dds = live.BodyDDS(commands)
            initialize.assert_called_once_with(0, "lo")
            self.assertEqual([c.topic for c in channels], ["rt/lowstate", "rt/secondary_imu",
                                                         "rt/sparse_root_localization", "rt/lowcmd",
                                                         "rt/wirelesscontroller"])
            self.assertEqual(dds.subscriber.init_args, (commands.receive, 1))
            self.assertEqual(dds.remote_subscriber.init_args, (dds.wireless_input.receive, 1))
            data = SimpleNamespace(qpos=np.r_[[1., 2., .76, 1., 0., 0., 0.], np.arange(29)*.1],
                                   qvel=np.arange(35)*.01, ctrl=np.arange(29)*.2, time=.025)
            dds.publish(data, sensors())
            body, torso, root = [channel.messages[0] for channel in channels[:3]]
            # The simulator must not inject a start button before a remote connects.
            self.assertEqual(bytes(body.wireless_remote), bytes(40))
            np.testing.assert_array_equal([motor.q for motor in body.motor_state[:29]], data.qpos[7:])
            np.testing.assert_array_equal([motor.dq for motor in body.motor_state[:29]], data.qvel[6:])
            np.testing.assert_array_equal([motor.ddq for motor in body.motor_state[:29]], np.arange(29))
            np.testing.assert_array_equal([motor.tau_est for motor in body.motor_state[:29]], data.ctrl)
            np.testing.assert_array_equal(body.imu_state.quaternion, data.qpos[3:7])
            np.testing.assert_array_equal(body.imu_state.gyroscope, data.qvel[3:6])
            np.testing.assert_array_equal(body.imu_state.accelerometer, sensors()["base_acceleration"])
            np.testing.assert_array_equal(torso.accelerometer, sensors()["torso_acceleration"])
            np.testing.assert_array_equal(torso.gyroscope, sensors()["torso_angular_velocity"])
            np.testing.assert_array_equal(root.position, data.qpos[:3])
            np.testing.assert_array_equal(root.velocity, data.qvel[:3])
            self.assertEqual(body.tick, 25)
            dds.close()
            self.assertTrue(all(channel.closed for channel in channels))


class LifecycleTests(unittest.TestCase):
    def test_signal_during_startup_unwinds_the_pending_worker_constructor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            asset = root / "fake.usda"
            asset.touch()
            cancelled = []

            class Bridge:
                def __init__(self, *args, **kwargs):
                    try:
                        os.kill(os.getpid(), signal.SIGINT)
                        raise AssertionError("Startup signal must interrupt the blocking constructor")
                    except InterruptedError:
                        # The real IsaacBridge has the same BaseException cleanup boundary.
                        cancelled.append(True)
                        raise

            with patch.object(live, "IsaacBridge", Bridge), redirect_stdout(io.StringIO()):
                code = live.main(["--isaac-python", "unused-fake-python", "--isaac-asset", str(asset),
                                  "--output", str(root / "output"), "--headless"])
            receipt = json.loads((root / "output/live_receipt.json").read_text())
            self.assertEqual(code, 0, receipt)
            self.assertEqual(cancelled, [True])
            self.assertEqual(receipt["termination"], "SIGINT")
            self.assertEqual(receipt["completed_steps"], 0)

    def test_normal_signal_and_failed_physics_both_close_own_resources(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                asset = root / "fake.usda"
                asset.touch()
                events, configs = [], []

                class Bridge:
                    def __init__(self, python, output, config):
                        configs.append(config)
                        self.initial = dict(sensors(), qpos=config["qpos"], qvel=[0.]*35, torque=[0.]*29,
                                            time=0., physics_steps=0, simulator="isaacsim", physics_hz=200)

                    def step_command(self, q, kp, kd, data, **kwargs):
                        self.assertions = kwargs
                        if fail:
                            raise TimeoutError("injected worker timeout")
                        if kwargs["support_enabled"] or kwargs["substeps"] != 1:
                            raise AssertionError("Runtime did not forward support state or 200 Hz step")
                        data.time += .005
                        os.kill(os.getpid(), signal.SIGINT)
                        return sensors()

                    def close(self):
                        events.append("worker closed")

                class DDS:
                    def __init__(self, commands):
                        pass

                    def publish(self, data, packet):
                        live.validate_sensors(packet)
                        events.append("state published")

                    def close(self):
                        events.append("dds closed")

                class View:
                    def __init__(self, model, port):
                        pass

                    def poll(self, data, support):
                        support.enable = False

                    def close(self):
                        events.append("view closed")

                with patch.object(live, "IsaacBridge", Bridge), patch.object(live, "BodyDDS", DDS), \
                        patch.object(live, "SimViewServer", View), \
                        patch.object(live.mujoco, "mj_step", side_effect=AssertionError("Must not integrate MuJoCo")), \
                        redirect_stdout(io.StringIO()):
                    code = live.main(["--isaac-python", "unused-fake-python", "--isaac-asset", str(asset),
                                      "--output", str(root / "output"), "--headless"])
                receipt = json.loads((root / "output/live_receipt.json").read_text())
                self.assertEqual(code, int(fail), receipt)
                self.assertEqual(receipt["passed"], not fail)
                self.assertEqual(receipt["completed_steps"], 0 if fail else 1)
                self.assertEqual(events[-3:], ["view closed", "dds closed", "worker closed"], receipt)
                self.assertTrue(configs[0]["live_imu"])
                if fail:
                    self.assertIn("injected worker timeout", receipt["error"])
                else:
                    self.assertEqual(receipt["termination"], "SIGINT")


if __name__ == "__main__":
    unittest.main()
