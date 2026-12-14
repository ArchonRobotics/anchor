#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Loopback-only Isaac Sim body DDS bridge for the existing Pico supervisor."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace

import mujoco
import numpy as np

from deploy.utils.mujoco_sim.deployment_model import training_aligned_torque_limits
from deploy.utils.mujoco_sim.remote_view import SimViewServer, load_view_model
from scripts.isaac_bridge import IsaacBridge, apply_state, rotation_matrix

COMMAND_TIMEOUT = .25
STEP_SECONDS = .005
SENSOR_SHAPES = {"body_ddq": 29, "base_acceleration": 3, "torso_quaternion": 4,
                 "torso_angular_velocity": 3, "torso_acceleration": 3}


class LatestCommand:
    """Copy one complete DDS motor command; never mix fields across callbacks."""

    def __init__(self):
        self.lock = threading.Lock()
        self.values, self.received_at, self.error = None, None, None
        self.received = 0

    def receive(self, message, now=None):
        try:
            if len(message.motor_cmd) < 29:
                raise ValueError("Expected 29 body motor commands")
            values = {key: np.array([getattr(motor, field) for motor in message.motor_cmd[:29]], dtype=float)
                      for key, field in (("q_target", "q"), ("dq_target", "dq"), ("tau_ff", "tau"),
                                         ("kp", "kp"), ("kd", "kd"))}
            if not all(np.isfinite(value).all() for value in values.values()):
                raise ValueError("Nonfinite motor command")
            if np.any(values["kp"] < 0) or np.any(values["kd"] < 0):
                raise ValueError("Negative PD gain")
            with self.lock:
                self.values = values
                self.received_at = time.monotonic() if now is None else now
                self.received += 1
        except Exception as error:
            with self.lock:
                self.error = str(error)

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            if self.error:
                raise ValueError(f"Invalid DDS lowcmd: {self.error}")
            if self.received_at is not None and now-self.received_at <= COMMAND_TIMEOUT:
                return {key: value.copy() for key, value in self.values.items()}, "fresh"
            status = "waiting" if self.received_at is None else "stale"
        values = {key: np.zeros(29) for key in ("q_target", "dq_target", "tau_ff", "kp", "kd")}
        if status == "stale":
            values["kd"].fill(5.)
        return values, status


def validate_sensors(packet):
    values = {key: np.asarray(packet[key], dtype=float) for key in SENSOR_SHAPES}
    for key, width in SENSOR_SHAPES.items():
        if values[key].shape != (width,) or not np.isfinite(values[key]).all():
            raise ValueError(f"Invalid Isaac sensor value: {key}")
    rotation_matrix(values["torso_quaternion"])
    return values


class BodyDDS:
    def __init__(self, commands):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import (unitree_hg_msg_dds__LowState_, unitree_hg_msg_dds__IMUState_,
                                              unitree_go_msg_dds__SportModeState_)
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_, IMUState_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_, WirelessController_
        from deploy.utils.mujoco_sim.wireless_input import SimWirelessInput

        # No interface override: this process must never join a robot network.
        ChannelFactoryInitialize(0, "lo")
        self.low_state = unitree_hg_msg_dds__LowState_()
        self.torso = unitree_hg_msg_dds__IMUState_()
        self.root = unitree_go_msg_dds__SportModeState_()
        self.channels = []
        self.wireless_input = SimWirelessInput()
        try:
            self.low_publisher = ChannelPublisher("rt/lowstate", LowState_)
            self.torso_publisher = ChannelPublisher("rt/secondary_imu", IMUState_)
            self.root_publisher = ChannelPublisher("rt/sparse_root_localization", SportModeState_)
            self.channels.extend((self.low_publisher, self.torso_publisher, self.root_publisher))
            for publisher in self.channels:
                publisher.Init()
            self.subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
            self.channels.append(self.subscriber)
            self.subscriber.Init(commands.receive, 1)
            self.remote_subscriber = ChannelSubscriber("rt/wirelesscontroller", WirelessController_)
            self.channels.append(self.remote_subscriber)
            self.remote_subscriber.Init(self.wireless_input.receive, 1)
        except Exception:
            self.close()
            raise

    def publish(self, data, packet):
        sensors = validate_sensors(packet)
        for index, motor in enumerate(self.low_state.motor_state[:29]):
            motor.q = float(data.qpos[7+index])
            motor.dq = float(data.qvel[6+index])
            motor.ddq = float(sensors["body_ddq"][index])
            # This simulator uses explicit torque commands, not a motor effort sensor.
            motor.tau_est = float(data.ctrl[index])
        self.low_state.imu_state.quaternion[:] = data.qpos[3:7].tolist()
        self.low_state.imu_state.gyroscope[:] = data.qvel[3:6].tolist()
        self.low_state.imu_state.accelerometer[:] = sensors["base_acceleration"].tolist()
        self.low_state.tick = round(data.time*1000) % (2**32)
        self.low_state.wireless_remote[:] = self.wireless_input.read()
        self.torso.quaternion[:] = sensors["torso_quaternion"].tolist()
        self.torso.gyroscope[:] = sensors["torso_angular_velocity"].tolist()
        self.torso.accelerometer[:] = sensors["torso_acceleration"].tolist()
        self.root.position[:] = data.qpos[:3].tolist()
        self.root.velocity[:] = data.qvel[:3].tolist()
        self.low_publisher.Write(self.low_state)
        self.torso_publisher.Write(self.torso)
        self.root_publisher.Write(self.root)

    def close(self):
        for channel in reversed(self.channels):
            channel.Close()
        self.channels.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-python", default=os.environ.get("ISAAC_SIM_PYTHON"))
    parser.add_argument("--isaac-asset", type=Path, default=os.environ.get("ISAAC_G1_ASSET"))
    parser.add_argument("--output", type=Path, required=True, help="New runtime log/receipt directory")
    parser.add_argument("--headless", action="store_true", help="Run without the Isaac window")
    parser.add_argument("--remote-view-port", type=int, default=5560, help="Loopback supervisor snapshot port")
    args = parser.parse_args(argv)
    if not args.isaac_python or not args.isaac_asset:
        parser.error("Specify --isaac-python and --isaac-asset, or their ISAAC_SIM_PYTHON / ISAAC_G1_ASSET environment variables")
    if not 1 <= args.remote_view_port <= 65535:
        parser.error("--remote-view-port must be between 1 and 65535")
    args.isaac_asset = args.isaac_asset.expanduser().resolve()
    if not args.isaac_asset.is_file() or args.isaac_asset.suffix.lower() not in (".urdf", ".usd", ".usda", ".usdc"):
        parser.error("Isaac asset must be a local BrainCo URDF or USD file")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "anchor_isaac_live_dds_v1", "passed": False, "interface": "lo", "domain_id": 0,
              "physics_hz": 200, "viewer": not args.headless, "watchdog_seconds": COMMAND_TIMEOUT,
              "state_transport": "Unitree body lowstate / secondary_imu / sparse_root_localization",
              "snapshot_protocol": "anchor_sim_view_v1 describes the shared state layout; physics is Isaac PhysX",
              "sim2real_tested": False, "command_watchdog_events": 0, "pacing_resets": 0,
              "completed_steps": 0}
    bridge = dds = view = None
    stopped = None
    previous_handlers = {}
    started = time.monotonic()
    loop_started = None
    loop_elapsed = 0.
    minimum_height = math.inf
    commands = LatestCommand()

    def stop(signum, _):
        nonlocal stopped
        stopped = signal.Signals(signum).name
        if loop_started is None:
            raise InterruptedError("Isaac startup cancelled")

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, stop)
        model = load_view_model()
        training_aligned_torque_limits(model)
        if (model.nq, model.nv, model.nu) != (36, 35, 29):
            raise ValueError("Expected matched floating-base G1 with 29 actuators")
        data = mujoco.MjData(model)
        # Match the existing teleop startup support height; the controller prepares its standing pose.
        data.qpos[2] = .85
        data.qvel[:] = 0
        data.ctrl[:] = 0
        data.time = 0.
        bridge = IsaacBridge(args.isaac_python, output, dict(
            asset=str(args.isaac_asset), output=str(output), viewer=not args.headless, live_imu=True,
            joint_names=[model.joint(index).name for index in range(1, model.njnt)],
            torque_limits=model.actuator_ctrlrange.tolist(), qpos=data.qpos.tolist()))
        packet = bridge.initial
        apply_state(data, packet, 0)
        validate_sensors(packet)
        report["isaac"] = {key: value for key, value in packet.items()
                           if key not in {"qpos", "qvel", "torque", "time", "physics_steps", *SENSOR_SHAPES}}
        dds = BodyDDS(commands)
        view = SimViewServer(model, args.remote_view_port)
        support = SimpleNamespace(enable=True)
        print(f"[Isaac DDS] Ready on lo domain 0; supervisor snapshots on 127.0.0.1:{args.remote_view_port}; startup support enabled", flush=True)
        dds.publish(data, packet)
        loop_started = deadline = time.monotonic()
        last_status = "waiting"
        fallen = False
        while stopped is None:
            if report["completed_steps"] % 4 == 0:
                view.poll(data, support)
            command, status = commands.snapshot()
            if status != last_status:
                if status == "stale":
                    report["command_watchdog_events"] += 1
                    print("[Isaac DDS] Lowcmd timeout; applying damping until fresh commands arrive", flush=True)
                elif status == "fresh":
                    print("[Isaac DDS] Receiving fresh low-level motor commands", flush=True)
                last_status = status
            packet = bridge.step_command(command["q_target"], command["kp"], command["kd"], data,
                                         dq_target=command["dq_target"], tau_ff=command["tau_ff"],
                                         support_enabled=support.enable, substeps=1)
            report["completed_steps"] += 1
            minimum_height = min(minimum_height, float(data.qpos[2]))
            if data.qpos[2] < .35 and not fallen:
                # Damping on an intentional controller stop can lower the robot to the floor.
                fallen = True
                report["pelvis_below_035m"] = True
                print("[Isaac DDS] Pelvis below 0.35 m; inspect the controller state and stop the session", flush=True)
            dds.publish(data, packet)
            deadline += STEP_SECONDS
            remaining = deadline - time.monotonic()
            if remaining < -STEP_SECONDS:
                deadline = time.monotonic()
                remaining = 0.
                report["pacing_resets"] += 1
            time.sleep(max(0., remaining))
        report.update(passed=True, termination=stopped)
    except InterruptedError as error:
        if stopped is not None:
            report.update(passed=True, termination=stopped)
        else:
            report.update(error=str(error), termination="error")
    except Exception as error:
        report.update(error=f"{type(error).__name__}: {error}", termination="error")
        print(f"[Isaac DDS] FAILED: {error}", flush=True)
    finally:
        if loop_started is not None:
            loop_elapsed = time.monotonic()-loop_started
        for label, resource in (("snapshot server", view), ("DDS bridge", dds), ("Isaac worker", bridge)):
            if resource is not None:
                try:
                    resource.close()
                except Exception as error:
                    report.update(passed=False, error=report.get("error", f"{label} cleanup failed: {error}"))
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        report.update(elapsed_s=time.monotonic()-started, playback_elapsed_s=loop_elapsed,
                      received_commands=commands.received,
                      simulated_s=report["completed_steps"]*STEP_SECONDS)
        if loop_elapsed:
            report["effective_physics_hz"] = report["completed_steps"]/loop_elapsed
        if math.isfinite(minimum_height):
            report["pelvis_z_min_m"] = minimum_height
        (output / "live_receipt.json").write_text(json.dumps(report, indent=2)+"\n")
        print(f"[Isaac DDS] Runtime receipt: {output / 'live_receipt.json'}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
