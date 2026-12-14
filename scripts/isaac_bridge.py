# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Synchronous local transport between release Python and Isaac Sim Python."""
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import time

import numpy as np


class JsonSocket:
    def __init__(self, sock):
        self.socket, self.buffer = sock, b""

    def send(self, value):
        self.socket.sendall(json.dumps(value, allow_nan=False).encode()+b"\n")

    def receive(self, timeout=30, progress=False):
        started = time.monotonic()
        deadline = started+timeout
        while b"\n" not in self.buffer:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Isaac Sim response timed out; inspect isaac.log")
            if not select.select([self.socket], [], [], min(10, remaining))[0]:
                if progress:
                    print(f"[Isaac Sim] Waiting for initialization: {time.monotonic()-started:.0f}s; see isaac.log", flush=True)
                continue
            chunk = self.socket.recv(65536)
            if not chunk:
                raise EOFError("Isaac Sim worker disconnected; inspect isaac.log")
            self.buffer += chunk
            if len(self.buffer) > 1024*1024:
                raise ValueError("Isaac Sim response exceeds protocol size limit")
        line, self.buffer = self.buffer.split(b"\n", 1)
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("Expected Isaac Sim protocol object")
        if "error" in value:
            raise RuntimeError("Isaac Sim: " + str(value["error"]))
        return value


def rotation_matrix(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(q @ q, 1, atol=1e-4):
        raise ValueError("Expected normalized WXYZ quaternion")
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def joint_indices(actual, expected):
    if len(actual) != 29 or len(set(actual)) != 29 or set(actual) != set(expected) or len(expected) != 29:
        raise ValueError("Isaac articulation must contain exactly the 29 named G1 body joints")
    return np.array([actual.index(name) for name in expected], dtype=np.int32)


def apply_state(data, packet, expected_step):
    if packet.get("physics_steps") != expected_step:
        raise ValueError("Isaac physics step counter mismatch")
    arrays = {name: np.asarray(packet[name], dtype=float) for name in ("qpos", "qvel", "torque")}
    for name, shape in (("qpos", (36,)), ("qvel", (35,)), ("torque", (29,))):
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"Invalid Isaac {name}")
    rotation_matrix(arrays["qpos"][3:7])
    stamp = packet["time"]
    if not np.isfinite(stamp) or abs(stamp-expected_step*.005) > 1e-7:
        raise ValueError("Isaac simulation clock mismatch")
    data.qpos[:], data.qvel[:], data.ctrl[:] = arrays["qpos"], arrays["qvel"], arrays["torque"]
    data.time = stamp


class IsaacBridge:
    def __init__(self, python, output, config):
        python = Path(python).expanduser().absolute()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError("--isaac-python must name Isaac Sim's executable python.sh or Python interpreter")
        self.process, self.steps = None, 0
        parent, child = socket.socketpair()
        self.wire = JsonSocket(parent)
        # Isaac/Kit must load its own native libraries, not the release's ORT/CUDA.
        env = {k: v for k, v in os.environ.items() if k not in
               ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD", "VIRTUAL_ENV")}
        try:
            with (output / "isaac.log").open("wb") as log:
                self.process = subprocess.Popen(
                    [str(python), str(Path(__file__).with_name("isaac_sim_worker.py")), "--socket-fd", str(child.fileno())],
                    pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env=env, cwd=output, start_new_session=True)
            child.close()
            self.wire.send(config)
            self.initial = self.wire.receive(timeout=180, progress=True)
            if self.initial.get("simulator") != "isaacsim" or self.initial.get("physics_hz") != 200:
                raise ValueError("Unexpected Isaac Sim worker handshake")
        except BaseException:
            try:
                self.close()
            except Exception:
                pass  # Preserve the initialization error; the worker log retains cleanup details.
            raise
        finally:
            child.close()

    def step(self, target, kp, kd, data):
        self.wire.send(dict(command="step", q_target=target.tolist(), kp=kp.tolist(), kd=kd.tolist()))
        packet = self.wire.receive()
        self.steps += 4
        apply_state(data, packet, self.steps)

    def step_command(self, target, kp, kd, data, *, dq_target, tau_ff, support_enabled, substeps=1):
        if type(substeps) is not int or substeps not in (1, 4) or type(support_enabled) is not bool:
            raise ValueError("Expected 1 or 4 physics substeps and a boolean support flag")
        self.wire.send(dict(command="step", q_target=np.asarray(target).tolist(),
                            kp=np.asarray(kp).tolist(), kd=np.asarray(kd).tolist(),
                            dq_target=np.asarray(dq_target).tolist(), tau_ff=np.asarray(tau_ff).tolist(),
                            support_enabled=support_enabled, substeps=substeps))
        packet = self.wire.receive()
        self.steps += substeps
        apply_state(data, packet, self.steps)
        return packet

    def close(self):
        self.wire.socket.close()
        if self.process is not None:
            try:
                code = self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5)
                raise RuntimeError("Isaac worker did not exit on socket EOF")
            if code:
                raise RuntimeError(f"Isaac worker exited {code}; inspect isaac.log")
