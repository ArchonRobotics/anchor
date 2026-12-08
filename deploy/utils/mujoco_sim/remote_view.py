# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Loopback-only simulation snapshots and idempotent virtual-support control."""
import hashlib
import json
from pathlib import Path
import uuid

import mujoco
import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "anchor_sim_view_v1"


def load_view_model():
    from deploy.utils.mujoco_sim.configs import MATCHED_BRAINCO_SCENE, SimLoopConfig
    model = mujoco.MjModel.from_xml_path(str(ROOT / MATCHED_BRAINCO_SCENE))
    model.opt.timestep = 1 / SimLoopConfig.sim_frequency
    return model


def model_signature(model):
    manifest = ROOT / "config/assets_manifest.json"
    assets = json.loads(manifest.read_text())["files"]
    for name, record in assets.items():
        path = (ROOT / name).resolve(strict=True)
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Simulation asset differs from release manifest: {name}")
    layout = [mujoco.__version__, model.nq, model.nv, float(model.opt.timestep),
              [(model.joint(i).name, int(model.jnt_type[i]), int(model.jnt_qposadr[i]))
               for i in range(model.njnt)]]
    return hashlib.sha256(manifest.read_bytes() + json.dumps(layout).encode()).hexdigest()


class SimViewServer:
    def __init__(self, model, port):
        if not 1 <= port <= 65535:
            raise ValueError("Remote view port must be between 1 and 65535")
        self.signature = model_signature(model)
        self.session = str(uuid.uuid4())
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.MAXMSGSIZE, 4096)
        self.socket.setsockopt(zmq.SNDHWM, 1)
        self.socket.setsockopt(zmq.RCVHWM, 1)
        self.pending = None
        try:
            self.socket.bind(f"tcp://127.0.0.1:{port}")
        except Exception:
            self.socket.close()
            raise

    def poll(self, data, band):
        # One bounded request per viewer tick; a slow SSH client never waits in physics.
        if self.pending is None:
            try:
                frames = self.socket.recv_multipart(zmq.DONTWAIT)
            except zmq.Again:
                return
            try:
                if len(frames) != 1:
                    raise ValueError("Expected one JSON frame")
                request = json.loads(frames[0])
                if request == {"op": "state"}:
                    pass
                elif (isinstance(request, dict) and set(request) == {"op", "enabled", "session"}
                      and request["op"] == "support" and type(request["enabled"]) is bool):
                    if request["session"] != self.session:
                        raise ValueError("Simulation session changed; reconnect before changing support")
                    if band is None:
                        raise ValueError("This simulation has no virtual support")
                    band.enable = request["enabled"]
                    print(f"[Sim view] Virtual support enabled={band.enable}", flush=True)
                else:
                    raise ValueError("Expected state or support with a boolean enabled value")
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise ValueError("Simulation state is not finite")
                reply = {"ok": True, "schema": SCHEMA, "model_signature": self.signature,
                         "session": self.session, "sim_time": float(data.time),
                         "support_enabled": bool(band and band.enable),
                         "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist()}
            except (ValueError, TypeError, RecursionError) as error:
                reply = {"ok": False, "error": str(error)}
            self.pending = json.dumps(reply, allow_nan=False).encode()
        try:
            self.socket.send(self.pending, zmq.DONTWAIT)
            self.pending = None
        except zmq.Again:
            pass

    def close(self):
        self.socket.close()


def request_state(endpoint, support=None, timeout_ms=1000, session=None):
    # Do not retry support changes automatically: a lost reply leaves the outcome unknown.
    if support is not None and session is None:
        session = request_state(endpoint, timeout_ms=timeout_ms)["session"]
    with zmq.Context.instance().socket(zmq.REQ) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.IMMEDIATE, 1)
        socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        socket.setsockopt(zmq.MAXMSGSIZE, 262144)
        socket.connect(endpoint)
        try:
            socket.send_json({"op": "state"} if support is None else
                             {"op": "support", "enabled": support, "session": session})
            reply = socket.recv_json()
        except zmq.Again as error:
            raise TimeoutError("Simulation view unavailable; support request outcome may be unknown. Check SSH and query again; no automatic retry.") from error
    if not isinstance(reply, dict) or not reply.get("ok"):
        raise ValueError(f"Simulation view rejected request: {reply}")
    if reply.get("schema") != SCHEMA:
        raise ValueError("Unexpected simulation view schema")
    return reply


def apply_state(model, data, reply, signature):
    if reply.get("schema") != SCHEMA or reply.get("model_signature") != signature:
        raise ValueError("PC/Orin simulation models differ; use the same release package and MuJoCo version")
    qpos, qvel = np.asarray(reply["qpos"], dtype=float), np.asarray(reply["qvel"], dtype=float)
    stamp = float(reply["sim_time"])
    if (qpos.shape != (model.nq,) or qvel.shape != (model.nv,) or not np.isfinite(qpos).all()
            or not np.isfinite(qvel).all() or not np.isfinite(stamp) or stamp < 0
            or type(reply.get("support_enabled")) is not bool or not isinstance(reply.get("session"), str)):
        raise ValueError("Invalid simulation snapshot")
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.time = stamp
    mujoco.mj_forward(model, data)
