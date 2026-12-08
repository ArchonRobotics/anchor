# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""ZMQ message codec for the head gimbal.

Standard repo wire format: ``[topic][1280-byte JSON header][packed LE arrays]``.
Packing reuses :func:`deploy.utils.teleop.zmq.zmq_planner_sender.pack_pose_message`
(verified import-light: json + struct + numpy only). There is no shared unpacker
in the repo, so the two here follow the semantics of
``run_data_exporter.py:451 unpack_pose_message`` and, like
``run_revo2_bridge._unpack_*``, return ``None`` on anything malformed rather than
raising -- a bad frame must never fault the control loop.

Kept in its own module because the eventual exporter integration and any future
``pose``-topic adapter both need it, and because byte-level tests can import it
without touching threads or hardware.

**Angles are degrees everywhere on this wire.** ``gimbal_config.json``,
``retarget.py`` and the operator dashboard are all degrees; converting to SI here
would only create rounding bugs at the boundary.

Topic names are ``head_gimbal`` / ``head_gimbal_command``, not ``head``: the
camera stack already uses the mount name ``head``
(``camera/composed_camera.py`` maps it to port 5572), and an
``observation.images.head`` sitting beside an ``observation.head`` would be a
lasting trap in the recorded datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np

from deploy.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE, pack_pose_message

__all__ = [
    "COMMAND_TOPIC",
    "HeadCommand",
    "STATE_TOPIC",
    "pack_head_command",
    "pack_head_state",
    "unpack_head_command",
    "unpack_head_state",
    "unpack_message",
]

STATE_TOPIC = "head_gimbal"
COMMAND_TOPIC = "head_gimbal_command"

_DTYPES = {
    "f32": np.float32,
    "f64": np.float64,
    "i32": np.int32,
    "i64": np.int64,
    "bool": np.bool_,
}


def unpack_message(raw: bytes, topic: str) -> dict[str, np.ndarray] | None:
    """Decode one message, or ``None`` if it is not a well-formed ``topic`` frame.

    Topic-agnostic on purpose: the head tools also consume the mocap streamer's
    ``skeleton`` topic, which is written by the same packer, and a second decoder
    for it would be a second place for the format to drift.
    """
    prefix = topic.encode("utf-8")
    if not raw.startswith(prefix) or len(raw) < len(prefix) + HEADER_SIZE:
        return None
    header_bytes = raw[len(prefix) : len(prefix) + HEADER_SIZE]
    end = header_bytes.find(b"\x00")
    if end >= 0:
        header_bytes = header_bytes[:end]
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None

    offset = len(prefix) + HEADER_SIZE
    out: dict[str, np.ndarray] = {}
    for spec in header.get("fields", []):
        try:
            dtype = _DTYPES[spec["dtype"]]
            shape = tuple(int(v) for v in spec["shape"])
            name = str(spec["name"])
        except (KeyError, TypeError, ValueError):
            return None
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        chunk = raw[offset : offset + size]
        if len(chunk) != size:
            return None
        out[name] = np.frombuffer(chunk, dtype=dtype).reshape(shape).copy()
        offset += size
    return out


# ---------------------------------------------------------------------------
# State: gimbal -> everyone
# ---------------------------------------------------------------------------


def pack_head_state(snapshot, timestamp: float) -> bytes:
    """Serialise a :class:`~deploy.head.gimbal.HeadState`.

    Field order is part of the contract: once a dataset is recorded against it,
    the layout is a feature spec. Append at the end if it ever has to grow.
    """

    def pair(a: float | None, b: float | None) -> np.ndarray:
        return np.array([np.nan if a is None else a, np.nan if b is None else b], dtype=np.float32)

    temps = snapshot.temperatures_c or (np.nan,) * 4
    errors = snapshot.motor_error or (-1, -1)
    return pack_pose_message(
        {
            "head_state": pair(snapshot.yaw_deg, snapshot.pitch_deg),
            "head_action": pair(snapshot.target_yaw_deg, snapshot.target_pitch_deg),
            "head_velocity": pair(snapshot.yaw_velocity_deg_s, snapshot.pitch_velocity_deg_s),
            "head_temperature": np.asarray(temps, dtype=np.float32),
            "head_status": np.array(
                [snapshot.state_code, int(errors[0]), int(errors[1])], dtype=np.int32
            ),
            "head_command_age_s": np.array([min(snapshot.command_age_s, 1e9)], dtype=np.float32),
            "timestamp_realtime": np.array([timestamp], dtype=np.float64),
        },
        topic=STATE_TOPIC,
        version=3,
    )


def unpack_head_state(raw: bytes) -> dict[str, np.ndarray] | None:
    return unpack_message(raw, STATE_TOPIC)


# ---------------------------------------------------------------------------
# Command: everyone -> gimbal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadCommand:
    yaw_deg: float
    pitch_deg: float
    engage: bool = True
    timestamp: float = 0.0


def pack_head_command(
    yaw_deg: float, pitch_deg: float, engage: bool = True, timestamp: float = 0.0
) -> bytes:
    return pack_pose_message(
        {
            "head_target": np.array([yaw_deg, pitch_deg], dtype=np.float32),
            "head_flags": np.array([1 if engage else 0], dtype=np.int32),
            "timestamp_realtime": np.array([timestamp], dtype=np.float64),
        },
        topic=COMMAND_TOPIC,
        version=3,
    )


def unpack_head_command(raw: bytes) -> HeadCommand | None:
    """Decode a command, or ``None`` if it is unusable. Never raises.

    Only ``head_target`` is required, so a future ``pose``-sourced adapter can
    send the minimum and let the service apply its own defaults.
    """
    fields = unpack_message(raw, COMMAND_TOPIC)
    if fields is None:
        return None
    target = fields.get("head_target")
    if target is None or target.size != 2 or not np.all(np.isfinite(target)):
        return None
    flags = fields.get("head_flags")
    stamp = fields.get("timestamp_realtime")
    return HeadCommand(
        yaw_deg=float(target.flat[0]),
        pitch_deg=float(target.flat[1]),
        engage=bool(int(flags.flat[0]) & 1) if flags is not None and flags.size else True,
        timestamp=float(stamp.flat[0]) if stamp is not None and stamp.size else 0.0,
    )
