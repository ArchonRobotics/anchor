# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Minimal BVH reader and forward kinematics for head retargeting.

numpy-only on purpose, so the head tooling stays importable without the
scipy / joblib stack that ``data_process/extract_soma_joints_from_bvh.py``
pulls in. The Euler convention matches that parser: a
``CHANNELS 3 Zrotation Xrotation Yrotation`` block is the *intrinsic* product
``R = Rz @ Rx @ Ry`` -- channels applied in the order listed, each about the
axis left by the previous one (scipy's uppercase ``"ZXY"``). Verified against
it frame-by-frame on the 2026-08-28 head takes: identical to 0.00 deg.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["BvhMotion", "read_bvh", "world_rotations"]


@dataclass(frozen=True)
class BvhMotion:
    """One parsed BVH file: skeleton topology plus the raw channel matrix."""

    joint_names: list[str]
    parents: list[int]  # -1 for the root; a parent always precedes its children
    offsets: np.ndarray  # (J, 3) rest-pose offsets, unused by rotation-only FK
    channels: list[list[str]]  # per joint, in file order
    channel_start: list[int]  # first column of each joint inside `frames`
    frames: np.ndarray  # (T, C) raw channel values; rotations in degrees
    frame_time: float  # seconds

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time

    @property
    def duration_s(self) -> float:
        return len(self.frames) * self.frame_time

    def index(self, joint: str) -> int:
        try:
            return self.joint_names.index(joint)
        except ValueError:
            raise KeyError(f"{joint!r} is not in this skeleton") from None

    def rotation_columns(self, joint: str) -> dict[str, int]:
        """Map ``"X"`` / ``"Y"`` / ``"Z"`` to that rotation channel's column."""
        col = self.channel_start[self.index(joint)]
        columns: dict[str, int] = {}
        for channel in self.channels[self.index(joint)]:
            if channel.endswith("rotation"):
                columns[channel[0].upper()] = col
            col += 1
        return columns

    def is_ancestor_or_self(self, joint: str, of_joint: str) -> bool:
        target = self.index(joint)
        node = self.index(of_joint)
        while node >= 0:
            if node == target:
                return True
            node = self.parents[node]
        return False


def _parse_hierarchy(tokens: list[str]):
    names: list[str] = []
    parents: list[int] = []
    offsets: list[tuple[float, float, float]] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    current: int | None = None

    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in ("ROOT", "JOINT"):
            names.append(tokens[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append((0.0, 0.0, 0.0))
            channels.append([])
            current = len(names) - 1
            i += 2
        elif token == "End":  # "End Site": a leaf offset this FK does not need
            current = None
            i += 2
        elif token == "{":
            stack.append(current if current is not None else stack[-1])
            i += 1
        elif token == "}":
            stack.pop()
            i += 1
        elif token == "OFFSET":
            if current is not None:
                offsets[current] = tuple(float(v) for v in tokens[i + 1 : i + 4])
            i += 4
        elif token == "CHANNELS":
            count = int(tokens[i + 1])
            channels[current] = tokens[i + 2 : i + 2 + count]
            i += 2 + count
        else:
            i += 1
    return names, parents, offsets, channels


def read_bvh(path: str | Path) -> BvhMotion:
    """Parse a BVH file. Raises if the MOTION block disagrees with HIERARCHY."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if "MOTION" not in text:
        raise ValueError(f"{path}: no MOTION section")
    hierarchy, motion = text.split("MOTION", 1)

    names, parents, offsets, channels = _parse_hierarchy(
        hierarchy.replace("{", " { ").replace("}", " } ").split()
    )
    starts: list[int] = []
    total = 0
    for spec in channels:
        starts.append(total)
        total += len(spec)

    lines = [line for line in motion.splitlines() if line.strip()]
    n_frames = int(lines[0].split()[-1])
    frame_time = float(lines[1].split()[-1])
    frames = np.array([[float(v) for v in ln.split()] for ln in lines[2 : 2 + n_frames]])
    if frames.shape != (n_frames, total):
        raise ValueError(
            f"{path}: MOTION block is {frames.shape} but HIERARCHY declares "
            f"({n_frames}, {total})"
        )
    return BvhMotion(
        joint_names=names,
        parents=parents,
        offsets=np.asarray(offsets, dtype=float),
        channels=channels,
        channel_start=starts,
        frames=frames,
        frame_time=frame_time,
    )


def _rot_x(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(angle), np.ones_like(angle)
    return np.stack([o, z, z, z, c, -s, z, s, c], axis=-1).reshape(-1, 3, 3)


def _rot_y(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(angle), np.ones_like(angle)
    return np.stack([c, z, s, z, o, z, -s, z, c], axis=-1).reshape(-1, 3, 3)


def _rot_z(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(angle), np.ones_like(angle)
    return np.stack([c, -s, z, s, c, z, z, z, o], axis=-1).reshape(-1, 3, 3)


_AXIS = {"X": _rot_x, "Y": _rot_y, "Z": _rot_z}


def world_rotations(motion: BvhMotion) -> np.ndarray:
    """Per-frame world rotation matrix of every joint, shape ``(T, J, 3, 3)``."""
    n_frames = len(motion.frames)
    n_joints = len(motion.joint_names)

    local = np.empty((n_joints, n_frames, 3, 3))
    for j in range(n_joints):
        rotation = np.tile(np.eye(3), (n_frames, 1, 1))
        col = motion.channel_start[j]
        for channel in motion.channels[j]:
            if channel.endswith("rotation"):
                rotation = rotation @ _AXIS[channel[0].upper()](np.radians(motion.frames[:, col]))
            col += 1
        local[j] = rotation

    world = np.empty_like(local)
    for j in range(n_joints):
        parent = motion.parents[j]  # BVH always lists a parent before its children
        world[j] = local[j] if parent < 0 else world[parent] @ local[j]
    return np.transpose(world, (1, 0, 2, 3))
