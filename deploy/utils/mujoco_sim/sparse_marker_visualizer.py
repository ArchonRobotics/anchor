# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Passive-viewer markers for Sparse Human Encoder V1 diagnostics.

The controller appends four optional arrays to its existing ``g1_debug`` map.
This module consumes only the latest map and renders the current H′/robot FK
five-point frame without changing the protocol-v5 teleoperation stream.
"""

from dataclasses import dataclass
import time
from typing import Mapping, Optional

import mujoco
import numpy as np

SPARSE_TARGET_POSITION_KEY = "sparse_target_position_w"
SPARSE_TARGET_ORIENTATION_KEY = "sparse_target_orientation_wxyz"
SPARSE_ROBOT_POSITION_KEY = "sparse_robot_position_w"
SPARSE_ROBOT_ORIENTATION_KEY = "sparse_robot_orientation_wxyz"

SPARSE_POINT_NAMES = ("Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot")
TARGET_POINT_RADIUS = 0.035
ROBOT_POINT_RADIUS = 0.035
TARGET_FRAME_SCALE = 0.24
ROBOT_FRAME_SCALE = 0.18
TARGET_RGBA = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
ROBOT_RGBA = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
AXIS_RGBA = (
    np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
    np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
    np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
)


@dataclass(frozen=True)
class SparseMarkerState:
    """Five current-frame target and robot transforms in MuJoCo world space."""

    target_positions: np.ndarray
    target_orientations_wxyz: np.ndarray
    robot_positions: np.ndarray
    robot_orientations_wxyz: np.ndarray


def _read_finite_array(message: Mapping, key: str, shape: tuple[int, ...]) -> Optional[np.ndarray]:
    if key not in message:
        return None
    value = np.asarray(message[key], dtype=np.float64)
    if value.size != int(np.prod(shape)) or not np.all(np.isfinite(value)):
        return None
    return value.reshape(shape)


def decode_sparse_marker_state(
    message: Mapping, mujoco_pelvis_position: np.ndarray
) -> Optional[SparseMarkerState]:
    """Validate controller arrays and align them to the visible MuJoCo pelvis.

    Sparse relocate diagnostics use a virtual world origin while global mode
    uses the localization origin.  A common translation based on the current
    robot pelvis makes both modes coincide with the robot shown by this MuJoCo
    process.  Orientations already use world-frame wxyz and are left unchanged.
    """

    target_positions = _read_finite_array(message, SPARSE_TARGET_POSITION_KEY, (5, 3))
    target_orientations = _read_finite_array(
        message, SPARSE_TARGET_ORIENTATION_KEY, (5, 4)
    )
    robot_positions = _read_finite_array(message, SPARSE_ROBOT_POSITION_KEY, (5, 3))
    robot_orientations = _read_finite_array(
        message, SPARSE_ROBOT_ORIENTATION_KEY, (5, 4)
    )
    if any(
        value is None
        for value in (
            target_positions,
            target_orientations,
            robot_positions,
            robot_orientations,
        )
    ):
        return None

    pelvis_position = np.asarray(mujoco_pelvis_position, dtype=np.float64)
    if pelvis_position.shape != (3,) or not np.all(np.isfinite(pelvis_position)):
        return None

    target_norms = np.linalg.norm(target_orientations, axis=1)
    robot_norms = np.linalg.norm(robot_orientations, axis=1)
    if np.any(target_norms < 1e-8) or np.any(robot_norms < 1e-8):
        return None
    target_orientations = target_orientations / target_norms[:, None]
    robot_orientations = robot_orientations / robot_norms[:, None]

    translation = pelvis_position - robot_positions[0]
    return SparseMarkerState(
        target_positions=target_positions + translation,
        target_orientations_wxyz=target_orientations,
        robot_positions=robot_positions + translation,
        robot_orientations_wxyz=robot_orientations,
    )


def _append_sphere(scene, position: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.full(3, radius, dtype=np.float64),
        position,
        np.eye(3, dtype=np.float64).reshape(-1),
        rgba,
    )
    scene.ngeom += 1


def _append_frame_axes(
    scene, position: np.ndarray, orientation_wxyz: np.ndarray, scale: float, width: float
) -> None:
    rotation = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, orientation_wxyz)
    rotation = rotation.reshape(3, 3)
    for axis, rgba in enumerate(AXIS_RGBA):
        if scene.ngeom >= scene.maxgeom:
            return
        end = position + scale * rotation[:, axis]
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_connector(
            geom, mujoco.mjtGeom.mjGEOM_ARROW, width, position, end
        )
        geom.rgba = rgba
        geom.emission = 1.0
        scene.ngeom += 1


def populate_sparse_marker_scene(scene, state: SparseMarkerState) -> None:
    """Replace user-scene geoms with 5 target and 5 robot points plus axes."""

    scene.ngeom = 0
    groups = (
        (
            state.target_positions,
            state.target_orientations_wxyz,
            TARGET_POINT_RADIUS,
            TARGET_FRAME_SCALE,
            TARGET_RGBA,
        ),
        (
            state.robot_positions,
            state.robot_orientations_wxyz,
            ROBOT_POINT_RADIUS,
            ROBOT_FRAME_SCALE,
            ROBOT_RGBA,
        ),
    )
    for positions, orientations, radius, axis_scale, rgba in groups:
        for point in range(5):
            _append_sphere(scene, positions[point], radius, rgba)
            _append_frame_axes(
                scene,
                positions[point],
                orientations[point],
                axis_scale,
                max(0.004, radius * 0.2),
            )


class SparseMarkerVisualizer:
    """Latest-only ``g1_debug`` subscriber feeding MuJoCo user-scene markers."""

    def __init__(self, host: str = "localhost", port: int = 5557, stale_seconds: float = 0.5):
        from deploy.utils.data_collection.zmq_state_subscriber import ZMQStateSubscriber

        self._subscriber = ZMQStateSubscriber(host=host, port=port, topic="g1_debug")
        self._stale_seconds = stale_seconds
        self._state: Optional[SparseMarkerState] = None
        self._last_valid_time: Optional[float] = None

    def update(self, viewer, mujoco_pelvis_position: np.ndarray) -> None:
        now = time.monotonic()
        message = self._subscriber.get_msg()
        if message is not None:
            self._state = decode_sparse_marker_state(message, mujoco_pelvis_position)
            self._last_valid_time = now if self._state is not None else None

        if self._last_valid_time is not None and now - self._last_valid_time > self._stale_seconds:
            self._state = None
            self._last_valid_time = None

        with viewer.lock():
            if self._state is None:
                viewer.user_scn.ngeom = 0
            else:
                populate_sparse_marker_scene(viewer.user_scn, self._state)

    def close(self) -> None:
        if self._subscriber is not None:
            self._subscriber.close()
            self._subscriber = None
