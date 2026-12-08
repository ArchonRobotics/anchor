# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""MuJoCo geometry shared by the Pico/PNL target preview."""

from __future__ import annotations

import numpy as np


def _capsule_between(p0: np.ndarray, p1: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Pos, rotation matrix, and half-length of a capsule spanning p0→p1.

    Mirrors ``mocap_zmq_streamer._capsule_between`` (reimplemented here to avoid
    importing that torch-heavy module just for one geometry helper).
    """
    mid = 0.5 * (p0 + p1)
    diff = p1 - p0
    length = float(np.linalg.norm(diff))
    if length < 1e-8:
        return mid, np.eye(3), 0.0
    z_axis = diff / length
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z_axis, up)) > 0.99:
        up = np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return mid, rot, length / 2.0


_IDENTITY_MAT = np.eye(3).flatten()


_AXIS_LENGTH = 0.35


_AXIS_WIDTH = 0.008


_AXIS_RGBA = np.array(
    [
        [1.0, 0.15, 0.15, 1.0],
        [0.15, 0.8, 0.15, 1.0],
        [0.2, 0.35, 1.0, 1.0],
    ],
    dtype=np.float32,
)


def _draw_world_axes(scn) -> None:
    """Append the origin coordinate triad (three arrows) to a scene."""
    import mujoco

    for axis in range(3):
        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            type=mujoco.mjtGeom.mjGEOM_ARROW,
            size=np.zeros(3),
            pos=np.zeros(3),
            mat=_IDENTITY_MAT,
            rgba=_AXIS_RGBA[axis],
        )
        end = np.zeros(3)
        end[axis] = _AXIS_LENGTH
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, _AXIS_WIDTH, np.zeros(3), end)
        scn.ngeom += 1


_JOINT_AXIS_LENGTH = 0.06


_JOINT_AXIS_WIDTH = 0.0035


def _draw_joint_axes(scn, joints_m: np.ndarray, mats: np.ndarray, ok: np.ndarray) -> None:
    """Append every joint's orientation triad (RGB -> its local XYZ) to a scene.

    ``mats`` is (24, 3, 3): each joint's device rotation already mapped into
    the robot frame (columns = the axes to draw). ``ok`` masks out joints whose
    recorded quaternion was degenerate.
    """
    import mujoco

    for j in range(joints_m.shape[0]):
        if not ok[j]:
            continue
        origin = joints_m[j].astype(np.float64)
        for axis in range(3):
            if scn.ngeom >= scn.maxgeom:
                return
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                geom,
                type=mujoco.mjtGeom.mjGEOM_ARROW,
                size=np.zeros(3),
                pos=np.zeros(3),
                mat=_IDENTITY_MAT,
                rgba=_AXIS_RGBA[axis],
            )
            end = origin + _JOINT_AXIS_LENGTH * mats[j, :, axis].astype(np.float64)
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_ARROW, _JOINT_AXIS_WIDTH, origin, end
            )
            scn.ngeom += 1


_MINIMAL_SCENE = """
<mujoco model="skeleton_replay">
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
             width="512" height="3072"/>
    <texture name="groundplane" type="2d" builtin="checker" mark="edge"
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.15 0.2" markrgb="0.8 0.8 0.8"
             width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true"
              texrepeat="5 5" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane"/>
    <!-- Fixed red marker at the world origin: a stable reference the skeleton
         moves relative to (global translation is kept by default). -->
    <geom name="origin_marker" type="sphere" size="0.05" pos="0 0 0"
          rgba="1 0 0 1" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
"""


