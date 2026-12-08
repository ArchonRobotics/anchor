# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""MuJoCo view of an H-prime frame at its global position (``--viz``).

Shared by ``human_scaled_zmq_replay_pico.py`` (a recording, frame by frame)
and ``human_scaled_zmq_streamer.py`` (live): both hand :func:`draw_h_prime`
one :class:`HPrimeFrame` -- the 14-link H-prime the wire's five points were
selected from, the five points themselves with their rotations, the other
frames of the published window, and the pelvis' ground path so far -- and get
the same picture: the 14-link figure with bones (blue left, red right), the
five wire points in orange with orientation triads, the window's other frames
as faded orange dots, the trail on the floor and the world origin triad.

``z_offset`` lifts only what is drawn (links, wire points, window ghosts); the
trail stays on the floor and nothing published changes. It exists because a
raw PICO take sits wherever the headset's origin left it -- usually a metre
under the floor, where the opaque checkerboard hides it -- and
``--kinematic-global`` is not always wanted.

mujoco is imported inside the functions that need it, so importing this
module costs nothing on a machine without it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from deploy.utils.motion_lib.human_scaled import HUMAN_SCALED_VR5_LINK_NAMES
from deploy.utils.teleop.sparse_human import H_PRIME_LINK_NAMES

# Fixed SOMA 14-link hierarchy (HumanToHPrimeMapper refuses any other), as
# (child, parent) indices into H_PRIME_LINK_NAMES.
_H_PRIME_PARENTS = {
    "Chest": "Hips",
    "LeftArm": "Chest",
    "LeftForeArm": "LeftArm",
    "LeftHand": "LeftForeArm",
    "RightArm": "Chest",
    "RightForeArm": "RightArm",
    "RightHand": "RightForeArm",
    "LeftLeg": "Hips",
    "LeftShin": "LeftLeg",
    "LeftFoot": "LeftShin",
    "RightLeg": "Hips",
    "RightShin": "RightLeg",
    "RightFoot": "RightShin",
}
H_PRIME_BONES = tuple(
    (H_PRIME_LINK_NAMES.index(child), H_PRIME_LINK_NAMES.index(parent))
    for child, parent in _H_PRIME_PARENTS.items()
)
# Rows of the wire's five points inside the 14-link frame.
VR5_ROWS = tuple(H_PRIME_LINK_NAMES.index(name) for name in HUMAN_SCALED_VR5_LINK_NAMES)

LIMB_RGBA = {
    "torso": (0.82, 0.82, 0.86, 1.0),
    "left": (0.35, 0.55, 1.0, 1.0),
    "right": (1.0, 0.45, 0.35, 1.0),
}
WIRE_RGBA = (1.0, 0.72, 0.1, 1.0)  # the five points on the wire, current frame
WINDOW_RGBA = (1.0, 0.72, 0.1, 0.3)  # the other frames of the published window
TRAIL_RGBA = (0.15, 0.85, 0.95, 0.75)
BONE_RADIUS = 0.018
JOINT_RADIUS = 0.028
WIRE_RADIUS = 0.045
WINDOW_RADIUS = 0.022
TRAIL_RADIUS = 0.015
TRAIL_MAX = 400

# GLFW keycodes the replay honours from the viewer window; the streamer passes
# an empty map (closing its window stops the drawing, never the stream).
REPLAY_CONTROLS: Mapping[int, str] = {
    32: " ",
    82: "r",
    114: "r",
    78: "n",
    110: "n",
    81: "q",
    113: "q",
}


@dataclass
class HPrimeFrame:
    """Everything :func:`draw_h_prime` needs for one picture.

    ``h_prime_position`` is the 14-link frame ``(14, 3)`` the wire points were
    selected from; ``wire_position`` / ``wire_quaternion_wxyz`` are those five
    points ``(5, 3)`` / ``(5, 4)``; ``window_positions`` ``(k, 5, 3)`` are the
    published window's other frames (drawn faded) and ``trail_xy`` ``(m, 2)``
    the pelvis' ground path so far -- both optional.
    """

    h_prime_position: np.ndarray
    wire_position: np.ndarray
    wire_quaternion_wxyz: np.ndarray
    window_positions: np.ndarray | None = None
    trail_xy: np.ndarray | None = None


def limb_of(name: str) -> str:
    return "left" if name.startswith("Left") else "right" if name.startswith("Right") else "torso"


def _add_sphere(scn, pos: np.ndarray, radius: float, rgba) -> bool:
    import mujoco

    if scn.ngeom >= scn.maxgeom:
        return False
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1
    return True


def draw_h_prime(scn, frame: HPrimeFrame, z_offset: float = 0.0) -> None:
    """Append one H-prime frame, at its global position, to a MuJoCo scene.

    Append-only, so it serves the passive viewer's ``user_scn`` and an
    offscreen ``MjvScene`` alike. Stops quietly when the scene is full.
    """
    import mujoco
    from scipy.spatial.transform import Rotation

    from deploy.utils.teleop.viz_geometry import _capsule_between
    from deploy.utils.teleop.viz_geometry import _draw_joint_axes, _draw_world_axes

    _draw_world_axes(scn)
    lift = np.array([0.0, 0.0, float(z_offset)])

    if frame.trail_xy is not None and len(frame.trail_xy):
        trail = np.asarray(frame.trail_xy, dtype=np.float64)
        rows = np.unique(np.linspace(0, len(trail) - 1, min(TRAIL_MAX, len(trail))).astype(int))
        for row in rows:
            if not _add_sphere(scn, (trail[row, 0], trail[row, 1], 0.01), TRAIL_RADIUS, TRAIL_RGBA):
                return

    joints = np.asarray(frame.h_prime_position, dtype=np.float64) + lift
    for child, parent in H_PRIME_BONES:
        if scn.ngeom >= scn.maxgeom:
            return
        mid, rot, half = _capsule_between(joints[parent], joints[child])
        if half < 1e-6:
            continue
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([BONE_RADIUS, half, 0.0]),
            pos=mid,
            mat=rot.flatten().astype(np.float64),
            rgba=np.asarray(LIMB_RGBA[limb_of(H_PRIME_LINK_NAMES[child])], dtype=np.float32),
        )
        scn.ngeom += 1
    for index, name in enumerate(H_PRIME_LINK_NAMES):
        if not _add_sphere(scn, joints[index], JOINT_RADIUS, LIMB_RGBA[limb_of(name)]):
            return

    if frame.window_positions is not None:
        for window_frame in np.asarray(frame.window_positions, dtype=np.float64):
            for point in window_frame:
                if not _add_sphere(scn, point + lift, WINDOW_RADIUS, WINDOW_RGBA):
                    return
    wire = np.asarray(frame.wire_position, dtype=np.float64) + lift
    for point in wire:
        if not _add_sphere(scn, point, WIRE_RADIUS, WIRE_RGBA):
            return
    wxyz = np.asarray(frame.wire_quaternion_wxyz, dtype=np.float64)
    mats = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    _draw_joint_axes(scn, wire, mats, np.ones(len(wire), dtype=bool))


def viewer_key_to_control(
    keycode: int, controls: Mapping[int, str] = REPLAY_CONTROLS
) -> str | None:
    """GLFW keycode from the viewer window -> the terminal control it stands for."""
    return controls.get(keycode)


def floor_hint(lowest_z: float, z_offset: float, *, published_fix: str | None = None) -> str | None:
    """A one-line hint when the drawn figure would be under the floor, else None."""
    lowest = float(lowest_z) + float(z_offset)
    if lowest >= 0.0:
        return None
    return (
        f"Viewer: H-prime sits under the floor (lowest point z={lowest:+.2f} m"
        + (f" after --viz-z-offset {z_offset:g}" if z_offset else "")
        + f"); --viz-z-offset {-lowest + 0.02:.2f} lifts the drawing only"
        + (f", {published_fix}" if published_fix else "")
    )


class HPrimeViewer:
    """A passive MuJoCo viewer that draws one :class:`HPrimeFrame` per call.

    Keys named in ``controls`` (GLFW keycode -> control character) are queued
    for the caller to read like terminal keys; with an empty map the window is
    display-only.
    """

    def __init__(
        self, z_offset: float = 0.0, controls: Mapping[int, str] = REPLAY_CONTROLS
    ) -> None:
        import mujoco
        import mujoco.viewer

        from deploy.utils.teleop.viz_geometry import _MINIMAL_SCENE

        self.model = mujoco.MjModel.from_xml_string(_MINIMAL_SCENE)
        self.data = mujoco.MjData(self.model)
        self.z_offset = float(z_offset)
        self.controls = dict(controls)
        self.keys: deque[str] = deque()
        self.viewer = mujoco.viewer.launch_passive(
            self.model,
            self.data,
            show_left_ui=False,
            show_right_ui=False,
            key_callback=self._on_key,
        )
        self.viewer.cam.distance = 3.5
        self.viewer.cam.elevation = -18
        self.viewer.cam.azimuth = 135

    def _on_key(self, keycode: int) -> None:
        control = viewer_key_to_control(keycode, self.controls)
        if control is not None:
            self.keys.append(control)

    def pop_key(self) -> str | None:
        return self.keys.popleft() if self.keys else None

    def is_running(self) -> bool:
        return self.viewer.is_running()

    def draw(self, frame: HPrimeFrame) -> None:
        scn = self.viewer.user_scn
        scn.ngeom = 0
        draw_h_prime(scn, frame, z_offset=self.z_offset)
        # Follow the pelvis without fighting the operator's orbit.
        self.viewer.cam.lookat[:] = np.asarray(frame.h_prime_position[0], dtype=np.float64) + (
            0.0,
            0.0,
            self.z_offset,
        )
        self.viewer.sync()

    def close(self) -> None:
        self.viewer.close()
