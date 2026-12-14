# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Rebuild a PICO body frame on the SMPL rest skeleton (``--smpl-fk``).

PICO's joint *rotations* are SMPL-convention globals, but its joint *positions*
are the headset's own body estimate: proportions vary per operator, and the
elbow->wrist segment is not even rigid (the wrist follows the controller, the
elbow is IK-estimated, so its apparent length swings 21-33 cm with posture).
``smpl_fk_positions`` discards those positions and re-derives every joint by
forward kinematics from the SMPL rest skeleton -- the same body
``pico_manager_thread_server`` drives through ``compute_human_joints`` -- using
the device's global rotations and the device's root position:

    p[j] = p[parent(j)] + R_parent · (Ry(180°) · (J[j] - J[parent(j)]))

where ``J`` are the SMPL-X rest joints (``presets/smpl_rest_joints_24.npz``,
exported from ``human_joints_info.pkl``) and ``Ry(180°)`` carries SMPL's
canonical frame (Y up, +X body-left, +Z facing) into the frame PICO's global
rotations are expressed in -- fitted to 1° on a real take and reproducing
``compute_human_joints`` to 0.002 mm in pairwise joint distances (see tests).

The result has SMPL bone lengths for every operator, so one scaler config
calibrated with ``generate_pico_scaler_config.py --smpl-fk`` fits everyone and
the live profile check becomes an FK self-check instead of an operator check. Rotations are
returned unchanged; the root position is the device's.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from deploy.utils.teleop.constants import SMPL_NUM_JOINTS, SMPL_PARENT_INDICES

SMPL_REST_JOINTS_PATH = Path(__file__).resolve().parent / "presets" / "smpl_rest_joints_24.npz"

# SMPL canonical -> the frame PICO's global joint rotations live in. A pure yaw:
# SMPL faces +Z with +X to the body's left, PICO's rotation frames face -Z.
SMPL_TO_PICO_LOCAL = Rotation.from_euler("y", 180.0, degrees=True)


@lru_cache(maxsize=1)
def smpl_rest_joints() -> np.ndarray:
    """(24, 3) SMPL rest joint positions, canonical SMPL frame, metres."""
    data = np.load(SMPL_REST_JOINTS_PATH)
    joints = np.asarray(data["rest_joints_m"], dtype=np.float64)
    if joints.shape != (SMPL_NUM_JOINTS, 3):
        raise ValueError(f"{SMPL_REST_JOINTS_PATH}: expected (24, 3) rest joints, got {joints.shape}")
    if list(data["parent_indices"]) != list(SMPL_PARENT_INDICES):
        raise ValueError(f"{SMPL_REST_JOINTS_PATH}: parent table differs from SMPL_PARENT_INDICES")
    return joints


@lru_cache(maxsize=1)
def smpl_rest_offsets_pico() -> np.ndarray:
    """(24, 3) rest bone vectors child-parent, in each parent's PICO local frame."""
    joints = smpl_rest_joints()
    offsets = np.zeros_like(joints)
    for joint, parent in enumerate(SMPL_PARENT_INDICES):
        if parent >= 0:
            offsets[joint] = SMPL_TO_PICO_LOCAL.apply(joints[joint] - joints[parent])
    return offsets


def smpl_fk_positions(positions: np.ndarray, quaternions_xyzw: np.ndarray) -> np.ndarray:
    """Replace a device frame's joint positions by SMPL forward kinematics.

    ``positions``/``quaternions_xyzw`` are one raw PICO frame (24, 3)/(24, 4) in
    any global frame; only ``positions[0]`` (the root) and the rotations are
    used. Returns (24, 3) in that same frame.
    """
    positions = np.asarray(positions, dtype=np.float64)
    quaternions_xyzw = np.asarray(quaternions_xyzw, dtype=np.float64)
    if positions.shape != (SMPL_NUM_JOINTS, 3) or quaternions_xyzw.shape != (SMPL_NUM_JOINTS, 4):
        raise ValueError(
            f"expected (24, 3) positions and (24, 4) quaternions, got "
            f"{positions.shape} and {quaternions_xyzw.shape}"
        )
    offsets = smpl_rest_offsets_pico()
    rotations = Rotation.from_quat(quaternions_xyzw)
    out = np.zeros_like(positions)
    out[0] = positions[0]
    # SMPL_PARENT_INDICES is topologically ordered (parent index < child index).
    for joint, parent in enumerate(SMPL_PARENT_INDICES):
        if parent >= 0:
            out[joint] = out[parent] + rotations[parent].apply(offsets[joint])
    return out


def smpl_fk_frames(positions: np.ndarray, quaternions_xyzw: np.ndarray) -> np.ndarray:
    """Vectorised over a (T, 24, 3)/(T, 24, 4) take."""
    positions = np.asarray(positions, dtype=np.float64)
    quaternions_xyzw = np.asarray(quaternions_xyzw, dtype=np.float64)
    return np.stack(
        [smpl_fk_positions(p, q) for p, q in zip(positions, quaternions_xyzw)], axis=0
    )
