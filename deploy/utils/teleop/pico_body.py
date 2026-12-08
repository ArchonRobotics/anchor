# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""PICO 24-joint body tracking -> SOMA 14-link H-prime global pose.

This is the PICO-side twin of ``sparse_human.axis_local_to_soma_global``: it turns
one raw device frame into the two 14-name dictionaries that
``HumanToHPrimeMapper.map_global_pose`` consumes.  Everything downstream of that
call (scaling, VR-5 selection, packing, publishing) is shared with the Noitom
path and is not touched here.

Two structural differences from the Axis/PNS front end are worth knowing:

* **No forward kinematics.**  ``xrt.get_body_joints_pose()`` already returns
  *global* joint transforms, so there is nothing to accumulate down a chain.  The
  Axis path has to run 59-joint FK first because MocapApi reports parent-relative
  offsets.
* **No ``facing_direction``.**  That knob exists to rotate the Axis/BVH authoring
  frame into the robot frame.  Here :data:`PICO_FRAME_TRANSFORMS` plays the same
  role, so the two must never both be applied.

Quaternion conventions at the boundaries, since this is where mistakes hide:

* PICO wire: **xyzw**, global, one per joint
* this module's output: **xyzw**, global, robot frame -- matching what
  ``map_global_pose`` documents
* sparse protocol-v5 wire: wxyz, converted later by ``select_h_prime_vr5``

Positions are metres throughout (the Axis path's centimetres never appear here).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from deploy.utils.teleop.constants import (
    SMPL_JOINT_NAMES,
    SMPL_NUM_JOINTS,
    SMPL_PARENT_INDICES,
)
from deploy.utils.teleop.sparse_human import (
    H_PRIME_LINK_NAMES,
    _normalize_quaternion_xyzw,
    _quat_mul_xyzw,
    _quat_rotate_xyzw,
)

PICO_BODY_NUM_JOINTS = SMPL_NUM_JOINTS
PICO_BODY_JOINT_NAMES = tuple(SMPL_JOINT_NAMES)
PICO_BODY_PARENT_INDICES = tuple(SMPL_PARENT_INDICES)

# Deliberately NOT reusing pico_manager_thread_server.PoseStreamer.parent_indices:
# that literal is 25 entries truncated to 24, which leaves parents[23] == 22, i.e.
# right_hand parented to left_hand instead of right_wrist. constants.py is correct.
assert PICO_BODY_PARENT_INDICES[23] == 21, "right_hand must be parented to right_wrist"

# PICO/SMPL joint index for each SOMA H-prime link, mirroring
# ``sparse_human.PNS_TO_SOMA``.  The PNS equivalent is named for cross-checking.
#
# Beware the naming collision: SOMA "LeftLeg" is the HIP, while PNS "LeftLeg" is
# the KNEE.  Reading this table as if the names lined up silently swaps the two.
PICO_TO_SOMA: dict[str, int] = {
    "Hips": 0,          # pelvis          (PNS Hips)
    "Chest": 9,         # spine3          (PNS Spine2) -- parent of neck + both collars
    "LeftArm": 16,      # left_shoulder   (PNS LeftArm)
    "LeftForeArm": 18,  # left_elbow      (PNS LeftForeArm)
    "LeftHand": 20,     # left_wrist      (PNS LeftHand)
    "RightArm": 17,     # right_shoulder  (PNS RightArm)
    "RightForeArm": 19,  # right_elbow     (PNS RightForeArm)
    "RightHand": 21,    # right_wrist     (PNS RightHand)
    "LeftLeg": 1,       # left_hip        (PNS LeftUpLeg)
    "LeftShin": 4,      # left_knee       (PNS LeftLeg)
    "LeftFoot": 7,      # left_ankle      (PNS LeftFoot)
    "RightLeg": 2,      # right_hip       (PNS RightUpLeg)
    "RightShin": 5,     # right_knee      (PNS RightLeg)
    "RightFoot": 8,     # right_ankle     (PNS RightFoot)
}
assert set(PICO_TO_SOMA) == set(H_PRIME_LINK_NAMES)

# Source chains skipped between an H-prime link and its H-prime parent, i.e. the
# PICO twin of ``sparse_human_calibration._skipped_source_chain``.  Only the
# arms' entries are load-bearing: they are what puts LeftArm/RightArm into
# fixed-anchor mode during calibration, exactly as PNS's LeftShoulder does.
PICO_SKIPPED_SOURCE_CHAIN: dict[str, tuple[str, ...]] = {
    "Chest": ("spine1", "spine2"),
    "LeftArm": ("left_collar",),
    "RightArm": ("right_collar",),
    "LeftForeArm": (),
    "LeftHand": (),
    "RightForeArm": (),
    "RightHand": (),
    "LeftLeg": (),
    "LeftShin": (),
    "LeftFoot": (),
    "RightLeg": (),
    "RightShin": (),
    "RightFoot": (),
}

# Device frame -> robot frame (X forward, Y left, Z up).
#
# "openxr" is the standard right-handed OpenXR convention (X right, Y up, Z back).
# "legacy_q" is the matrix three_point_pose.py:111 has always used; it is exactly
# Rz(-90 deg) @ openxr -- a valid handedness-preserving conversion that leaves the
# operator facing 90 deg off.  That yaw cancels in the 3-point path because
# everything there is root-relative, but it does NOT cancel in sparse v5, where
# the deploy's heading_alignment is identity until the operator presses q/e.
#
# Whether the PICO PC Service actually emits right-handed data is a hypothesis,
# not a proven fact -- the vendor docs say "Unity", which would be left-handed.
# ``chirality_sign`` settles it from the data itself; see the streamer's startup
# check.  If it ever reports a mirrored stream, add a det=-1 entry rather than
# quietly negating an axis here.
PICO_FRAME_TRANSFORMS: dict[str, np.ndarray] = {
    "openxr": np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "legacy_q": np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    "identity": np.eye(3),
}
DEFAULT_PICO_FRAME = "openxr"


def yaw_quaternion_xyzw(yaw_radians: float) -> np.ndarray:
    """Rotation about robot +Z (up) as an xyzw quaternion."""
    half = 0.5 * float(yaw_radians)
    return np.array([0.0, 0.0, float(np.sin(half)), float(np.cos(half))], dtype=np.float64)


def frame_transform_quaternion_xyzw(transform: str | np.ndarray) -> np.ndarray:
    """The xyzw quaternion for a named (or explicit) device->robot rotation."""
    from scipy.spatial.transform import Rotation

    matrix = resolve_frame_transform(transform)
    if np.linalg.det(matrix) < 0.0:
        raise ValueError(
            "Device->robot transform is a reflection; a mirrored stream cannot be "
            "expressed as a quaternion rotation. Fix the source convention instead."
        )
    return _normalize_quaternion_xyzw(
        Rotation.from_matrix(matrix).as_quat(),  # scipy returns xyzw
        source="frame transform quaternion",
    )


def resolve_frame_transform(transform: str | np.ndarray) -> np.ndarray:
    """Look up a named transform, or validate an explicit 3x3 matrix."""
    if isinstance(transform, str):
        try:
            return PICO_FRAME_TRANSFORMS[transform]
        except KeyError:
            raise ValueError(
                f"Unknown PICO frame transform {transform!r}; "
                f"expected one of {sorted(PICO_FRAME_TRANSFORMS)}"
            ) from None
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"Frame transform must be 3x3, got {matrix.shape}")
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9):
        raise ValueError("Frame transform must be orthogonal")
    return matrix


def split_body_poses(body_poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a raw ``(24, 7)`` device frame into positions and xyzw quaternions."""
    poses = np.asarray(body_poses, dtype=np.float64)
    if poses.shape != (PICO_BODY_NUM_JOINTS, 7):
        raise ValueError(
            f"PICO body poses must have shape ({PICO_BODY_NUM_JOINTS}, 7), got {poses.shape}"
        )
    if not np.isfinite(poses).all():
        raise ValueError("PICO body poses contain NaN or Inf")
    return poses[:, :3].copy(), poses[:, 3:].copy()


def pico_frame_to_robot(
    positions: np.ndarray,
    quaternions_xyzw: np.ndarray,
    *,
    transform: str | np.ndarray = DEFAULT_PICO_FRAME,
    world_yaw_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a whole device frame into the robot frame.

    This is an *active rotation of the entire rig*, not a basis change: positions
    are rotated and global orientations are left-multiplied, exactly as
    ``axis_local_to_soma_global`` applies its root quaternion.  Conjugating the
    orientations instead would leave the skeleton looking plausible while its
    rotations disagreed with its positions.
    """
    positions = np.asarray(positions, dtype=np.float64)
    quaternions_xyzw = np.asarray(quaternions_xyzw, dtype=np.float64)
    if positions.shape != (PICO_BODY_NUM_JOINTS, 3):
        raise ValueError(f"PICO positions must be ({PICO_BODY_NUM_JOINTS}, 3)")
    if quaternions_xyzw.shape != (PICO_BODY_NUM_JOINTS, 4):
        raise ValueError(f"PICO quaternions must be ({PICO_BODY_NUM_JOINTS}, 4)")

    rotation = frame_transform_quaternion_xyzw(transform)
    if world_yaw_rad:
        rotation = _quat_mul_xyzw(yaw_quaternion_xyzw(world_yaw_rad), rotation)

    robot_positions = _quat_rotate_xyzw(rotation, positions)
    robot_quaternions = _normalize_quaternion_xyzw(
        _quat_mul_xyzw(
            rotation,
            _normalize_quaternion_xyzw(quaternions_xyzw, source="PICO joint rotations"),
        ),
        source="PICO joint rotations (robot frame)",
    )
    return robot_positions, robot_quaternions


def pico_global_to_soma_global(
    positions: np.ndarray, quaternions_xyzw: np.ndarray, *, include_toes: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Select 14 policy links, optionally retaining the two calibration toes."""
    positions = np.asarray(positions, dtype=np.float64)
    quaternions_xyzw = np.asarray(quaternions_xyzw, dtype=np.float64)
    if positions.shape != (PICO_BODY_NUM_JOINTS, 3):
        raise ValueError(f"PICO positions must be ({PICO_BODY_NUM_JOINTS}, 3)")
    if quaternions_xyzw.shape != (PICO_BODY_NUM_JOINTS, 4):
        raise ValueError(f"PICO quaternions must be ({PICO_BODY_NUM_JOINTS}, 4)")
    position_by_name = {
        name: positions[index].copy() for name, index in PICO_TO_SOMA.items()
    }
    quaternion_by_name = {
        name: quaternions_xyzw[index].copy() for name, index in PICO_TO_SOMA.items()
    }
    if include_toes:
        for source_name, target_name in (("left_foot", "LeftToeBase"), ("right_foot", "RightToeBase")):
            index = PICO_BODY_JOINT_NAMES.index(source_name)
            position_by_name[target_name] = positions[index].copy()
            quaternion_by_name[target_name] = quaternions_xyzw[index].copy()
    return position_by_name, quaternion_by_name


def chirality_sign(positions: np.ndarray) -> float:
    """Signed volume testing whether a body frame is right- or left-handed.

    Uses anatomy only, so it needs no ground truth and no knowledge of the
    device's declared convention::

        u = left_hip  -> right_hip reversed  (anatomically LEFT)
        v = pelvis    -> spine3              (anatomically UP)
        w = ankle     -> foot                (anatomically FORWARD)

    In a right-handed frame ``left x up = forward``, so ``dot(cross(u, v), w) > 0``.
    A negative value means the incoming triple is mirrored, which would drive the
    robot's opposite limb -- silently, and while still looking like a person.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape != (PICO_BODY_NUM_JOINTS, 3):
        raise ValueError(f"PICO positions must be ({PICO_BODY_NUM_JOINTS}, 3)")
    left = positions[1] - positions[2]      # left_hip - right_hip
    up = positions[9] - positions[0]        # spine3 - pelvis
    forward = 0.5 * (
        (positions[10] - positions[7]) + (positions[11] - positions[8])
    )                                       # mean ankle -> foot (toes)
    return float(np.dot(np.cross(left, up), forward))


def body_forward_yaw(positions: np.ndarray) -> float:
    """Yaw (radians) of the operator's facing direction in the robot frame.

    ``left x up`` is forward in a right-handed frame; projecting it on the ground
    plane gives the heading that ``--align-yaw-on-start`` cancels so the operator
    can simply stand facing the way the robot faces.
    """
    positions = np.asarray(positions, dtype=np.float64)
    left = positions[1] - positions[2]
    up = positions[9] - positions[0]
    forward = np.cross(left, up)
    if float(np.hypot(forward[0], forward[1])) < 1e-6:
        raise ValueError("Cannot infer body forward: hips/spine are vertically degenerate")
    return float(np.arctan2(forward[1], forward[0]))


def pico_rest_offsets(
    position_frames: np.ndarray,
    quaternion_xyzw_frames: np.ndarray,
    *,
    max_allowed_nonroot_std_m: float = 0.005,
) -> tuple[np.ndarray, float]:
    """Recover pose-independent bone offsets from arbitrary-pose PICO frames.

    PICO reports SMPL-convention *global* joint rotations, so under SMPL forward
    kinematics ``p_j = p_parent + R_parent (J_j - J_parent)`` and therefore

        o_j := R_parent^-1 (p_j - p_parent)

    is a rig constant, independent of pose.  That is the direct analogue of the
    Axis suit's calibrated local bone offsets, and it means the operator does not
    have to hold a T-pose -- exactly the property ``profile_from_axis_samples``
    relies on for the Noitom path.

    The stationarity check is doing double duty: if PICO's quaternions were not
    global SMPL rotations, ``o_j`` would not be constant and this would refuse to
    calibrate rather than silently emit a wrong profile.
    """
    positions = np.asarray(position_frames, dtype=np.float64)
    quaternions = np.asarray(quaternion_xyzw_frames, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[1:] != (PICO_BODY_NUM_JOINTS, 3):
        raise ValueError(
            f"PICO position frames must be [N,{PICO_BODY_NUM_JOINTS},3], got {positions.shape}"
        )
    if quaternions.ndim != 3 or quaternions.shape[1:] != (PICO_BODY_NUM_JOINTS, 4):
        raise ValueError(
            f"PICO quaternion frames must be [N,{PICO_BODY_NUM_JOINTS},4], "
            f"got {quaternions.shape}"
        )
    if len(positions) != len(quaternions):
        raise ValueError("PICO position and quaternion frame counts differ")
    if len(positions) < 5:
        raise ValueError("PICO calibration needs at least 5 frames")
    if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
        raise ValueError("PICO calibration frames contain NaN or Inf")

    quaternions = _normalize_quaternion_xyzw(
        quaternions, source="PICO calibration rotations"
    )
    offsets = np.zeros_like(positions)
    for joint_index, parent_index in enumerate(PICO_BODY_PARENT_INDICES):
        if parent_index < 0:
            continue
        delta = positions[:, joint_index] - positions[:, parent_index]
        parent_inverse = quaternions[:, parent_index].copy()
        parent_inverse[:, :3] *= -1.0
        offsets[:, joint_index] = _quat_rotate_xyzw(parent_inverse, delta)

    nonroot_std = np.std(offsets[:, 1:, :], axis=0)
    max_std = float(np.max(nonroot_std))
    if max_std > max_allowed_nonroot_std_m:
        raise ValueError(
            "PICO bone offsets are not static enough to calibrate: "
            f"max_std={max_std:.5f} m > {max_allowed_nonroot_std_m:.5f} m. "
            "Either the operator moved a limb out of tracking range, or the device "
            "rotations are not SMPL-convention global rotations."
        )
    median = np.median(offsets, axis=0)
    median[0] = 0.0  # root translation is live motion, not rig geometry
    return median, max_std


def _rest_world_from_offsets(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FK the calibrated offsets with identity rotations: (world positions, identity quats)."""
    offsets = np.asarray(offsets, dtype=np.float64)
    if offsets.shape != (PICO_BODY_NUM_JOINTS, 3):
        raise ValueError(f"PICO rest offsets must be ({PICO_BODY_NUM_JOINTS}, 3)")
    if not np.isfinite(offsets).all():
        raise ValueError("PICO rest offsets contain NaN or Inf")

    world = np.zeros_like(offsets)
    for joint_index, parent_index in enumerate(PICO_BODY_PARENT_INDICES):
        world[joint_index] = (
            offsets[joint_index]
            if parent_index < 0
            else world[parent_index] + offsets[joint_index]
        )
    identity = np.zeros((PICO_BODY_NUM_JOINTS, 4), dtype=np.float64)
    identity[:, 3] = 1.0
    return world, identity


def rest_pose_forward_yaw(
    offsets: np.ndarray, *, transform: str | np.ndarray = DEFAULT_PICO_FRAME
) -> float:
    """Facing (radians) of the identity-rotation rest body in the robot frame.

    The rest pose a profile bakes is the calibrated offsets FK'd with IDENTITY
    device rotations, so its facing is a constant of the rig and the frame
    convention (openxr: ~0; legacy_q: its inherent -90 deg) -- it does not
    depend on where the operator faced during capture. THIS is the yaw a
    calibration must cancel to write an axis-aligned rest pose. Cancelling the
    operator's live facing instead bakes that facing into the fixed-anchor arm
    offsets (the g1 T-pose deltas are fixed robot-world vectors), twisting the
    robot's arms about the body axis by exactly the capture-time facing.
    """
    world, identity = _rest_world_from_offsets(offsets)
    robot_position, _ = pico_frame_to_robot(world, identity, transform=transform)
    return body_forward_yaw(robot_position)


def pico_rest_pose_from_offsets(
    offsets: np.ndarray,
    *,
    transform: str | np.ndarray = DEFAULT_PICO_FRAME,
    world_yaw_rad: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """FK the rest offsets with identity local rotations, grounded at the feet.

    Every rest orientation is identity in the device frame, so in the robot frame
    all calibration points share the frame-transform quaternion. That mirrors the
    Noitom rest pose, where every link's orientation is exactly ``facing``.
    """
    world, identity = _rest_world_from_offsets(offsets)
    robot_position, robot_quaternion = pico_frame_to_robot(
        world, identity, transform=transform, world_yaw_rad=world_yaw_rad
    )
    # Ground on the lowest foot so the rest pose has the same z datum the Noitom
    # profile gets from _ground_root_offset.
    foot_z = min(
        float(robot_position[PICO_TO_SOMA["LeftFoot"]][2]),
        float(robot_position[PICO_TO_SOMA["RightFoot"]][2]),
    )
    robot_position[:, 2] -= foot_z
    # Preserve toe geometry only at the calibration boundary; the live mapper
    # and protocol continue to consume the original 14 H-prime links.
    return pico_global_to_soma_global(robot_position, robot_quaternion, include_toes=True)


def pico_skeleton_fingerprint(offsets: np.ndarray) -> str:
    """Stable hash of the calibrated bone lengths, for config provenance."""
    import hashlib
    import json

    offsets = np.asarray(offsets, dtype=np.float64)
    payload = {
        "joint_names": list(PICO_BODY_JOINT_NAMES),
        "parent_indices": list(PICO_BODY_PARENT_INDICES),
        "nonroot_bone_lengths_mm": np.round(
            np.linalg.norm(offsets[1:], axis=1) * 1000.0, 1
        ).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def soma_rest_pose_from_frames(
    position_frames: np.ndarray,
    quaternion_xyzw_frames: np.ndarray,
    *,
    transform: str | np.ndarray = DEFAULT_PICO_FRAME,
    world_yaw_rad: float = 0.0,
    max_allowed_nonroot_std_m: float = 0.005,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Full calibration front end: raw frames -> 14-link rest pose + provenance."""
    offsets, max_std = pico_rest_offsets(
        position_frames,
        quaternion_xyzw_frames,
        max_allowed_nonroot_std_m=max_allowed_nonroot_std_m,
    )
    position, quaternion = pico_rest_pose_from_offsets(
        offsets, transform=transform, world_yaw_rad=world_yaw_rad
    )
    source_skeleton = {
        "schema": "pico_smpl_24_v1",
        "fingerprint_sha256": pico_skeleton_fingerprint(offsets),
        "source": "xrobotoolkit_sdk.get_body_joints_pose",
        "pico_frame": transform if isinstance(transform, str) else "explicit_matrix",
        "world_yaw_deg": float(np.degrees(world_yaw_rad)),
        "sample_count": int(len(position_frames)),
        "max_nonroot_std_m": max_std,
        "nonroot_local_offsets_m": np.round(offsets[1:], 6).tolist(),
        "nonroot_bone_lengths_m": np.round(
            np.linalg.norm(offsets[1:], axis=1), 6
        ).tolist(),
    }
    return position, quaternion, source_skeleton


def validate_pico_operator_calibration(config: Mapping) -> dict:
    """Require a captured operator skeleton before managed live teleoperation."""
    if (config.get("config_version") != "v6" or config.get("retarget_version") != "v6"
            or config.get("scale_mode") != "parent_relative_segment_anchor_leg_pelvis_relative"):
        raise ValueError("Managed PICO teleop requires the human scale/SOMA v6 H-prime mapping")
    from .sparse_human_calibration import validate_pico_root_scale_reference
    validate_pico_root_scale_reference(config)
    source = config.get("source_skeleton") or {}
    if (source.get("schema") != "pico_smpl_24_v1" or source.get("pico_frame") != "openxr"
            or type(source.get("smpl_fk")) is not bool):
        raise ValueError("Expected a calibrated OpenXR PICO skeleton with an explicit smpl_fk mode")
    if source.get("capture_source") != "live" or not source.get("calibrated_at"):
        raise ValueError("Live teleop requires an operator profile captured from the headset")
    count = source.get("sample_count")
    if type(count) is not int or count < 5:
        raise ValueError("Calibration needs at least five distinct skeleton samples")
    offsets = np.asarray(source.get("nonroot_local_offsets_m"), dtype=float)
    lengths = np.asarray(source.get("nonroot_bone_lengths_m"), dtype=float)
    if (offsets.shape != (23, 3) or lengths.shape != (23,)
            or not np.isfinite(offsets).all() or not np.isfinite(lengths).all()
            or np.any(lengths <= 0)
            or not np.allclose(np.linalg.norm(offsets, axis=1), lengths, atol=2e-6, rtol=0)):
        raise ValueError("Calibration must contain 23 finite matching bone offsets and lengths")
    fingerprint = source.get("fingerprint_sha256", "")
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("Missing calibrated skeleton fingerprint")
    return source


def validate_pico_profile_against_config(
    offsets: np.ndarray,
    config: Mapping,
    *,
    max_abs_diff_m: float = 0.01,
    max_mean_diff_m: float = 0.0025,
) -> dict:
    """Check live bone lengths against the ones baked into a PICO scaler config.

    The PICO twin of ``sparse_human_calibration.validate_profile_against_config``.
    The key name differs from the Noitom one on purpose: a PICO config must not
    accidentally satisfy the Axis streamer's embedded-profile check, nor vice
    versa.
    """
    source = config.get("source_skeleton") or {}
    schema = str(source.get("schema", ""))
    if schema != "pico_smpl_24_v1":
        raise ValueError(
            f"Scaler config is not a PICO profile (source_skeleton.schema={schema!r}); "
            "the Noitom and PICO scalers are not interchangeable."
        )
    expected: Sequence[float] | None = source.get("nonroot_bone_lengths_m")
    if not expected:
        raise ValueError("PICO scaler config has no embedded nonroot_bone_lengths_m")
    measured = np.linalg.norm(np.asarray(offsets, dtype=np.float64)[1:], axis=1)
    expected_array = np.asarray(expected, dtype=np.float64)
    if measured.shape != expected_array.shape:
        raise ValueError(
            f"PICO bone-length count mismatch: measured {measured.shape}, "
            f"config {expected_array.shape}"
        )
    difference = np.abs(measured - expected_array)
    max_diff = float(np.max(difference))
    mean_diff = float(np.mean(difference))
    ok = max_diff <= max_abs_diff_m and mean_diff <= max_mean_diff_m
    return {
        "ok": ok,
        "max_abs_diff_m": max_diff,
        "mean_abs_diff_m": mean_diff,
        "worst_joint": PICO_BODY_JOINT_NAMES[1 + int(np.argmax(difference))],
    }
