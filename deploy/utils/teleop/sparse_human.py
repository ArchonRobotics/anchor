# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Shared live/offline helpers for Sparse Human protocol-v5 teleoperation.

The live mapper intentionally reproduces the pointwise part of SOMA's
``HumanToRobotScaler`` with NumPy.  Its output is the same 14-link global H-prime
target consumed by ``tools/batch_common.py::sparse_one``; it is not a human-joint
position shortcut and it does not run robot IK.

Quaternion conventions are explicit at the boundaries:

* Axis Studio input: wxyz
* H-prime/scaler configuration: xyzw
* Sparse protocol-v5 wire data: wxyz (matching the existing deploy receiver)
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path

import numpy as np
import zmq

from deploy.utils.motion_lib.human_scaled import HUMAN_SCALED_VR5_LINK_NAMES
from deploy.utils.teleop.constants import (
    BVH_JOINT_NAMES,
    BVH_NUM_JOINTS,
    BVH_PARENT_INDICES,
)
from deploy.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

from deploy.utils.teleop.sparse_timing import SparseSampleClock, validate_sparse_timing

SPARSE_WINDOW_FRAMES = 5

# This is the insertion order of the default SOMA -> G1 retargeter's ik_map and
# therefore the exact order exported by build_retarget_debug_data()/sparse_one().
H_PRIME_LINK_NAMES = (
    "Hips",
    "Chest",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "RightLeg",
    "RightShin",
    "RightFoot",
)

# PNS/Axis Studio 59-joint BVH -> SOMA names. This mirrors
# soma-retargeter/tools/mappings/pns.json. Finger and unused spine joints stay in
# the FK hierarchy but are not H-prime effectors.
PNS_TO_SOMA = {
    "Hips": "Hips",
    "Spine2": "Chest",
    "Neck1": "Neck1",
    "LeftArm": "LeftArm",
    "LeftForeArm": "LeftForeArm",
    "LeftHand": "LeftHand",
    "RightArm": "RightArm",
    "RightForeArm": "RightForeArm",
    "RightHand": "RightHand",
    "LeftUpLeg": "LeftLeg",
    "LeftLeg": "LeftShin",
    "LeftFoot": "LeftFoot",
    "RightUpLeg": "RightLeg",
    "RightLeg": "RightShin",
    "RightFoot": "RightFoot",
}

_SEGMENT_MODES = {
    "parent_relative_segment",
    "parent_relative_segment_anchor",
    "parent_relative_segment_anchor_root_oriented",
    "parent_relative_segment_pelvis_anchor",
    "parent_relative_segment_anchor_leg_pelvis_relative",
    "parent_relative_segment_anchor_arm_leg_pelvis_relative",
    "parent_relative_segment_anchor_arm_pelvis_relative",
    "parent_relative_segment_anchor_arm_pelvis_relative_aligned",
}
_PELVIS_RELATIVE_SEGMENT_MODES = {
    "parent_relative_segment_anchor_leg_pelvis_relative",
    "parent_relative_segment_anchor_arm_leg_pelvis_relative",
    "parent_relative_segment_anchor_arm_pelvis_relative",
    "parent_relative_segment_anchor_arm_pelvis_relative_aligned",
}
_ALIGNED_PELVIS_RELATIVE_SEGMENT_MODES = {
    "parent_relative_segment_anchor_arm_pelvis_relative_aligned",
}


def _normalize_quaternion_xyzw(quaternion: np.ndarray, *, source: str) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(~np.isfinite(quaternion)) or np.any(norm < 1e-8):
        raise ValueError(f"{source}: quaternion contains NaN/Inf or has zero norm")
    return quaternion / norm


def _quat_mul_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product with NumPy broadcasting, both operands in xyzw order."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    lx, ly, lz, lw = np.moveaxis(left, -1, 0)
    rx, ry, rz, rw = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ),
        axis=-1,
    )


def _quat_inverse_xyzw(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    conjugate = quaternion.copy()
    conjugate[..., :3] *= -1.0
    return conjugate / np.sum(quaternion * quaternion, axis=-1, keepdims=True)


def _quat_rotate_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    q_xyz = quaternion[..., :3]
    q_w = quaternion[..., 3:4]
    twice_cross = 2.0 * np.cross(q_xyz, vector)
    return vector + q_w * twice_cross + np.cross(q_xyz, twice_cross)


def _axis_angle_xyzw(axis: Sequence[float], degrees: float) -> np.ndarray:
    axis_array = np.asarray(axis, dtype=np.float64)
    axis_array /= np.linalg.norm(axis_array)
    half_angle = math.radians(degrees) * 0.5
    return np.concatenate((axis_array * math.sin(half_angle), [math.cos(half_angle)]))


def facing_quaternion_xyzw(facing_direction: str) -> np.ndarray:
    """Match soma-retargeter's ``SpaceConverter(...).transform(identity)``."""
    if facing_direction == "Mujoco":
        return _axis_angle_xyzw((1.0, 0.0, 0.0), 90.0)
    if facing_direction == "Maya":
        q_y = _axis_angle_xyzw((0.0, 1.0, 0.0), 90.0)
        q_z = _axis_angle_xyzw((0.0, 0.0, 1.0), 90.0)
        return _quat_mul_xyzw(q_y, q_z)
    raise ValueError(f"Unknown facing direction {facing_direction!r}; expected 'Mujoco' or 'Maya'")


def axis_local_to_soma_global(
    local_positions_cm: np.ndarray,
    local_quaternions_wxyz: np.ndarray,
    *,
    facing_direction: str = "Mujoco",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run Axis 59-joint FK and return mapped SOMA global transforms.

    This matches BVH loading (centimetres -> metres), PNS joint renaming and the
    root transform used by ``tools/retarget_bvh.py``.
    """
    local_positions_cm = np.asarray(local_positions_cm, dtype=np.float64)
    local_quaternions_wxyz = np.asarray(local_quaternions_wxyz, dtype=np.float64)
    if local_positions_cm.shape != (BVH_NUM_JOINTS, 3):
        raise ValueError(
            f"Axis local positions must have shape ({BVH_NUM_JOINTS}, 3), "
            f"got {local_positions_cm.shape}"
        )
    if local_quaternions_wxyz.shape != (BVH_NUM_JOINTS, 4):
        raise ValueError(
            f"Axis local quaternions must have shape ({BVH_NUM_JOINTS}, 4), "
            f"got {local_quaternions_wxyz.shape}"
        )
    if not np.isfinite(local_positions_cm).all():
        raise ValueError("Axis local positions contain NaN or Inf")

    local_position = local_positions_cm * 0.01
    local_quaternion = _normalize_quaternion_xyzw(
        local_quaternions_wxyz[:, [1, 2, 3, 0]], source="Axis local rotations"
    )
    global_position = np.empty_like(local_position)
    global_quaternion = np.empty_like(local_quaternion)
    for joint_index, parent_index in enumerate(BVH_PARENT_INDICES):
        if parent_index < 0:
            global_position[joint_index] = local_position[joint_index]
            global_quaternion[joint_index] = local_quaternion[joint_index]
        else:
            parent_quaternion = global_quaternion[parent_index]
            global_position[joint_index] = global_position[parent_index] + _quat_rotate_xyzw(
                parent_quaternion, local_position[joint_index]
            )
            global_quaternion[joint_index] = _quat_mul_xyzw(
                parent_quaternion, local_quaternion[joint_index]
            )

    root_quaternion = facing_quaternion_xyzw(facing_direction)
    global_position = _quat_rotate_xyzw(root_quaternion, global_position)
    global_quaternion = _normalize_quaternion_xyzw(
        _quat_mul_xyzw(root_quaternion, global_quaternion),
        source="Axis global rotations",
    )

    position_by_name: dict[str, np.ndarray] = {}
    quaternion_by_name: dict[str, np.ndarray] = {}
    for source_name, target_name in PNS_TO_SOMA.items():
        source_index = BVH_JOINT_NAMES.index(source_name)
        position_by_name[target_name] = global_position[source_index]
        quaternion_by_name[target_name] = global_quaternion[source_index]
    return position_by_name, quaternion_by_name


class HumanToHPrimeMapper:
    """Pure-NumPy reproduction of SOMA's pointwise HumanToRobotScaler."""

    def __init__(self, scaler_config: Mapping, *, model_height: float | None = None) -> None:
        self.config = dict(scaler_config)
        self.scale_mode = str(self.config.get("scale_mode", "pelvis_relative"))
        if self.scale_mode not in {"pelvis_relative", "parent_relative", *_SEGMENT_MODES}:
            raise ValueError(f"Unsupported scaler scale_mode: {self.scale_mode!r}")

        temporal_postprocess = self.config.get("target_postprocess", {}) or {}
        foot_lock = temporal_postprocess.get("foot_lock", {}) or {}
        retarget_version = str(self.config.get("retarget_version", ""))
        if foot_lock.get("enabled", False) or retarget_version in {"v5.303", "v5.304"}:
            raise ValueError(
                "This scaler enables temporal target foot locking, which cannot be reproduced "
                "from one live frame. Use a pointwise scaler/retarget version."
            )

        assumption = float(self.config["human_height_assumption"])
        if assumption <= 0.0:
            raise ValueError("human_height_assumption must be positive")
        if model_height is None:
            model_height = float(self.config.get("model_height_override", 1.70))
        if model_height <= 0.0:
            raise ValueError("model_height must be positive")
        self.model_height = float(model_height)
        ratio = self.model_height / assumption

        self.root_name = str(self.config.get("human_root_name", "Hips"))
        if self.root_name != "Hips":
            raise ValueError(f"Sparse H-prime expects root 'Hips', got {self.root_name!r}")

        raw_joint_scales = self.config.get("joint_scales", {})
        self.joint_scales = {
            name: float(value) * ratio for name, value in raw_joint_scales.items()
        }
        raw_root_scale = self.config.get(
            "root_scale", raw_joint_scales.get(self.root_name, 1.0)
        )
        self.root_scale = float(raw_root_scale) * ratio
        self.joint_scales.setdefault(self.root_name, self.root_scale)

        parents = self.config["joint_parents"]
        self.parents = {name: str(parents.get(name, "")) for name in H_PRIME_LINK_NAMES}
        expected_parents = {
            "Hips": "",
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
        if self.parents != expected_parents:
            raise ValueError(
                "Scaler joint_parents do not match the fixed SOMA 14-link hierarchy"
            )

        offsets = self.config["joint_offsets"]
        self.offset_position: dict[str, np.ndarray] = {}
        self.offset_quaternion: dict[str, np.ndarray] = {}
        for name in H_PRIME_LINK_NAMES:
            if name not in offsets:
                raise ValueError(f"Scaler joint_offsets is missing H-prime link {name!r}")
            position, quaternion = offsets[name]
            position_array = np.asarray(position, dtype=np.float64)
            if position_array.shape != (3,) or not np.isfinite(position_array).all():
                raise ValueError(f"Invalid offset position for {name!r}")
            self.offset_position[name] = position_array
            self.offset_quaternion[name] = _normalize_quaternion_xyzw(
                np.asarray(quaternion, dtype=np.float64), source=f"offset quaternion {name}"
            )

        segment_transforms = self.config.get("joint_segment_transforms", {})
        self.segment_scale = {
            name: float(entry.get("scale", 1.0)) * ratio
            for name, entry in segment_transforms.items()
        }
        self.segment_align = {
            name: _normalize_quaternion_xyzw(
                np.asarray(entry.get("align_quat", [0.0, 0.0, 0.0, 1.0])),
                source=f"segment align quaternion {name}",
            )
            for name, entry in segment_transforms.items()
        }
        self.segment_mode: dict[str, int] = {}
        self.segment_anchor: dict[str, np.ndarray] = {}
        for name, entry in segment_transforms.items():
            mode = str(entry.get("mode", "align_scale"))
            if mode == "align_scale":
                mode_id = 0
            elif mode == "fixed_anchor":
                mode_id = (
                    2
                    if self.scale_mode == "parent_relative_segment_anchor_root_oriented"
                    else 1
                )
            elif mode == "fixed_pelvis_anchor":
                mode_id = 3
            else:
                raise ValueError(f"Unsupported segment mode {mode!r} for {name!r}")
            self.segment_mode[name] = mode_id
            anchor = np.asarray(entry.get("anchor_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
            if anchor.shape != (3,) or not np.isfinite(anchor).all():
                raise ValueError(f"Invalid segment anchor for {name!r}")
            self.segment_anchor[name] = anchor

        pelvis_scale_joints = set(self.config.get("pelvis_relative_scale_joints", []))
        raw_pelvis_scales = self.config.get("pelvis_relative_joint_scales", {})
        pelvis_scale_joints.update(raw_pelvis_scales)
        self.pelvis_scale_joints = pelvis_scale_joints
        self.pelvis_scales = {
            name: float(value) * ratio for name, value in raw_pelvis_scales.items()
        }
        self.pelvis_align = {
            name: _normalize_quaternion_xyzw(
                np.asarray(value), source=f"pelvis align quaternion {name}"
            )
            for name, value in self.config.get(
                "pelvis_relative_joint_align_quats", {}
            ).items()
        }

    @classmethod
    def from_json(
        cls, scaler_config_path: Path | str, *, model_height: float | None = None
    ) -> "HumanToHPrimeMapper":
        path = Path(scaler_config_path)
        try:
            config = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Failed to load scaler config {path}: {error}") from error
        return cls(config, model_height=model_height)

    def _pelvis_mode(self, name: str) -> int:
        if (
            self.scale_mode in _ALIGNED_PELVIS_RELATIVE_SEGMENT_MODES
            and name in self.pelvis_scale_joints
            and name in self.pelvis_scales
            and name in self.pelvis_align
        ):
            return 2
        if (
            self.scale_mode in _PELVIS_RELATIVE_SEGMENT_MODES
            and name in self.pelvis_scale_joints
            and name in self.pelvis_scales
        ):
            return 1
        return 0

    def map_global_pose(
        self,
        position_by_name: Mapping[str, np.ndarray],
        quaternion_xyzw_by_name: Mapping[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map one global SOMA pose to ordered 14-link H-prime targets."""
        missing = [
            name
            for name in H_PRIME_LINK_NAMES
            if name not in position_by_name or name not in quaternion_xyzw_by_name
        ]
        if missing:
            raise ValueError(f"Global SOMA pose is missing H-prime links: {missing}")
        position = {
            name: np.asarray(position_by_name[name], dtype=np.float64)
            for name in H_PRIME_LINK_NAMES
        }
        quaternion = {
            name: _normalize_quaternion_xyzw(
                np.asarray(quaternion_xyzw_by_name[name], dtype=np.float64),
                source=f"global quaternion {name}",
            )
            for name in H_PRIME_LINK_NAMES
        }
        for name, value in position.items():
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid global position for {name!r}")

        scaled_position: dict[str, np.ndarray] = {}
        root_position = position[self.root_name]
        root_scaled_position = root_position * self.root_scale

        if self.scale_mode == "pelvis_relative":
            for name in H_PRIME_LINK_NAMES:
                scale = self.joint_scales.get(name)
                if scale is None:
                    raise ValueError(f"Scaler joint_scales is missing {name!r}")
                scaled_position[name] = (
                    (position[name] - root_position) * scale + root_scaled_position
                )
        elif self.scale_mode == "parent_relative":
            for name in H_PRIME_LINK_NAMES:
                scale = self.joint_scales.get(name)
                if scale is None:
                    raise ValueError(f"Scaler joint_scales is missing {name!r}")
                parent = self.parents[name]
                if not parent:
                    scaled_position[name] = position[name] * scale
                else:
                    scaled_position[name] = scaled_position[parent] + (
                        position[name] - position[parent]
                    ) * scale
        else:
            for name in H_PRIME_LINK_NAMES:
                parent = self.parents[name]
                if not parent:
                    scaled_position[name] = position[name] * self.root_scale
                    continue

                pelvis_mode = self._pelvis_mode(name)
                if pelvis_mode:
                    delta = (position[name] - root_position) * self.pelvis_scales[name]
                    if pelvis_mode == 2:
                        delta = _quat_rotate_xyzw(self.pelvis_align[name], delta)
                    scaled_position[name] = root_scaled_position + delta
                    continue

                segment_mode = self.segment_mode.get(name, 0)
                if segment_mode == 1:
                    scaled_position[name] = scaled_position[parent] + _quat_rotate_xyzw(
                        quaternion[parent], self.segment_anchor[name]
                    )
                elif segment_mode == 2:
                    scaled_position[name] = scaled_position[parent] + _quat_rotate_xyzw(
                        quaternion[self.root_name], self.segment_anchor[name]
                    )
                elif segment_mode == 3:
                    scaled_position[name] = root_scaled_position + _quat_rotate_xyzw(
                        quaternion[self.root_name], self.segment_anchor[name]
                    )
                else:
                    segment_scale = self.segment_scale.get(name, 1.0)
                    delta_world = position[name] - position[parent]
                    delta_local = _quat_rotate_xyzw(
                        _quat_inverse_xyzw(quaternion[parent]), delta_world
                    )
                    aligned_local = _quat_rotate_xyzw(
                        self.segment_align.get(name, np.array([0.0, 0.0, 0.0, 1.0])),
                        delta_local * segment_scale,
                    )
                    scaled_position[name] = scaled_position[parent] + _quat_rotate_xyzw(
                        quaternion[parent], aligned_local
                    )

        output_position = np.empty((len(H_PRIME_LINK_NAMES), 3), dtype=np.float32)
        output_quaternion = np.empty((len(H_PRIME_LINK_NAMES), 4), dtype=np.float32)
        for index, name in enumerate(H_PRIME_LINK_NAMES):
            target_quaternion = _normalize_quaternion_xyzw(
                _quat_mul_xyzw(quaternion[name], self.offset_quaternion[name]),
                source=f"H-prime quaternion {name}",
            )
            target_position = scaled_position[name] + _quat_rotate_xyzw(
                target_quaternion, self.offset_position[name]
            )
            output_position[index] = target_position
            output_quaternion[index] = target_quaternion
        return output_position, output_quaternion

    def map_axis_frame(
        self,
        local_positions_cm: np.ndarray,
        local_quaternions_wxyz: np.ndarray,
        *,
        facing_direction: str = "Mujoco",
    ) -> tuple[np.ndarray, np.ndarray]:
        position, quaternion = axis_local_to_soma_global(
            local_positions_cm,
            local_quaternions_wxyz,
            facing_direction=facing_direction,
        )
        return self.map_global_pose(position, quaternion)


def select_h_prime_vr5(
    position_14: np.ndarray, quaternion_xyzw_14: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Select the sparse VR-5 targets and convert xyzw rotations to wire wxyz."""
    position_14 = np.asarray(position_14, dtype=np.float32)
    quaternion_xyzw_14 = np.asarray(quaternion_xyzw_14, dtype=np.float32)
    if position_14.shape != (14, 3) or quaternion_xyzw_14.shape != (14, 4):
        raise ValueError(
            "H-prime frame must have position [14,3] and quaternion [14,4], got "
            f"{position_14.shape} and {quaternion_xyzw_14.shape}"
        )
    indices = [H_PRIME_LINK_NAMES.index(name) for name in HUMAN_SCALED_VR5_LINK_NAMES]
    position = position_14[indices]
    quaternion_xyzw = _normalize_quaternion_xyzw(
        quaternion_xyzw_14[indices], source="H-prime VR-5 rotations"
    ).astype(np.float32)
    return position, quaternion_xyzw[:, [3, 0, 1, 2]]


def pack_sparse_v5_window(
    position_window: np.ndarray,
    quaternion_wxyz_window: np.ndarray,
    frame_indices: np.ndarray,
    *,
    topic: str,
    timing: dict | None = None,
    left_trigger: float | None = None,
    right_trigger: float | None = None,
    left_hand_revo2: np.ndarray | None = None,
    right_hand_revo2: np.ndarray | None = None,
) -> bytes:
    """Validate and pack one complete Sparse Human protocol-v5 window.

    Revo2 controls are optional side-channel fields.  They are ignored by the
    sparse-policy receiver and consumed directly by ``run_revo2_bridge.py``.
    Omitting them preserves the original three-field v5 packet exactly.
    """
    position = np.asarray(position_window, dtype=np.float32)
    quaternion = np.asarray(quaternion_wxyz_window, dtype=np.float32)
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    expected_position_shape = (SPARSE_WINDOW_FRAMES, 5, 3)
    expected_quaternion_shape = (SPARSE_WINDOW_FRAMES, 5, 4)
    if position.shape != expected_position_shape:
        raise ValueError(
            f"Sparse position window must have shape {expected_position_shape}, got {position.shape}"
        )
    if quaternion.shape != expected_quaternion_shape:
        raise ValueError(
            "Sparse quaternion window must have shape "
            f"{expected_quaternion_shape}, got {quaternion.shape}"
        )
    if frame_indices.shape != (SPARSE_WINDOW_FRAMES,):
        raise ValueError(
            f"Sparse frame indices must have shape ({SPARSE_WINDOW_FRAMES},), "
            f"got {frame_indices.shape}"
        )
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError("Sparse v5 window contains NaN or Inf")
    quaternion_norm = np.linalg.norm(quaternion, axis=-1)
    if np.any(quaternion_norm < 1e-6):
        raise ValueError("Sparse v5 window contains a zero quaternion")
    quaternion = quaternion / quaternion_norm[..., None]
    if np.any(np.diff(frame_indices) != 1):
        raise ValueError(f"Sparse frame indices must be consecutive, got {frame_indices.tolist()}")

    if (left_trigger is None) != (right_trigger is None):
        raise ValueError("left_trigger and right_trigger must be provided together")
    if (left_hand_revo2 is None) != (right_hand_revo2 is None):
        raise ValueError("left_hand_revo2 and right_hand_revo2 must be provided together")

    message = {
        "sparse_position": np.ascontiguousarray(position, dtype=np.float32),
        "sparse_orientation": np.ascontiguousarray(quaternion, dtype=np.float32),
        "frame_index": np.ascontiguousarray(frame_indices, dtype=np.int64),
    }
    if timing is not None:
        message.update(validate_sparse_timing(timing))
    if left_trigger is not None and right_trigger is not None:
        triggers = np.asarray([left_trigger, right_trigger], dtype=np.float32)
        if not np.isfinite(triggers).all() or np.any((triggers < 0.0) | (triggers > 1.0)):
            raise ValueError(f"Revo2 triggers must be finite and in [0, 1], got {triggers.tolist()}")
        message["left_trigger"] = np.ascontiguousarray(triggers[:1])
        message["right_trigger"] = np.ascontiguousarray(triggers[1:])

    if left_hand_revo2 is not None and right_hand_revo2 is not None:
        left_hand = np.asarray(left_hand_revo2, dtype=np.float32)
        right_hand = np.asarray(right_hand_revo2, dtype=np.float32)
        expected_hand_shape = (SPARSE_WINDOW_FRAMES, 6)
        if left_hand.shape != expected_hand_shape or right_hand.shape != expected_hand_shape:
            raise ValueError(
                "Revo2 full-hand windows must both have shape "
                f"{expected_hand_shape}, got {left_hand.shape} and {right_hand.shape}"
            )
        if (
            not np.isfinite(left_hand).all()
            or not np.isfinite(right_hand).all()
            or np.any((left_hand < 0.0) | (left_hand > 1.0))
            or np.any((right_hand < 0.0) | (right_hand > 1.0))
        ):
            raise ValueError("Revo2 full-hand values must be finite and in [0, 1]")
        message["left_hand_revo2"] = np.ascontiguousarray(left_hand)
        message["right_hand_revo2"] = np.ascontiguousarray(right_hand)

    return pack_pose_message(
        message,
        topic=topic,
        version=5,
    )


class SparseV5WindowPublisher:
    """Shared ZMQ publisher used by both offline replay and live streaming."""

    def __init__(self, *, port: int, topic: str = "pose", settle_seconds: float = 0.5,
                 socket=None, bind_ip: str = "*") -> None:
        self.topic = topic
        # Optional socket-like sender is owned by the live stream coordinator.
        self.context = None
        self.socket = socket
        if socket is None:
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.PUB)
            self.socket.bind(f"tcp://{bind_ip}:{port}")
        if settle_seconds > 0.0:
            import time

            time.sleep(settle_seconds)

    def send(
        self,
        position_window: np.ndarray,
        quaternion_wxyz_window: np.ndarray,
        frame_indices: np.ndarray,
        *,
        timing: dict | None = None,
        left_trigger: float | None = None,
        right_trigger: float | None = None,
        left_hand_revo2: np.ndarray | None = None,
        right_hand_revo2: np.ndarray | None = None,
    ) -> None:
        self.socket.send(
            pack_sparse_v5_window(
                position_window,
                quaternion_wxyz_window,
                frame_indices,
                topic=self.topic,
                timing=timing,
                left_trigger=left_trigger,
                right_trigger=right_trigger,
                left_hand_revo2=left_hand_revo2,
                right_hand_revo2=right_hand_revo2,
            )
        )

    def close(self) -> None:
        if self.context is not None:
            self.socket.close(linger=0)
            self.context.term()


class SparseCausalWindow:
    """Five-frame causal H-prime window used by live mocap frontends."""

    def __init__(self) -> None:
        self.position: deque[np.ndarray] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self.quaternion_wxyz: deque[np.ndarray] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self.frame_index: deque[int] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self.clock = SparseSampleClock()
        self.sample_ids: deque[int] = deque(maxlen=SPARSE_WINDOW_FRAMES)
        self.sample_times: deque[float] = deque(maxlen=SPARSE_WINDOW_FRAMES)

    def append(
        self, position_vr5: np.ndarray, quaternion_wxyz_vr5: np.ndarray, frame_index: int,
        *, source_sequence=None, sample_time: float | None = None
    ) -> None:
        position = np.asarray(position_vr5, dtype=np.float32)
        quaternion = np.asarray(quaternion_wxyz_vr5, dtype=np.float32)
        if position.shape != (5, 3) or quaternion.shape != (5, 4):
            raise ValueError(
                "Sparse causal frame must have position [5,3] and quaternion [5,4], got "
                f"{position.shape} and {quaternion.shape}"
            )
        if self.frame_index and frame_index != self.frame_index[-1] + 1:
            raise ValueError(
                f"Live sparse frame index must be consecutive: previous={self.frame_index[-1]}, "
                f"new={frame_index}"
            )
        if (source_sequence is not None and self.clock.source_sequence is not None
                and source_sequence < self.clock.source_sequence):
            self.clear()
        sample_id, stamp = self.clock.observe(source_sequence, sample_time)
        self.sample_ids.append(sample_id)
        self.sample_times.append(stamp)
        self.position.append(position.copy())
        self.quaternion_wxyz.append(quaternion.copy())
        self.frame_index.append(int(frame_index))

    @property
    def ready(self) -> bool:
        return len(self.frame_index) == SPARSE_WINDOW_FRAMES

    def clear(self) -> None:
        """Discard buffered frames after a source discontinuity."""
        self.position.clear()
        self.quaternion_wxyz.clear()
        self.frame_index.clear()
        self.sample_ids.clear()
        self.sample_times.clear()
        self.clock.reset()

    def timing(self) -> dict:
        return self.clock.fields(self.sample_ids, self.sample_times)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.ready:
            raise RuntimeError(
                f"Sparse causal window has {len(self.frame_index)}/{SPARSE_WINDOW_FRAMES} frames"
            )
        return (
            np.stack(self.position).astype(np.float32, copy=False),
            np.stack(self.quaternion_wxyz).astype(np.float32, copy=False),
            np.asarray(self.frame_index, dtype=np.int64),
        )


class SparseReplayCausalStream:
    """Replay as a live source, including intentional first/last-pose holds.

    Used only with replay --sparse-timing-mode buffered. Legacy replay keeps its
    precomputed future windows; this path acquires one current pose per tick.
    """

    def __init__(self) -> None:
        self.window = SparseCausalWindow()
        self.last_wire = -1
        self.last_state = None

    def send(self, publisher, position, quaternion, playhead, wire_frame, state, now) -> bool:
        if (wire_frame <= self.last_wire or
                (state == "PLAYING" and self.last_state != "PLAYING")):
            self.window.clear()
        self.last_wire, self.last_state = wire_frame, state
        self.window.append(position[playhead], quaternion[playhead], wire_frame,
                           sample_time=now)
        if not self.window.ready:
            return False
        publisher.send(*self.window.arrays(), timing=self.window.timing())
        return True
