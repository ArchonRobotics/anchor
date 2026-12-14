# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Local mocap skeleton calibration for Sparse Human v6 teleoperation.

PNS/Axis source profiles are reduced to one named SOMA rest-pose
boundary before the shared scaler solve.  The module does not depend on the
SOMA repository or its Warp/Newton runtime.  The final offset translation solve
reuses :class:`HumanToHPrimeMapper`, so calibration and live inference share
the same pointwise scaler implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from deploy.utils.teleop.constants import (
    BVH_JOINT_NAMES,
    BVH_NUM_JOINTS,
    BVH_PARENT_INDICES,
)
from deploy.utils.teleop.sparse_human import (
    H_PRIME_LINK_NAMES,
    PNS_TO_SOMA,
    HumanToHPrimeMapper,
    _normalize_quaternion_xyzw,
    _quat_inverse_xyzw,
    _quat_mul_xyzw,
    _quat_rotate_xyzw,
    axis_local_to_soma_global,
    facing_quaternion_xyzw,
)

V6_SCALE_MODE = "parent_relative_segment_anchor_leg_pelvis_relative"
MODEL_HEIGHT_M = 1.70
PNS_ROOT_GROUND_OFFSET_M = 0.078
PNS_ROOT_HEIGHT_REFERENCE = "foot_minus_fixed_78mm_v1"
PICO_ROOT_HEIGHT_REFERENCE = "foot_toe_min_v1"
PICO_ROOT_GROUND_JOINTS = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
_FIXED_ANCHOR_JOINTS = {"LeftArm", "RightArm"}
_PELVIS_RELATIVE_LEG_JOINTS = {
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "RightLeg",
    "RightShin",
    "RightFoot",
}

# Axis/PNS exports encode these rest-bone axes consistently.  MocapApi local
# positions contain the same bone lengths but can include millimetre-scale
# pose-dependent translation components.  Reapplying canonical directions is
# the local equivalent of taking BVH HIERARCHY/OFFSET geometry before zeroing
# rotations in bvh_tpose.py.
_PNS_CANONICAL_OFFSET_DIRECTIONS = {
    "RightUpLeg": [-1.0, 0.0, 0.0],
    "RightLeg": [0.0, -1.0, 0.0],
    "RightFoot": [0.0, -1.0, 0.0],
    "LeftUpLeg": [1.0, 0.0, 0.0],
    "LeftLeg": [0.0, -1.0, 0.0],
    "LeftFoot": [0.0, -1.0, 0.0],
    "Spine": [0.0, 1.0, 0.0],
    "Spine1": [0.0, 1.0, 0.0],
    "Spine2": [0.0, 1.0, 0.0],
    "RightShoulder": [-2.88, 13.246, 0.0],
    "RightArm": [-1.0, 0.0, 0.0],
    "RightForeArm": [-1.0, 0.0, 0.0],
    "RightHand": [-1.0, 0.0, 0.0],
    "LeftShoulder": [2.88, 13.246, 0.0],
    "LeftArm": [1.0, 0.0, 0.0],
    "LeftForeArm": [1.0, 0.0, 0.0],
    "LeftHand": [1.0, 0.0, 0.0],
}

H_PRIME_PARENTS = {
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

H_PRIME_TO_G1_LINK = {
    "Hips": "pelvis",
    "Chest": "torso_link",
    "LeftArm": "left_shoulder_roll_link",
    "LeftForeArm": "left_elbow_link",
    "LeftHand": "left_wrist_yaw_link",
    "RightArm": "right_shoulder_roll_link",
    "RightForeArm": "right_elbow_link",
    "RightHand": "right_wrist_yaw_link",
    "LeftLeg": "left_hip_roll_link",
    "LeftShin": "left_knee_link",
    "LeftFoot": "left_ankle_roll_link",
    "RightLeg": "right_hip_roll_link",
    "RightShin": "right_knee_link",
    "RightFoot": "right_ankle_roll_link",
}

# Exact relevant subset of soma-retargeter/tools/configs/g1_tpose.json.
G1_TPOSE = {
    "pelvis": ([0.0, 0.0, 0.7929999828338623], [0.0, 0.0, 0.0, 1.0]),
    "torso_link": ([-0.003963499795645475, 0.0, 0.8370000123977661], [0.0, 0.0, 0.0, 1.0]),
    "left_shoulder_roll_link": ([3.7434892874443904e-07, 0.14056044816970825, 1.0819612741470337], [0.7071276903152466, -4.831248224945739e-05, -8.716325828572735e-05, 0.7070862650871277]),
    "left_elbow_link": ([0.015818962827324867, 0.324275404214859, 1.088210940361023], [0.5000766515731812, 0.49995163083076477, 0.4999534487724304, 0.500019907951355]),
    "left_wrist_yaw_link": ([0.00585465831682086, 0.5082777738571167, 1.0901103019714355], [0.5000770092010498, 0.4999519884586334, 0.4999538064002991, 0.5000202655792236]),
    "right_shoulder_roll_link": ([3.7434165278682485e-07, -0.14055044949054718, 1.0819612741470337], [-0.7071276903152466, -4.831248224945739e-05, 8.716325828572735e-05, 0.7070862650871277]),
    "right_elbow_link": ([0.015818962827324867, -0.32426539063453674, 1.088210940361023], [-0.5000766515731812, 0.49995163083076477, -0.4999534487724304, 0.500019907951355]),
    "right_wrist_yaw_link": ([0.00585465831682086, -0.5082677602767944, 1.0901103019714355], [-0.5000770092010498, 0.4999519884586334, -0.4999538064002991, 0.5000202655792236]),
    "left_hip_roll_link": ([0.0, 0.11645200103521347, 0.6598349809646606], [0.0, -0.08733857423067093, 0.0, 0.9961787462234497]),
    "left_knee_link": ([-2.3655593395233154e-06, 0.11860090494155884, 0.35370391607284546], [0.0, -1.383160252999005e-09, 0.0, 1.0000003576278687]),
    "left_ankle_roll_link": ([-2.3646807676414028e-06, 0.11850646138191223, 0.036135148257017136], [0.0, -1.3831609191328198e-09, 0.0, 1.0000008344650269]),
    "right_hip_roll_link": ([0.0, -0.11645200103521347, 0.6598349809646606], [0.0, -0.08733857423067093, 0.0, 0.9961787462234497]),
    "right_knee_link": ([-2.3655593395233154e-06, -0.11860090494155884, 0.35370391607284546], [0.0, -1.383160252999005e-09, 0.0, 1.0000003576278687]),
    "right_ankle_roll_link": ([-2.3646807676414028e-06, -0.11850646138191223, 0.036135148257017136], [0.0, -1.3831609191328198e-09, 0.0, 1.0000008344650269]),
}


@dataclass(frozen=True)
class PnsSkeletonProfile:
    """Static PNS skeleton offsets in the Axis/BVH source coordinate frame."""

    local_offsets_cm: np.ndarray
    source: str
    ground_source: str
    end_site_offsets_cm: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    sample_count: int = 1
    max_nonroot_std_cm: float = 0.0

    def __post_init__(self) -> None:
        offsets = np.asarray(self.local_offsets_cm, dtype=np.float64)
        if offsets.shape != (BVH_NUM_JOINTS, 3):
            raise ValueError(
                f"PNS local offsets must have shape ({BVH_NUM_JOINTS}, 3), got {offsets.shape}"
            )
        if not np.isfinite(offsets).all():
            raise ValueError("PNS local offsets contain NaN or Inf")
        object.__setattr__(self, "local_offsets_cm", offsets)

    @property
    def fingerprint(self) -> str:
        # Root translation is deliberately excluded: BVH T-pose grounding and
        # live Axis capture reconstruct it differently, while the calibrated
        # body proportions live in the non-root local offsets.
        payload = {
            "joint_names": BVH_JOINT_NAMES,
            "parent_indices": BVH_PARENT_INDICES,
            "nonroot_bone_lengths_cm": np.round(
                np.linalg.norm(self.local_offsets_cm[1:], axis=1), 1
            ).tolist(),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def _source_parent_names() -> dict[str, str]:
    return {
        name: "" if parent < 0 else BVH_JOINT_NAMES[parent]
        for name, parent in zip(BVH_JOINT_NAMES, BVH_PARENT_INDICES)
    }


def _rest_world_positions(local_offsets_cm: np.ndarray) -> np.ndarray:
    world = np.zeros_like(local_offsets_cm, dtype=np.float64)
    for index, parent in enumerate(BVH_PARENT_INDICES):
        if parent < 0:
            world[index] = local_offsets_cm[index]
        else:
            world[index] = world[parent] + local_offsets_cm[index]
    return world


def _ground_root_offset(
    local_offsets_cm: np.ndarray,
    end_sites: Sequence[tuple[str, Sequence[float]]] = (),
) -> tuple[np.ndarray, str]:
    """Match bvh_tpose.py's auto-up-axis and lowest-point grounding."""
    offsets = np.asarray(local_offsets_cm, dtype=np.float64).copy()
    offsets[0] = 0.0
    world = _rest_world_positions(offsets)
    preferred_index = next(
        (
            i
            for i, name in enumerate(BVH_JOINT_NAMES)
            if i != 0 and any(token in name.lower() for token in ("spine", "chest", "neck", "head"))
        ),
        None,
    )
    if preferred_index is not None:
        vector = world[preferred_index]
        up_axis = int(np.argmax(np.abs(vector)))
        up_sign = 1.0 if vector[up_axis] >= 0.0 else -1.0
    else:
        extents = np.ptp(world, axis=0)
        up_axis = int(np.argmax(extents))
        up_sign = 1.0

    signed_values = list(up_sign * world[:, up_axis])
    name_to_index = {name: i for i, name in enumerate(BVH_JOINT_NAMES)}
    for parent_name, local_offset in end_sites:
        if parent_name not in name_to_index:
            continue
        endpoint = world[name_to_index[parent_name]] + np.asarray(local_offset, dtype=np.float64)
        signed_values.append(float(up_sign * endpoint[up_axis]))
    root_height = max(0.0, -min(signed_values)) if signed_values else 0.0
    offsets[0, up_axis] = up_sign * root_height
    axis_name = "XYZ"[up_axis]
    source = f"lowest_joint_or_end_site_{axis_name}{'+' if up_sign > 0 else '-'}"
    return offsets, source


def parse_pns_bvh_skeleton(path: Path | str) -> PnsSkeletonProfile:
    """Read PNS joint OFFSETs/parents/End Sites and synthesize a grounded rest pose."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"BVH not found: {path}")

    offsets: dict[str, np.ndarray] = {}
    parents: dict[str, str] = {}
    order: list[str] = []
    end_sites: list[tuple[str, tuple[float, float, float]]] = []
    stack: list[str | None] = []
    pending: tuple[str, str] | None = None

    for raw in path.read_text(errors="strict").splitlines():
        line = raw.strip()
        if line == "MOTION":
            break
        if line.startswith("ROOT ") or line.startswith("JOINT "):
            pending = ("joint", line.split()[1])
            continue
        if line == "End Site":
            parent = next((name for name in reversed(stack) if name is not None), "")
            pending = ("end", parent)
            continue
        if line == "{":
            if pending is None:
                continue
            kind, name = pending
            if kind == "joint":
                parent = next((value for value in reversed(stack) if value is not None), "")
                parents[name] = parent
                order.append(name)
                stack.append(name)
            else:
                stack.append(None)
            pending = None
            continue
        if line == "}":
            if stack:
                stack.pop()
            continue
        if line.startswith("OFFSET ") and stack:
            values = tuple(float(value) for value in line.split()[1:4])
            if stack[-1] is None:
                parent = next((name for name in reversed(stack[:-1]) if name is not None), "")
                if parent:
                    end_sites.append((parent, values))
            else:
                offsets[stack[-1]] = np.asarray(values, dtype=np.float64)

    missing = [name for name in BVH_JOINT_NAMES if name not in offsets]
    extra = [name for name in order if name not in BVH_JOINT_NAMES]
    if missing or extra or len(order) != BVH_NUM_JOINTS:
        raise ValueError(
            "BVH is not the expected Axis/PNS 59-joint skeleton: "
            f"missing={missing}, extra={extra}, joint_count={len(order)}"
        )
    expected_parents = _source_parent_names()
    mismatches = {
        name: (parents.get(name, ""), expected_parents[name])
        for name in BVH_JOINT_NAMES
        if parents.get(name, "") != expected_parents[name]
    }
    if mismatches:
        raise ValueError(f"PNS BVH hierarchy mismatch: {mismatches}")

    local = np.stack([offsets[name] for name in BVH_JOINT_NAMES])
    local, ground_source = _ground_root_offset(local, end_sites)
    return PnsSkeletonProfile(
        local_offsets_cm=local,
        source=str(path.resolve()),
        ground_source=ground_source,
        end_site_offsets_cm=tuple(end_sites),
    )


def profile_from_axis_samples(
    local_position_frames_cm: np.ndarray,
    *,
    joint_names: Sequence[str],
    source: str = "AxisStudio/MocapApi",
    max_allowed_nonroot_std_cm: float = 0.5,
) -> PnsSkeletonProfile:
    """Build a static profile from arbitrary-pose MocapApi frames.

    Non-root local positions are calibrated bone offsets and therefore do not
    require the operator to hold a physical T-pose.  Root translation is live
    global motion and is deliberately discarded before grounding.
    """
    frames = np.asarray(local_position_frames_cm, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[1:] != (BVH_NUM_JOINTS, 3):
        raise ValueError(
            f"Axis samples must have shape [N,{BVH_NUM_JOINTS},3], got {frames.shape}"
        )
    if len(frames) < 5 or not np.isfinite(frames).all():
        raise ValueError("Axis calibration needs at least 5 finite skeleton frames")
    if tuple(joint_names) != tuple(BVH_JOINT_NAMES):
        raise ValueError(
            "Axis joint order does not match the expected PNS 59-joint order; "
            f"received={list(joint_names)}"
        )
    nonroot_std = np.std(frames[:, 1:, :], axis=0)
    max_std = float(np.max(nonroot_std))
    if max_std > max_allowed_nonroot_std_cm:
        raise ValueError(
            "Axis non-root local positions are not static enough for calibration: "
            f"max_std={max_std:.4f} cm > {max_allowed_nonroot_std_cm:.4f} cm"
        )
    offsets = np.median(frames, axis=0)
    for joint_name, direction in _PNS_CANONICAL_OFFSET_DIRECTIONS.items():
        index = BVH_JOINT_NAMES.index(joint_name)
        length = float(np.linalg.norm(offsets[index]))
        direction_array = np.asarray(direction, dtype=np.float64)
        direction_array /= np.linalg.norm(direction_array)
        offsets[index] = direction_array * length
    offsets, ground_source = _ground_root_offset(offsets)
    return PnsSkeletonProfile(
        local_offsets_cm=offsets,
        source=source,
        ground_source=f"{ground_source}_canonical_pns_directions_without_end_sites",
        sample_count=len(frames),
        max_nonroot_std_cm=max_std,
    )


def _quat_from_to_xyzw(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    # Copy because callers reuse the unnormalized segment vectors for the
    # residual diagnostic after this function returns.
    source = np.array(source, dtype=np.float64, copy=True)
    target = np.array(target, dtype=np.float64, copy=True)
    source /= np.linalg.norm(source)
    target /= np.linalg.norm(target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot < -1.0 + 1e-8:
        basis = np.eye(3)[int(np.argmin(np.abs(source)))]
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float64)
    quaternion = np.concatenate((np.cross(source, target), [1.0 + dot]))
    return _normalize_quaternion_xyzw(quaternion, source="segment align quaternion")


def _g1_position(name: str) -> np.ndarray:
    return np.asarray(G1_TPOSE[H_PRIME_TO_G1_LINK[name]][0], dtype=np.float64)


def _g1_quaternion(name: str) -> np.ndarray:
    return _normalize_quaternion_xyzw(
        np.asarray(G1_TPOSE[H_PRIME_TO_G1_LINK[name]][1], dtype=np.float64),
        source=f"G1 T-pose quaternion {name}",
    )


def _pns_skipped_source_chain(joint_name: str, parent_name: str) -> list[str]:
    source_for_target = {target: source for source, target in PNS_TO_SOMA.items()}
    source_joint = source_for_target[joint_name]
    source_parent = source_for_target[parent_name]
    parents = _source_parent_names()
    skipped: list[str] = []
    current = parents[source_joint]
    while current:
        if current == source_parent:
            return skipped
        skipped.append(current)
        current = parents[current]
    return []


def _generate_v6_scaler_from_soma_rest(
    human_position: Mapping[str, np.ndarray],
    human_quaternion: Mapping[str, np.ndarray],
    *,
    rest_root_quaternion_xyzw: np.ndarray,
    skipped_source_chain: Callable[[str, str], list[str]],
    source_skeleton_metadata: Mapping,
    source_label: str,
    root_ground_offset_m: float = 0.0,
    root_ground_joint_names: Sequence[str] = ("LeftFoot", "RightFoot"),
) -> dict:
    """Generate a SOMA-compatible pointwise v6 scaler from one rest pose."""
    missing = [
        name
        for name in H_PRIME_LINK_NAMES
        if name not in human_position or name not in human_quaternion
    ]
    if missing:
        raise ValueError(f"{source_label} SOMA rest pose is missing H-prime links: {missing}")
    rest_root_inverse = _quat_inverse_xyzw(
        _normalize_quaternion_xyzw(
            rest_root_quaternion_xyzw, source=f"{source_label} rest root quaternion"
        )
    )

    root_position = human_position["Hips"]
    # The source adapter chooses its reference explicitly: PNS fixed offset;
    # ChingMu/Pico actual Foot/Toe geometry.
    if not root_ground_joint_names or any(name not in human_position for name in root_ground_joint_names):
        raise ValueError(f"{source_label} rest pose is missing root ground-reference joints")
    ground_heights = [float(human_position[name][2]) for name in root_ground_joint_names]
    if not np.isfinite(ground_heights).all():
        raise ValueError(f"{source_label} root ground-reference heights must be finite")
    foot_z = min(ground_heights)
    if not np.isfinite(root_ground_offset_m) or root_ground_offset_m < 0.0:
        raise ValueError("Root ground offset must be finite and non-negative")
    user_root_height = float(root_position[2]) - foot_z + root_ground_offset_m
    if user_root_height <= 1e-4:
        raise ValueError(
            f"Invalid {source_label} rest-pose root height after source conversion: "
            f"{user_root_height:.6f} m"
        )
    root_scale = float(_g1_position("Hips")[2] / user_root_height)

    joint_scales = {name: 1.0 for name in H_PRIME_LINK_NAMES}
    joint_scales["Hips"] = root_scale
    segment_transforms: dict[str, dict] = {}
    for name in H_PRIME_LINK_NAMES:
        parent = H_PRIME_PARENTS[name]
        if not parent:
            continue
        skipped = skipped_source_chain(name, parent)
        if name in _FIXED_ANCHOR_JOINTS and skipped:
            g1_delta = _g1_position(name) - _g1_position(parent)
            anchor = _quat_rotate_xyzw(
                _quat_inverse_xyzw(human_quaternion[parent]), g1_delta
            )
            joint_scales[name] = 0.85  # SOMA fallback; fixed-anchor mode ignores it.
            segment_transforms[name] = {
                "parent": parent,
                "mode": "fixed_anchor",
                "anchor_offset": anchor.tolist(),
                "anchor_source": "g1_tpose_parent_local",
                "skipped_source_chain": skipped,
                "fit_residual_m": 0.0,
            }
            continue

        human_delta_world = human_position[name] - human_position[parent]
        g1_delta_world = _g1_position(name) - _g1_position(parent)
        parent_inverse = _quat_inverse_xyzw(human_quaternion[parent])
        human_delta_local = _quat_rotate_xyzw(parent_inverse, human_delta_world)
        g1_delta_local = _quat_rotate_xyzw(parent_inverse, g1_delta_world)
        human_length = float(np.linalg.norm(human_delta_local))
        g1_length = float(np.linalg.norm(g1_delta_local))
        if human_length <= 1e-4 or g1_length <= 1e-4:
            raise ValueError(
                f"Cannot calibrate zero-length v6 segment {parent}->{name}: "
                f"human={human_length:.6f} m, g1={g1_length:.6f} m"
            )
        scale = g1_length / human_length
        align = _quat_from_to_xyzw(human_delta_local, g1_delta_local)
        fitted = _quat_rotate_xyzw(align, human_delta_local * scale)
        joint_scales[name] = float(scale)
        segment_transforms[name] = {
            "parent": parent,
            "mode": "align_scale",
            "scale": float(scale),
            "align_quat": align.tolist(),
            "fit_residual_m": float(np.linalg.norm(fitted - g1_delta_local)),
        }

    pelvis_scales: dict[str, float] = {}
    for name in sorted(_PELVIS_RELATIVE_LEG_JOINTS):
        human_delta = human_position[name] - root_position
        g1_delta = _g1_position(name) - _g1_position("Hips")
        human_length = float(np.linalg.norm(human_delta))
        if human_length <= 1e-4:
            raise ValueError(f"Cannot calibrate pelvis-relative scale for {name}")
        pelvis_scales[name] = float(np.linalg.norm(g1_delta) / human_length)

    zero_offsets: dict[str, list[list[float]]] = {}
    for name in H_PRIME_LINK_NAMES:
        offset_quaternion = _normalize_quaternion_xyzw(
            _quat_mul_xyzw(rest_root_inverse, _g1_quaternion(name)),
            source=f"calibrated offset quaternion {name}",
        )
        zero_offsets[name] = [[0.0, 0.0, 0.0], offset_quaternion.tolist()]

    base_config = {
        "config_version": "v6",
        "config_variant": "parent_relative_segment_anchor_leg_pelvis_relative",
        "retarget_version": "v6",
        "scale_mode": V6_SCALE_MODE,
        "robot_type": "unitree_g1",
        "human_root_name": "Hips",
        "human_height_assumption": MODEL_HEIGHT_M,
        "joint_scales": joint_scales,
        "joint_parents": H_PRIME_PARENTS,
        "joint_offsets": zero_offsets,
        "root_scale": root_scale,
        "joint_segment_transforms": segment_transforms,
        "pelvis_relative_scale_joints": sorted(_PELVIS_RELATIVE_LEG_JOINTS),
        "pelvis_relative_joint_scales": pelvis_scales,
    }

    # Reproduce generate_scaler_config.py::calibrate_v4_offset_translations
    # using the exact inference-side mapper already used by the live sender.
    mapper = HumanToHPrimeMapper(base_config)
    base_position, base_quaternion = mapper.map_global_pose(
        human_position, human_quaternion
    )
    root_index = H_PRIME_LINK_NAMES.index("Hips")
    robot_to_human_root = base_position[root_index].astype(np.float64) - _g1_position("Hips")
    calibrated_offsets: dict[str, list[list[float]]] = {}
    diagnostics: dict[str, dict] = {}
    for index, name in enumerate(H_PRIME_LINK_NAMES):
        desired = _g1_position(name) + robot_to_human_root
        desired_world_offset = desired - base_position[index].astype(np.float64)
        local_offset = _quat_rotate_xyzw(
            _quat_inverse_xyzw(base_quaternion[index].astype(np.float64)),
            desired_world_offset,
        )
        offset_norm = float(np.linalg.norm(local_offset))
        if offset_norm <= 0.05:
            status = "calibrated"
        elif offset_norm <= 0.08:
            status = "large_offset_calibrated"
        else:
            status = "very_large_offset_calibrated"
        calibrated_offsets[name] = [
            local_offset.tolist(),
            zero_offsets[name][1],
        ]
        diagnostics[name] = {
            "base_residual_m": float(np.linalg.norm(desired_world_offset)),
            "written_offset_norm_m": offset_norm,
            "status": status,
        }

    config = dict(base_config)
    config["joint_offsets"] = calibrated_offsets
    config["offset_t_diagnostics"] = diagnostics
    config["source_skeleton"] = dict(source_skeleton_metadata)
    return config


def generate_v6_scaler_config(
    profile: PnsSkeletonProfile,
    *,
    facing_direction: str = "Maya",
) -> dict:
    """Generate Axis/PNS v6 using a fixed 7.8 cm reference below Foot.

    BVH, recorded packets and live calibration share this rule. BVH End Sites
    do not override the fixed deployment reference.
    """
    identity_wxyz = np.zeros((BVH_NUM_JOINTS, 4), dtype=np.float64)
    identity_wxyz[:, 0] = 1.0
    human_position, human_quaternion = axis_local_to_soma_global(
        profile.local_offsets_cm,
        identity_wxyz,
        facing_direction=facing_direction,
    )
    metadata = {
        "schema": "axis_pns_59_v1",
        "fingerprint_sha256": profile.fingerprint,
        "source": profile.source,
        "sample_count": profile.sample_count,
        "max_nonroot_std_cm": profile.max_nonroot_std_cm,
        "ground_source": profile.ground_source,
        "facing_direction": facing_direction,
        "root_height_reference": PNS_ROOT_HEIGHT_REFERENCE,
        "root_ground_offset_m": PNS_ROOT_GROUND_OFFSET_M,
        "root_to_foot_height_m": float(human_position["Hips"][2]) - min(
            float(human_position[name][2]) for name in ("LeftFoot", "RightFoot")
        ),
        "nonroot_local_offsets_cm": np.round(profile.local_offsets_cm[1:], 4).tolist(),
        "nonroot_bone_lengths_cm": np.round(
            np.linalg.norm(profile.local_offsets_cm[1:], axis=1), 4
        ).tolist(),
    }
    return _generate_v6_scaler_from_soma_rest(
        human_position,
        human_quaternion,
        rest_root_quaternion_xyzw=facing_quaternion_xyzw(facing_direction),
        skipped_source_chain=_pns_skipped_source_chain,
        source_skeleton_metadata=metadata,
        source_label="PNS",
        root_ground_offset_m=PNS_ROOT_GROUND_OFFSET_M,
    )




def generate_v6_scaler_config_from_rest_pose(
    human_position: Mapping[str, np.ndarray],
    human_quaternion: Mapping[str, np.ndarray],
    *,
    offset_reference_quaternion: np.ndarray,
    skipped_source_chain: Mapping[str, Sequence[str]],
    source_skeleton: Mapping,
    rest_pose_label: str = "rest pose",
) -> dict:
    """Public v6 calibration entry for a device that hands over a rest pose directly.

    Axis/PNS and ChingMu arrive as a *skeleton profile* (bone offsets + a
    hierarchy), so their front ends above derive the skipped-joint chain lazily
    from their own topology tables. PICO has no such table to walk: its 24-joint
    SMPL rig is fixed, so the chain is a 14-entry constant
    (``pico_body.PICO_SKIPPED_SOURCE_CHAIN``) and the caller passes it as data.
    Pico uses its actual lowest Foot/Toe reference. Archived ankle-only Pico
    training pairs need regeneration under this new calibration contract.

    Args:
        human_position: 14 SOMA links plus Pico Left/RightToeBase reference points.
        human_quaternion: 14 SOMA link names -> ``(4,)`` rest orientation, xyzw.
        offset_reference_quaternion: the rest orientation shared by every link
            (the Noitom rest pose's uniform ``facing``, the device frame + canonical
            yaw for PICO).
        skipped_source_chain: H-prime link -> source joints skipped between it and
            its H-prime parent. Only the arms' entries are load-bearing: a
            non-empty chain is what selects fixed-anchor mode.
        source_skeleton: provenance block written verbatim into the config. Its
            ``schema`` key is what keeps PICO and Noitom profiles from being
            silently interchanged.
    """
    metadata = dict(source_skeleton)
    ground_names = ("LeftFoot", "RightFoot")
    if metadata.get("schema") == "pico_smpl_24_v1":
        ground_names = PICO_ROOT_GROUND_JOINTS
        if any(name not in human_position for name in ground_names):
            raise ValueError("Pico calibration requires both Foot and ToeBase points; regenerate the rest pose")
        ground_joint = min(ground_names, key=lambda name: float(human_position[name][2]))
        metadata.update(
            root_height_reference=PICO_ROOT_HEIGHT_REFERENCE,
            root_ground_joint=ground_joint,
            root_to_ground_height_m=float(human_position["Hips"][2] - human_position[ground_joint][2]),
        )
    return _generate_v6_scaler_from_soma_rest(
        human_position,
        human_quaternion,
        rest_root_quaternion_xyzw=offset_reference_quaternion,
        skipped_source_chain=lambda name, parent: list(skipped_source_chain.get(name, ())),
        source_skeleton_metadata=metadata,
        source_label=rest_pose_label,
        root_ground_joint_names=ground_names,
    )


def validate_profile_against_config(
    profile: PnsSkeletonProfile,
    config: Mapping,
    *,
    max_abs_diff_cm: float = 1.0,
    max_mean_diff_cm: float = 0.25,
) -> None:
    """Fail fast when a generated operator profile is used with another avatar."""
    metadata = config.get("source_skeleton")
    if not isinstance(metadata, Mapping):
        return  # Legacy externally generated configs remain supported.
    expected_schema = metadata.get("schema")
    profile_schema = getattr(profile, "schema", "axis_pns_59_v1")
    if expected_schema is not None and expected_schema != profile_schema:
        raise ValueError(
            "Live skeleton source does not match the scaler profile: "
            f"config={expected_schema!r}, live={profile_schema!r}"
        )
    expected = metadata.get("nonroot_bone_lengths_cm")
    if expected is None:
        return
    expected_array = np.asarray(expected, dtype=np.float64)
    actual = np.linalg.norm(profile.local_offsets_cm[1:], axis=1)
    if expected_array.shape != actual.shape:
        raise ValueError(
            "Scaler source_skeleton has an invalid non-root bone-length shape: "
            f"{expected_array.shape}, expected {actual.shape}"
        )
    absolute_diff = np.abs(expected_array - actual)
    max_diff = float(np.max(absolute_diff))
    mean_diff = float(np.mean(absolute_diff))
    if max_diff > max_abs_diff_cm or mean_diff > max_mean_diff_cm:
        raise ValueError(
            "Live avatar does not match the scaler operator profile: "
            f"max non-root bone-length difference={max_diff:.4f} cm > "
            f"{max_abs_diff_cm:.4f} cm or mean difference={mean_diff:.4f} cm > "
            f"{max_mean_diff_cm:.4f} cm. Re-run generate_mocap_scaler_config.py."
        )


def write_scaler_config(config: Mapping, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(config), indent=2) + "\n")
    return path


def validate_pns_root_scale_reference(config: Mapping) -> None:
    """Reject cached pre-fix scalers before an Axis live publisher starts."""
    metadata = config.get("source_skeleton", {})
    message = (
        "PNL/PNS scaler requires the fixed 7.8 cm Foot ground reference. "
        "Regenerate the operator scaler with "
        "generate_mocap_scaler_config.py --source mocap; no BVH is required."
    )
    if not isinstance(metadata, Mapping) or (
        metadata.get("schema") != "axis_pns_59_v1"
        or metadata.get("root_height_reference") != PNS_ROOT_HEIGHT_REFERENCE
    ):
        raise ValueError(message)
    try:
        offset = float(metadata["root_ground_offset_m"])
        height = float(metadata["root_to_foot_height_m"])
        scale = float(config["root_scale"])
        joint_scale = float(config["joint_scales"]["Hips"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(message) from error
    if not all(np.isfinite(v) for v in (offset, height, scale, joint_scale)) or (
        abs(offset - PNS_ROOT_GROUND_OFFSET_M) > 1e-12 or height <= 1e-4
    ):
        raise ValueError(message)
    expected = float(_g1_position("Hips")[2]) / (height + offset)
    if not np.isclose(scale, expected, rtol=1e-7, atol=1e-10) or not np.isclose(
        joint_scale, scale, rtol=1e-7, atol=1e-10
    ):
        raise ValueError(message)


def validate_pico_root_scale_reference(config: Mapping) -> None:
    """Reject ankle-only Pico scalers in live and raw-recording replay."""
    message = (
        "Pico scaler requires the lowest Foot/Toe ground reference. "
        "Regenerate it using "
        "generate_pico_scaler_config.py; old ankle-only training pairs must "
        "be reprocessed separately."
    )
    _validate_foot_toe_root_scale_reference(config, "pico_smpl_24_v1", message)


def _validate_foot_toe_root_scale_reference(config: Mapping, schema: str, message: str) -> None:
    metadata = config.get("source_skeleton", {})
    if not isinstance(metadata, Mapping) or (
        metadata.get("schema") != schema
        or metadata.get("root_height_reference") != "foot_toe_min_v1"
        or metadata.get("root_ground_joint") not in PICO_ROOT_GROUND_JOINTS
    ):
        raise ValueError(message)
    try:
        height = float(metadata["root_to_ground_height_m"])
        scale = float(config["root_scale"])
        joint_scale = float(config["joint_scales"]["Hips"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(message) from error
    if not all(np.isfinite(v) for v in (height, scale, joint_scale)) or height <= 1e-4:
        raise ValueError(message)
    expected = float(_g1_position("Hips")[2]) / height
    if not np.isclose(scale, expected, rtol=1e-7, atol=1e-10) or not np.isclose(
        joint_scale, scale, rtol=1e-7, atol=1e-10
    ):
        raise ValueError(message)
