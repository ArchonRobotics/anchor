# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Strict loader helpers for scaled-human sparse IK target sidecars."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

HUMAN_SCALED_SCHEMA_VERSION = "soma_sparse_ik_targets_v1"
HUMAN_SCALED_VR5_LINK_NAMES = (
    "Hips",
    "LeftHand",
    "RightHand",
    "LeftFoot",
    "RightFoot",
)


def validate_and_select_human_scaled_vr5(
    record: Mapping,
    *,
    expected_num_frames: int,
    expected_fps: float,
    source: str = "<human_scaled>",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate one H-prime sidecar and return VR-5 position/quaternion tracks.

    Returned quaternions use the repository's canonical ``wxyz`` order.
    Pairing is intentionally strict: H-prime and retargeted robot motion must
    describe exactly the same source frames before the shared time resampling.
    """
    required = {
        "schema_version",
        "fps",
        "coordinate_frame",
        "rotation_representation",
        "quaternion_component_order",
        "source_frame_interval",
        "ik_target_link_names",
        "ik_target_pos",
        "ik_target_quat_xyzw",
    }
    missing = sorted(required.difference(record))
    if missing:
        raise ValueError(f"{source}: missing required fields {missing}")

    expected_metadata = {
        "schema_version": HUMAN_SCALED_SCHEMA_VERSION,
        "coordinate_frame": "global",
        "rotation_representation": "quaternion",
    }
    for key, expected in expected_metadata.items():
        if record[key] != expected:
            raise ValueError(f"{source}: {key}={record[key]!r}, expected {expected!r}")
    if list(record["quaternion_component_order"]) != ["x", "y", "z", "w"]:
        raise ValueError(
            f"{source}: quaternion_component_order must be ['x', 'y', 'z', 'w']"
        )
    source_frame_interval = record["source_frame_interval"]
    if source_frame_interval is None:
        source_frame_ratio = record.get("source_frame_ratio")
        resample_method = record.get("resample_method")
        if (
            not isinstance(source_frame_ratio, (int, float, np.integer, np.floating))
            or not np.isfinite(source_frame_ratio)
            or float(source_frame_ratio) <= 0
            or resample_method != "interpolation"
        ):
            raise ValueError(
                f"{source}: non-integral source sampling requires a positive finite "
                "source_frame_ratio and resample_method='interpolation'"
            )
    elif (
        not isinstance(source_frame_interval, (int, np.integer))
        or isinstance(source_frame_interval, (bool, np.bool_))
        or int(source_frame_interval) <= 0
    ):
        raise ValueError(
            f"{source}: source_frame_interval must be a positive integer or None"
        )

    fps = float(record["fps"])
    if abs(fps - float(expected_fps)) > 1e-4:
        raise ValueError(f"{source}: fps={fps}, paired robot fps={expected_fps}")

    names = [str(name) for name in np.asarray(record["ik_target_link_names"]).tolist()]
    if len(names) != 14 or len(set(names)) != 14:
        raise ValueError(f"{source}: expected 14 unique ik_target_link_names, got {names}")
    missing_links = [name for name in HUMAN_SCALED_VR5_LINK_NAMES if name not in names]
    if missing_links:
        raise ValueError(f"{source}: missing VR-5 links {missing_links}")

    position = torch.as_tensor(record["ik_target_pos"], dtype=torch.float32)
    quat_xyzw = torch.as_tensor(record["ik_target_quat_xyzw"], dtype=torch.float32)
    if position.shape != (expected_num_frames, 14, 3):
        raise ValueError(
            f"{source}: ik_target_pos shape={tuple(position.shape)}, "
            f"expected ({expected_num_frames}, 14, 3)"
        )
    if quat_xyzw.shape != (expected_num_frames, 14, 4):
        raise ValueError(
            f"{source}: ik_target_quat_xyzw shape={tuple(quat_xyzw.shape)}, "
            f"expected ({expected_num_frames}, 14, 4)"
        )
    if not torch.isfinite(position).all() or not torch.isfinite(quat_xyzw).all():
        raise ValueError(f"{source}: IK targets contain NaN or Inf")

    indices = torch.tensor([names.index(name) for name in HUMAN_SCALED_VR5_LINK_NAMES])
    position = position[:, indices]
    quat_xyzw = quat_xyzw[:, indices]
    quat_norm = quat_xyzw.norm(dim=-1, keepdim=True)
    if (quat_norm < 1e-6).any():
        raise ValueError(f"{source}: IK targets contain a zero quaternion")
    quat_xyzw = quat_xyzw / quat_norm
    quat_wxyz = quat_xyzw[..., [3, 0, 1, 2]]
    return position, quat_wxyz
