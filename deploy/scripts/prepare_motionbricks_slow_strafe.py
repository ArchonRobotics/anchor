#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
# Planner integration provenance and MotionBricks third-party terms: see NOTICE.

"""Build a MotionBricks slow-strafe profile from recorded SONIC reference poses.

Only reference root/joint targets are sampled, never measured robot poses. The
result is an offline conditioning asset; deployment does not run SONIC.
Run with the simulation Python environment (numpy, scipy, msgpack).
"""
import argparse
import hashlib
import json
from pathlib import Path

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def sample_reference(directory, offset):
    events = {e["name"]: e["wall"] for e in json.loads((directory / "events.json").read_text())}
    raw = (directory / "debug.msgpack").read_bytes()
    records = msgpack.unpackb(raw, raw=False)
    times = events["strafe_start"] + offset + np.arange(4) / 30.0
    if times[0] < events["strafe_start"] or times[-1] >= events["strafe_stop"]:
        raise ValueError("Target window must lie inside the recorded moving interval")
    records = [r for r in records if times[0] - .1 < r[0] < times[-1] + .1]
    t = np.array([r[0] for r in records])
    q = np.array([r[2]["base_trans_target"] + r[2]["base_quat_target"] + r[2]["body_q_target"]
                  for r in records])
    if len(t) < 2 or np.any(np.diff(t) <= 0) or times[0] < t[0] or times[-1] > t[-1]:
        raise ValueError("Reference timestamps do not cover the four-pose window")
    if q.shape[1] != 36 or not np.isfinite(q).all():
        raise ValueError("Expected finite G1 root + 29 joint reference coordinates")
    target = np.stack([np.interp(times, t, q[:, j]) for j in range(36)], axis=1)
    rotation = Slerp(t, Rotation.from_quat(q[:, [4, 5, 6, 3]]))(times)
    forward = rotation[0].apply([1, 0, 0])
    align = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
    target[:, :2] -= target[0, :2].copy()
    target[:, :3] = align.apply(target[:, :3])
    target[:, 3:7] = (align * rotation).as_quat()
    source = {"trial_directory": str(directory), "debug_sha256": hashlib.sha256(raw).hexdigest(),
              "offset_from_motion_start_s": offset, "source": "SONIC generated reference; not measured robot motion"}
    return target.astype(np.float32), source


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left-trial", type=Path, required=True)
    p.add_argument("--right-trial", type=Path, required=True)
    p.add_argument("--left-offset", type=float, default=2.0)
    p.add_argument("--right-offset", type=float, default=2.0)
    p.add_argument("--forward-pose-weight", type=float, default=.45,
                   help="Mode-1 minimum forward pose amplitude at 0.2 m/s (validated with 052000)")
    p.add_argument("--backward-pose-weight", type=float, default=0.,
                   help="Keep original backward amplitude by default; increasing it did not fix foot sliding")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not all(np.isfinite(w) and 0 <= w <= 1 for w in
               (a.forward_pose_weight, a.backward_pose_weight)):
        p.error("Pose weights must be finite and in [0, 1]")
    left, left_source = sample_reference(a.left_trial.resolve(), a.left_offset)
    right, right_source = sample_reference(a.right_trial.resolve(), a.right_offset)
    profile = {"schema_version": 1, "name": "slow_strafe_052000",
               "coordinate_format": "root_xyz_m, root_quaternion_xyzw, 29_hardware_joint_angles_rad",
               "sample_rate_hz": 30, "validated_command_speed_m_s": .2,
               "symmetric_standing_pose": True,
               "slow_forward_pose_weight": a.forward_pose_weight,
               "slow_backward_pose_weight": a.backward_pose_weight,
               "slow_strafe_pose_weight": 1.0, "slow_strafe_targets": [left.tolist(), right.tolist()],
               "sources": {"left": left_source, "right": right_source,
                           "planner_onnx": {"path": "planner/target_vel/V2/planner_sonic.onnx",
                                            "note": "Offline sample provenance only. Runtime uses MotionBricks G1 ONNX."}}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(a.output)


if __name__ == "__main__":
    main()
