#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
# Planner integration provenance and MotionBricks third-party terms: see NOTICE.

"""Export the official G1 weights and prepare keyboard locomotion target poses.

Run with MotionBricks' exporter Python environment (plus scipy). Model weights
and motion samples retain their upstream licenses; they are not embedded here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

import numpy as np
from scipy.spatial.transform import Rotation


def prepare_targets(repo, output):
    primitive = repo / "assets/smart_primitives/unitree_g1/locomotion_bs2_directional.smart_primitive.json"
    nodes = json.loads(primitive.read_text())["root"]["children"]
    manifest = json.loads((repo / "motionbricks/assets/onnx/unitree_g1/unitree_g1_n1.json").read_text())
    poses, provenance = [], []
    for name in ("Idle", "Forward", "Backward", "Left", "Right"):
        node = next(n for n in nodes if n["name"] == name)
        target = next(c for c in node["components"] if c["type"] == "target_pose")
        clip = (primitive.parent / target["clip"]).resolve()
        # Slow forward locomotion uses the official walking sample, not the run pose.
        if name == "Forward":
            linear = primitive.with_name("locomotion_bs1_linear.smart_primitive.json")
            walk = next(n for n in json.loads(linear.read_text())["root"]["children"] if n["name"] == "Walk")
            target = next(c for c in walk["components"] if c["type"] == "target_pose")
            clip = (linear.parent / target["clip"]).resolve()
        header = clip.read_text().splitlines()[0].split(",")
        if header[7:] != manifest["joint_names"]:
            raise ValueError(f"Unexpected joint order or unpulled LFS file: {clip}")
        data = np.loadtxt(clip, delimiter=",", skiprows=1)
        # CSV is 120 Hz. The target token has four successive 30 Hz poses.
        index = int(round(target["sample_time_seconds"] * 120))
        rows = data[index + np.arange(4) * 4]
        q = np.zeros((4, 36), dtype=np.float32)
        q[:, :3] = rows[:, 1:4] * .01
        rotation = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True)
        forward = rotation[0].apply([1, 0, 0])
        align = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
        q[:, :2] -= q[0, :2].copy()
        q[:, :3] = align.apply(q[:, :3])
        q[:, 3:7] = (align * rotation).as_quat()
        q[:, 7:] = np.deg2rad(rows[:, 7:])
        poses.append(q)
        provenance.append({"name": name, "clip": str(clip.relative_to(repo)),
                           "frame_120hz": index, "sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
                           "ground_velocity": ((q[-1, :2] - q[0, :2]) * 10).tolist()})
    np.save(str(output) + ".targets.npy", np.stack(poses))
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--targets-only", action="store_true")
    p.add_argument("--slow-strafe-profile", type=Path,
                   help="Install a calibrated mode-1 profile as MODEL.onnx.locomotion.json")
    a = p.parse_args()
    repo, output = a.repo.resolve(), a.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not a.targets_only:
        from motionbricks_onnx.export import export_release
        export_release("g1_fp32", a.checkpoints, output)
    sources = prepare_targets(repo, output)
    metadata = {"source_repo": "https://github.com/NVlabs/motionbricks",
                "source_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                "model": "MotionBricks-G1-RP-v1", "precision": "fp32", "opset": 17,
                "onnx_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "target_samples": sources,
                "model_license": "NVIDIA Open Model Agreement",
                "target_samples_license": "NVIDIA Sample Data Evaluation License",
                "planner_backend": "motionbricks-onnxruntime"}
    if a.slow_strafe_profile:
        profile = a.slow_strafe_profile.resolve()
        destination = Path(str(output) + ".locomotion.json")
        if profile != destination:
            shutil.copyfile(profile, destination)
    profile = Path(str(output) + ".locomotion.json")
    if profile.exists():
        metadata["slow_strafe_profile_sha256"] = hashlib.sha256(profile.read_bytes()).hexdigest()
    Path(str(output) + ".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
