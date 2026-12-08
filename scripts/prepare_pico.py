#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Recorded Pico -> production SMPL FK / SOMA v6 H-prime -> offline VR-5."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_recordings(path: Path):
    files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No NPZ recordings: {path}")
    poses, stamps, sources = [], [], []
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            key = next((k for k in ("raw_body", "body_pose", "body_joints_pose") if k in data), None)
            # These captures save an all-zero SDK body clock on some firmware.
            # Use their explicit capture clock, never synthesize a nominal FPS.
            clock = next((k for k in ("raw_body_timestamp_ns", "timestamp_ns")
                          if k in data and np.any(data[k] != 0)), None)
            if key is None or clock is None:
                raise ValueError(f"{file}: requires body poses and an integer device nanosecond clock")
            p, t = data[key].copy(), data[clock].copy()
        if p.ndim != 3 or p.shape[1:] != (24, 7) or t.shape != (len(p),):
            raise ValueError(f"{file}: incorrect pose/timestamp shapes")
        if t.dtype.kind not in "iu" or np.any(t <= 0) or not np.isfinite(p).all():
            raise ValueError(f"{file}: invalid clock or nonfinite poses")
        if not np.allclose(np.linalg.norm(p[..., 3:], axis=-1), 1, atol=1e-3):
            raise ValueError(f"{file}: non-unit XYZW quaternions")
        poses.append(p)
        stamps.append(t.astype(np.int64))
        sources.append({"name": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                        "frames": len(p), "clock": clock})
    p, t = np.concatenate(poses), np.concatenate(stamps)
    if np.any(np.diff(t) < 0):
        raise ValueError("Device clock moved backwards; do not merge separate Pico sessions")
    keep = np.r_[True, np.diff(t) > 0]
    duplicates = int((~keep).sum())
    p, t = p[keep], t[keep]
    if len(t) < 2:
        raise ValueError("At least two distinct device frames are required")
    gaps = np.diff(t) * 1e-9
    if np.max(gaps) > 0.5:
        raise ValueError("Device gap exceeds 500 ms; select one continuous recording")
    return p, t, {"sources": sources, "duplicates_removed": duplicates,
                  "device_frames": len(t), "duration_s": float((t[-1]-t[0])*1e-9),
                  "max_gap_s": float(gaps.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="One recording or a directory of ordered raw chunks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    poses, stamps, report = read_recordings(args.recording)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output must be empty: {output}")
    normalized = output / "body.npz"
    np.savez_compressed(normalized, body_pose=poses, timestamp_ns=stamps)
    scaler = output / "scaler_v6.json"
    subprocess.run([sys.executable, str(ROOT / "deploy/scripts/generate_pico_scaler_config.py"),
                    "--recording", str(normalized), "--smpl-fk", "--pico-frame", "openxr",
                    "--output", str(scaler)], check=True, cwd=ROOT,
                   env=__import__("os").environ | {"PYTHONPATH": str(ROOT)})
    from deploy.scripts.human_scaled_zmq_replay_pico import load_pico_mapper, load_pico_recording_track
    mapper = load_pico_mapper(scaler, pico_frame="openxr", model_height=None, smpl_fk=True)
    track = load_pico_recording_track(normalized, mapper, pico_frame="openxr", smpl_fk=True,
                                     kinematic_global=True, triggers=False, target_fps=50)
    np.savez_compressed(output / "hprime.npz", position=track.position, quaternion=track.quaternion,
                        h_prime_position=track.h_prime_position,
                        h_prime_quaternion=track.h_prime_quaternion, fps=np.array(50.))
    report.update(schema="anchor_release_pico_preparation_v1", fps=50, frames=len(track), notes=track.notes,
                  pipeline="Pico SMPL FK -> SOMA v6 pointwise H-prime -> VR-5",
                  smpl_fk=True, kinematic_global=True, pico_frame="openxr",
                  soma_retargeter_ik_run=False,
                  hprime_sha256=hashlib.sha256((output / "hprime.npz").read_bytes()).hexdigest())
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
