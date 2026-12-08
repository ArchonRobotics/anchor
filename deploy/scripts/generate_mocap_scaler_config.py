#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Generate the local Sparse Human v6 operator scaler profile.

Examples (from ``release/``)::

    # Current reliable path: use one Axis/PNS BVH hierarchy.
    python deploy/scripts/generate_mocap_scaler_config.py \
      --bvh deploy/tests/take002_chr01.bvh \
      --facing-direction Maya \
      --output _assets/tmp/take002_scaler_v6_maya.json

    # Operator-switch path: no physical T-pose and no BVH export required.
    python deploy/scripts/generate_mocap_scaler_config.py \
      --source mocap --udp-port 7012 --duration 2 \
      --facing-direction Maya \
      --output _assets/tmp/current_operator_scaler_v6_maya.json

    # Deterministic debugging from record_mocap_raw.py output.
    python deploy/scripts/generate_mocap_scaler_config.py \
      --npz /tmp/mocap_probe.npz --facing-direction Maya \
      --output _assets/tmp/recorded_operator_scaler_v6_maya.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from deploy.scripts.human_scaled_zmq_streamer import save_h_prime_record
from deploy.scripts.mocap_zmq_streamer import AxisStudioStream
from deploy.utils.teleop.sparse_human import HumanToHPrimeMapper
from deploy.utils.teleop.sparse_human_calibration import (
    generate_v6_scaler_config,
    parse_pns_bvh_skeleton,
    profile_from_axis_samples,
    write_scaler_config,
)


def _capture_axis_profile(args: argparse.Namespace):
    stream = AxisStudioStream(udp_port=args.udp_port, source_ip=args.source_ip)
    frames: list[np.ndarray] = []
    joint_names: tuple[str, ...] | None = None
    started_at = time.monotonic()
    first_frame_at: float | None = None
    print(
        f"[Sparse Calibration] Waiting for Axis Studio on UDP {args.udp_port}; "
        f"capture duration={args.duration:g}s"
    )
    try:
        stream.start()
        while True:
            updated = stream.poll()
            if not updated:
                if time.monotonic() - started_at > args.wait_timeout:
                    raise TimeoutError(
                        f"No Axis Studio avatar received within {args.wait_timeout:g}s"
                    )
                time.sleep(0.001)
                continue
            skeleton = stream.get_skeleton()
            if skeleton is None:
                continue
            names = stream.get_joint_names()
            if names is None:
                continue
            if joint_names is None:
                joint_names = names
                first_frame_at = time.monotonic()
            elif names != joint_names:
                raise ValueError("Axis avatar joint order changed during calibration")
            frames.append(skeleton[0].copy())
            assert first_frame_at is not None
            if time.monotonic() - first_frame_at >= args.duration:
                break
    finally:
        stream.stop()

    if joint_names is None or not frames:
        raise RuntimeError("Axis Studio produced no usable skeleton frames")
    return profile_from_axis_samples(
        np.stack(frames),
        joint_names=joint_names,
        source=f"AxisStudio/MocapApi udp:{args.udp_port}",
        max_allowed_nonroot_std_cm=args.max_nonroot_std_cm,
    )




def run(args: argparse.Namespace) -> None:
    raw_record = None
    if args.bvh is not None:
        profile = parse_pns_bvh_skeleton(args.bvh)
    elif args.npz is not None:
        try:
            record = np.load(args.npz, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"Failed to load raw mocap NPZ {args.npz}: {error}") from error
        required = {"local_positions_cm", "bvh_joint_names"}
        missing = sorted(required - set(record.files))
        if missing:
            raise ValueError(f"Raw mocap NPZ is missing fields: {missing}")
        raw_record = record
        profile = profile_from_axis_samples(
            record["local_positions_cm"],
            joint_names=tuple(str(value) for value in record["bvh_joint_names"]),
            source=str(args.npz.resolve()),
            max_allowed_nonroot_std_cm=args.max_nonroot_std_cm,
        )
    else:
        profile = _capture_axis_profile(args)

    config = generate_v6_scaler_config(
        profile,
        facing_direction=args.facing_direction,
    )
    from datetime import datetime, timezone
    config["source_skeleton"].update(
        calibrated_at=datetime.now(timezone.utc).isoformat(),
        capture_source="live" if args.source == "mocap" else "recording")
    output = write_scaler_config(config, args.output)

    # Fail before hand-off if the just-written artifact cannot be consumed by
    # the exact mapper used by the live sender.
    mapper = HumanToHPrimeMapper.from_json(output)
    if args.h_prime_output is not None:
        if raw_record is None:
            raise ValueError("--h-prime-output is only valid together with --npz")
        if "local_rotations_wxyz" not in raw_record.files:
            raise ValueError("Raw mocap NPZ is missing field: local_rotations_wxyz")
        positions: list[np.ndarray] = []
        quaternions: list[np.ndarray] = []
        for local_position, local_quaternion in zip(
            raw_record["local_positions_cm"],
            raw_record["local_rotations_wxyz"],
            strict=True,
        ):
            position_14, quaternion_14 = mapper.map_axis_frame(
                local_position,
                local_quaternion,
                facing_direction=args.facing_direction,
            )
            positions.append(position_14)
            quaternions.append(quaternion_14)
        save_h_prime_record(
            args.h_prime_output,
            positions,
            quaternions,
            fps=args.h_prime_fps,
        )
    metadata = config["source_skeleton"]
    print(f"[Sparse Calibration] Wrote {output}")
    coordinate_label = args.facing_direction
    print(
        "[Sparse Calibration] "
        f"version=v6, scale_mode={mapper.scale_mode}, frame={coordinate_label}, "
        f"samples={metadata['sample_count']}, "
        f"fingerprint={metadata['fingerprint_sha256'][:16]}..."
    )
    print(
        "[Sparse Calibration] Use with: "
        "python deploy/scripts/human_scaled_zmq_streamer.py "
        f"--scaler-config {output} --facing-direction {args.facing_direction}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--bvh",
        type=Path,
        help="Axis/PNS 59-joint BVH used only for static hierarchy/OFFSET geometry",
    )
    source_group.add_argument(
        "--source",
        choices=("mocap",),
        help="capture an operator profile from Axis MocapApi",
    )
    source_group.add_argument(
        "--npz",
        type=Path,
        help="raw recording from record_mocap_raw.py; same calibration as --source mocap",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--facing-direction",
        choices=("Maya", "Mujoco"),
        default="Maya",
        help="must match the offline retarget and live sender (default: Maya)",
    )
    parser.add_argument(
        "--config-version",
        choices=("v6",),
        default="v6",
        help="only the production pointwise v6 path is intentionally supported",
    )
    parser.add_argument("--udp-port", type=int, default=7012)
    parser.add_argument(
        "--source-ip",
        default="",
        help=(
            "Only accept mocap UDP packets from this IPv4 address, plus the robot's "
            "wired subnet 192.168.123.0/24 (default: any sender)"
        ),
    )
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--wait-timeout", type=float, default=20.0)
    parser.add_argument(
        "--max-nonroot-std-cm",
        type=float,
        default=0.5,
        help="fail if a local bone offset varies more than this during capture",
    )
    parser.add_argument(
        "--h-prime-output",
        type=Path,
        help="with --npz, also convert all raw frames to replay-compatible 14-link H-prime PKL",
    )
    parser.add_argument("--h-prime-fps", type=float, default=50.0)
    args = parser.parse_args()
    if args.duration <= 0.0:
        parser.error("--duration must be positive")
    if args.wait_timeout <= 0.0:
        parser.error("--wait-timeout must be positive")
    if args.max_nonroot_std_cm <= 0.0:
        parser.error("--max-nonroot-std-cm must be positive")
    if args.h_prime_fps <= 0.0:
        parser.error("--h-prime-fps must be positive")
    if args.h_prime_output is not None:
        if args.npz is None:
            parser.error("--h-prime-output requires --npz")
        if args.h_prime_output.suffix.lower() != ".pkl":
            parser.error("--h-prime-output must end in .pkl")
    if args.output.suffix.lower() != ".json":
        parser.error("--output must end in .json")
    return args


if __name__ == "__main__":
    run(parse_args())
