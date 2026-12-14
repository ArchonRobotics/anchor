#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Generate a v6 operator scaler config from PICO body tracking.

The PICO sibling of ``generate_mocap_scaler_config.py``. Both produce the same
SOMA v6 artifact and both feed :class:`HumanToHPrimeMapper`; they differ only in
how the operator's rest skeleton is measured.

**The operator does not hold a T-pose.** PICO reports SMPL-convention *global*
joint rotations, so ``o_j = R_parent^-1 (p_j - p_parent)`` is a pose-independent
rig constant -- the same property that lets the Axis path calibrate from arbitrary
poses. The operator just stands and moves gently for a few seconds.

That also gives a free correctness check: if PICO's rotations were not global SMPL
rotations, ``o_j`` would not be constant and calibration refuses to proceed rather
than silently emitting a wrong profile.

``--recording`` calibrates from a capture instead of a live headset, in either
on-disk shape: a ``.npz`` take (``pico_skeleton_record.py record`` /
``record_pico_body_raw.py``) or the ``trackingData_<date>_<time>.txt`` dump
XRoboToolkit's own Record button writes on the headset. It reads the file
directly -- no replay, no PC service, no SDK -- and calibrates from the frames
at the *start* of the take, where the operator is still standing in their
opening stance rather than mid-motion.

Usage:
    python deploy/scripts/generate_pico_scaler_config.py \
        --output _assets/tmp/current_operator_pico_scaler_v6.json
    python deploy/scripts/generate_pico_scaler_config.py --source synthetic \
        --output /tmp/pico_scaler.json           # no headset needed
    python deploy/scripts/generate_pico_scaler_config.py \
        --recording outputs/pico_xrt_raw/trackingData_20260827_131349.txt \
        --output _assets/tmp/current_operator_pico_scaler_v6.json

By default the profile is calibrated on the **SMPL-FK skeleton** (joint
positions rebuilt from the SMPL rest body with the device's rotations), the
same default the streamer's PICO source runs with, so the two match without
passing anything.  ``--no-smpl-fk`` calibrates the operator's raw device
positions instead, for a streamer run with ``--no-smpl-fk``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from deploy.utils.teleop.pico_body import (
    DEFAULT_PICO_FRAME,
    PICO_FRAME_TRANSFORMS,
    PICO_SKIPPED_SOURCE_CHAIN,
    body_forward_yaw,
    chirality_sign,
    frame_transform_quaternion_xyzw,
    pico_frame_to_robot,
    pico_rest_offsets,
    rest_pose_forward_yaw,
    soma_rest_pose_from_frames,
    split_body_poses,
    yaw_quaternion_xyzw,
)
from deploy.utils.teleop.pico_body_source import (
    build_source,
    countdown,
    load_pico_body_recording,
)
from deploy.utils.teleop.pico_smpl_fk import smpl_fk_frames
from deploy.utils.teleop.sparse_human import _quat_mul_xyzw
from deploy.utils.teleop.sparse_human_calibration import (
    generate_v6_scaler_config_from_rest_pose,
    write_scaler_config,
)


def _collect(
    source, *, duration: float, timeout: float, countdown_s: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Gather distinct device frames for ``duration`` seconds."""
    positions: list[np.ndarray] = []
    quaternions: list[np.ndarray] = []
    seen: set[int] = set()

    deadline = time.monotonic() + timeout
    while not positions:
        frame = source.latest()
        if frame is not None:
            break
        if time.monotonic() > deadline:
            raise RuntimeError(f"No PICO frame within {timeout:.0f}s")
        time.sleep(0.05)

    if countdown_s > 0:
        print(
            "[INFO] body tracking is live -- stand upright and relaxed, arms at "
            "your sides, face one direction (no T-pose needed)"
        )
        countdown(countdown_s)
    print(f"[INFO] ● capturing for {duration:.1f}s -- hold your stance, breathe normally")
    end = time.monotonic() + duration
    while time.monotonic() < end:
        frame = source.latest()
        if frame is not None and frame.body_timestamp_ns not in seen:
            seen.add(frame.body_timestamp_ns)
            position, quaternion = split_body_poses(frame.body_poses)
            positions.append(position)
            quaternions.append(quaternion)
        time.sleep(0.005)

    if len(positions) < 5:
        raise RuntimeError(
            f"Only {len(positions)} distinct PICO frames captured; need at least 5. "
            "Is the headset still streaming?"
        )
    return np.asarray(positions), np.asarray(quaternions)


# The floor pico_rest_offsets enforces. Offsets from a single frame are not
# wrong, they are unverifiable: constancy *across* frames is what proves the
# quaternions really are SMPL-convention globals, so one frame would emit a
# profile with its own correctness check switched off.
MIN_CALIBRATION_FRAMES = 5

# Frames taken from the head of a recording by default: ~0.5 s at the headset's
# 90 Hz. A live capture holds a deliberate 3 s stance; a pulled trackingData
# dump is a whole session, so 3 s of it is already motion. Measured on the
# 2026-08-27 dumps, the opening 45 frames hold the bone offsets to 0.13-0.18 cm
# (the gate is 0.5), while 1 s of the same takes reaches 0.54-0.87 cm and the
# full take 3.4 cm -- short and early is what keeps the check passable and
# meaningful at the same time.
DEFAULT_RECORDING_FRAMES = 45


def load_recording_frames(path: Path, *, frames: int) -> tuple[np.ndarray, np.ndarray, str]:
    """The opening frames of a recording, split into positions and quaternions.

    Calibration reads from the START of the take on purpose. Bone offsets are
    pose-independent, so in a perfect stream any window would do -- but a real
    PICO skeleton drifts over a long take, and the operator's facing is a median
    over the window, which is meaningless once they turn around. The opening
    frames are the ones where they are still standing as they started.

    ``frames <= 0`` calibrates from the whole take.
    """
    poses, times, _, _ = load_pico_body_recording(path)
    count = len(poses) if frames <= 0 else min(frames, len(poses))
    if count < MIN_CALIBRATION_FRAMES:
        raise RuntimeError(
            f"{path}: only {count} frame(s) selected; calibration needs at least "
            f"{MIN_CALIBRATION_FRAMES}. Bone offsets are constant across frames by "
            "construction, and checking that they really are is the correctness "
            "proof -- one frame cannot provide it. Raise --frames."
        )
    split = [split_body_poses(frame) for frame in poses[:count]]
    positions = np.asarray([entry[0] for entry in split])
    quaternions = np.asarray([entry[1] for entry in split])
    span = float(times[count - 1] - times[0])
    rate = (len(poses) - 1) / times[-1] if times[-1] > 0.0 else 0.0
    note = (
        f"{count} of {len(poses)} frames ({span:.2f} s from the start of the take, "
        f"{rate:.1f} Hz recording)"
    )
    return positions, quaternions, note


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Destination JSON path")
    parser.add_argument(
        "--source", default=None, choices=("live", "npz", "synthetic"),
        help="Frame source (default: live; ignored when --recording is given)",
    )
    parser.add_argument("--npz", default="", help="Recording for --source npz")
    parser.add_argument(
        "--recording",
        type=Path,
        default=None,
        help="calibrate from a PICO capture instead of a live headset: a .npz take, "
        "or the headset's own trackingData_*.txt dump. Read straight off disk, using "
        "the frames at the start of the take (see --frames)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_RECORDING_FRAMES,
        help=f"how many frames from the start of --recording to calibrate from "
        f"(default: %(default)s, about 0.5 s at 90 Hz; 0 = the whole take; minimum "
        f"{MIN_CALIBRATION_FRAMES})",
    )
    parser.add_argument("--duration", type=float, default=3.0, help="Capture seconds")
    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
        help="Seconds between body tracking coming up and the capture (default: 3; 0 disables)",
    )
    parser.add_argument("--wait-timeout", type=float, default=20.0)
    parser.add_argument(
        "--pico-frame", default=DEFAULT_PICO_FRAME, choices=sorted(PICO_FRAME_TRANSFORMS),
        help="Device->robot frame convention (default: %(default)s)",
    )
    parser.add_argument(
        "--max-nonroot-std-cm", type=float, default=0.5,
        help="Reject the capture if any bone offset varies more than this (default: %(default)s)",
    )
    parser.add_argument(
        "--no-start-robotics-service", action="store_true",
        help="Do not launch the PICO PC service (it is already running)",
    )
    parser.add_argument(
        "--smpl-fk", "--smpl_fk", dest="smpl_fk", action="store_true", default=True,
        help="Calibrate the SMPL-FK skeleton (joint positions rebuilt from the SMPL rest "
             "body with the device's rotations) instead of the raw device positions; the "
             "profile is then the SMPL body's, valid for every operator. This is the "
             "DEFAULT; the streamer's PICO source runs SMPL-FK by default too",
    )
    parser.add_argument(
        "--no-smpl-fk", "--no-smpl_fk", dest="smpl_fk", action="store_false",
        help="calibrate the raw device positions instead (the operator's own, "
             "posture-dependent bone lengths); only usable with "
             "human_scaled_zmq_streamer --no-smpl-fk",
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    if args.recording is not None and args.source is not None:
        parser.error("--recording reads the capture itself; do not also pass --source")

    if args.recording is not None:
        print(f"[INFO] source: recording {args.recording}")
        positions, quaternions, note = load_recording_frames(
            args.recording, frames=args.frames
        )
        print(f"[OK] read {note}")
    else:
        source = build_source(
            args.source or "live",
            npz=args.npz or None,
            synthetic_fps=72.0,
            start_robotics_service=not args.no_start_robotics_service,
            read_triggers=False,
        )
        print(f"[INFO] source: {source.describe()}")
        try:
            source.start()
            positions, quaternions = _collect(
                source,
                duration=args.duration,
                timeout=args.wait_timeout,
                countdown_s=max(0, args.countdown),
            )
        finally:
            source.stop()
        print(f"[OK] captured {len(positions)} distinct frames")

    if args.smpl_fk:
        # Same substitution the streamer makes under --smpl-fk: keep the device's
        # rotations and root, rebuild every other joint on the SMPL rest body.
        positions = smpl_fk_frames(positions, quaternions)
        print(
            "[INFO] smpl-fk (default): joint positions rebuilt on the SMPL rest "
            "skeleton (--no-smpl-fk calibrates the raw device positions instead)"
        )

    # Handedness gate. A mirrored stream would calibrate happily and then drive
    # the robot's opposite limb, so refuse here rather than ship a bad profile.
    chirality = float(np.median([chirality_sign(p) for p in positions]))
    if chirality <= 0.0:
        print(
            f"[FAIL] source skeleton is left-handed (chirality {chirality:+.5f}). "
            "left x up should equal forward. Calibrating from a mirrored skeleton "
            "would silently swap the robot's arms.",
            file=sys.stderr,
        )
        return 2
    print(f"[OK] chirality {chirality:+.5f} (right-handed)")

    # The operator's facing is printed for information only. It must NOT be
    # cancelled into the profile: the rest pose written below is the offsets
    # FK'd with IDENTITY rotations, whose facing is a constant of the rig and
    # frame convention -- rotating it by the operator's live facing twisted the
    # fixed-anchor arm offsets by exactly that facing (measured: a 30 deg
    # capture facing put one robot hand 25 cm forward and the other 25 cm back
    # in the neutral stance).
    robot_frames = [
        pico_frame_to_robot(p, q, transform=args.pico_frame)[0]
        for p, q in zip(positions, quaternions)
    ]
    yaw = float(np.median([body_forward_yaw(p) for p in robot_frames]))
    print(
        f"[INFO] operator faced {np.degrees(yaw):+.1f} deg relative to the headset "
        "world (informational; the profile is facing-invariant)"
    )

    try:
        offsets, _ = pico_rest_offsets(
            positions,
            quaternions,
            max_allowed_nonroot_std_m=args.max_nonroot_std_cm / 100.0,
        )
    except ValueError as error:
        # On a recording the actionable knob is the window, not the operator:
        # a PICO skeleton drifts over a long take, so a wider window is exactly
        # what breaks this check. Say so rather than leaving the shared message
        # (written for a live capture) to imply a tracking fault.
        if args.recording is None or "not static enough" not in str(error):
            raise
        print(f"[FAIL] {error}", file=sys.stderr)
        print(
            f"[HINT] calibrating from the first {len(positions)} frames of the take. "
            "A PICO skeleton drifts over a long recording, so try a shorter window "
            f"(--frames {max(MIN_CALIBRATION_FRAMES, len(positions) // 3)}) before "
            "relaxing --max-nonroot-std-cm.",
            file=sys.stderr,
        )
        return 3
    # Cancel the facing of the rest body itself (openxr: ~0 deg, legacy_q: its
    # inherent 90 deg), so the written rest pose is axis-aligned no matter
    # where the operator faced during capture.
    world_yaw = -rest_pose_forward_yaw(offsets, transform=args.pico_frame)
    print(f"[INFO] rest pose canonicalized by {np.degrees(world_yaw):+.1f} deg")
    rest_position, rest_quaternion, source_skeleton = soma_rest_pose_from_frames(
        positions,
        quaternions,
        transform=args.pico_frame,
        world_yaw_rad=world_yaw,
        max_allowed_nonroot_std_m=args.max_nonroot_std_cm / 100.0,
    )
    print(
        f"[OK] bone offsets static to {source_skeleton['max_nonroot_std_m'] * 100:.3f} cm "
        "(this also confirms the rotations are SMPL-convention globals)"
    )
    # Recorded so the streamer can refuse to scale the other kind of skeleton
    # with this profile (raw device positions vs the SMPL-FK body).
    source_skeleton["smpl_fk"] = bool(args.smpl_fk)
    from datetime import datetime, timezone
    source_skeleton["calibrated_at"] = datetime.now(timezone.utc).isoformat()
    source_skeleton["capture_source"] = "recording" if args.recording is not None else (args.source or "live")

    # Every rest orientation is this single quaternion, exactly as the Noitom rest
    # pose is uniformly `facing`. Pass it raw so the offset arithmetic is bit-exact.
    rest_reference = _quat_mul_xyzw(
        yaw_quaternion_xyzw(world_yaw), frame_transform_quaternion_xyzw(args.pico_frame)
    )

    config = generate_v6_scaler_config_from_rest_pose(
        rest_position,
        rest_quaternion,
        offset_reference_quaternion=rest_reference,
        skipped_source_chain=PICO_SKIPPED_SOURCE_CHAIN,
        source_skeleton=source_skeleton,
        rest_pose_label=f"PICO rest pose ({args.pico_frame} frame)",
    )

    worst = max(
        (entry["written_offset_norm_m"], name)
        for name, entry in config["offset_t_diagnostics"].items()
    )
    print(f"[INFO] largest calibrated offset: {worst[1]} {worst[0] * 100:.1f} cm")
    for name, entry in sorted(config["offset_t_diagnostics"].items()):
        if entry["status"] != "calibrated":
            print(f"[WARN] {name}: {entry['status']} ({entry['written_offset_norm_m'] * 100:.1f} cm)")

    path = write_scaler_config(config, args.output)
    print(f"[OK] wrote {path}")
    print(
        "\nRun the streamer with:\n"
        "  python deploy/scripts/human_scaled_zmq_streamer.py --source pico "
        f"{'' if args.smpl_fk else '--no-smpl-fk '}--scaler-config {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
