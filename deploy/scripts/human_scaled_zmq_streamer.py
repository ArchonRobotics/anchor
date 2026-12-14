#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Stream live teleop skeletons as exact 14-link H-prime sparse targets.

Three skeleton sources publish the identical protocol-v5 wire format, selected
with ``--source``; the deploy, the exporter and the web UI consume any of them
without changes:

* ``axis`` (default) — Axis Studio / Noitom PNS 59-joint skeleton over MocapApi
  UDP.  This is the live counterpart of ``human_scaled_zmq_replay.py`` and adds
  only the upstream Axis H -> SOMA/scaler H-prime conversion; both scripts
  share the same protocol-v5 packet builder and publisher.
* ``pico`` — PICO full-body tracking (24 SMPL-order global joint poses over the
  XRoboToolkit SDK).  Controller triggers drive the Revo2 grasp directly in
  [0, 1]; PICO exposes no finger joints, so there is no full-hand stream.
  The scaler config comes from ``generate_pico_scaler_config.py``.  Restarting
  the XRT app on the headset mid-session is survivable: publication holds, and
  once frames return the streamer re-runs its startup validation (the app
  restart may have moved the device's world frame). Live PICO also requires
  releasing A/B and pressing A again.

``--record-skeleton`` works with the axis and pico sources: the raw device
skeleton rides its own ``skeleton`` topic for ``run_data_exporter
--record-skeleton`` — the 59-joint BVH pose as ``noitom_skeleton_*`` for axis,
the 24-joint global device-frame pose as ``pico_skeleton_*`` for PICO.  The
field names identify the source, and the exporter is told which layout to
declare with ``--skeleton-source``.

Examples (from ``release/``)::

    # Noitom/Axis (unchanged)
    python deploy/scripts/human_scaled_zmq_streamer.py \
      --scaler-config /path/to/person_scaler_config.json \
      --udp-port 7012 --zmq-port 5556 --zmq-topic pose

    # PICO body tracking; --pico-input synthetic/npz need no headset
    python deploy/scripts/human_scaled_zmq_streamer.py --source pico \
      --scaler-config _assets/tmp/current_operator_pico_scaler_v6.json

    # PICO streams the SMPL-FK skeleton BY DEFAULT: every joint position is
    # rebuilt by forward kinematics from the SMPL rest body with the device's
    # rotations, so the skeleton that gets frame-converted and scaled has SMPL
    # bone lengths for every operator (the headset's own positions, incl. its
    # posture-dependent elbow->wrist length, are discarded). The config must be
    # calibrated the same way -- generate_pico_scaler_config.py's default too.
    # --no-smpl-fk scales the raw device positions instead, with a config
    # calibrated with --no-smpl-fk.
    python deploy/scripts/human_scaled_zmq_streamer.py --source pico --no-smpl-fk \
      --scaler-config _assets/tmp/raw_operator_pico_scaler_v6.json

    # PICO with its global position taken from the operator's own feet (see
    # --kinematic-global below), and a MuJoCo view of what goes on the wire
    python deploy/scripts/human_scaled_zmq_streamer.py --source pico \
      --scaler-config _assets/tmp/current_operator_pico_scaler_v6.json \
      --kinematic-global --viz

The live sender uses a causal five-frame window.  At 50 Hz, the oldest frame is
the receiver's position anchor and the second-oldest is the policy's current
target, so no future prediction is needed and the fixed window delay is about
60 ms.

``--kinematic-global`` (PICO only) is ``human_scaled_zmq_replay_pico.py``'s
constraint applied live, frame by frame with the same arithmetic
(``kinematic_global.KinematicGlobalTracker``): the headset's translation is
replaced by one the legs account for -- per frame the lowest foot joint is
put on ``--ground-z`` (default 0) and the foot joint that moved least is held
still horizontally.  Without it the published pelvis height is wherever the
headset's origin happens to be (the floor sits a metre or more below it), and
the feet slide.  It is a rigid per-frame shift of all 24 joints, applied in
the robot frame after facing alignment, so relative positions and every
rotation are the device's; with ``--smpl-fk`` the device's own feet witness
contact (the FK feet slide with the bone-length mismatch) and only the floor
is taken from the FK skeleton.  The stats line reports how often a still foot
was found.  A lost-and-recovered input does not reset it: the next frame is
treated as adjacent to the last one, so the published body stays continuous.

``--viz`` (any source) opens a MuJoCo viewer beside the publisher showing the
window's target frame as deploy receives it: the 14-link H-prime with bones,
the five wire points in orange with orientation triads, the window's other four
frames faded, the pelvis' ground path and the world origin.  ``--viz-z-offset``
lifts only the drawing (a raw PICO stream sits under the floor); closing the
window stops the drawing, never the stream.
"""

from __future__ import annotations

import argparse
from collections import deque
from ipaddress import IPv4Address
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import yaml


from deploy.scripts.mocap_zmq_streamer import (
    AxisStudioStream,
    _compute_bvh_fk,
    _compute_index_triggers,
    _send_skeleton,
    reset_hand_rest_baselines,
)
from deploy.utils.teleop.hand_retargeter import DexHandRetargeter
from deploy.utils.motion_lib.human_scaled import HUMAN_SCALED_SCHEMA_VERSION
from deploy.utils.teleop.constants import BVH_JOINT_NAMES
from deploy.utils.teleop.h_prime_viz import (
    TRAIL_MAX,
    HPrimeFrame,
    HPrimeViewer,
    floor_hint,
)
from deploy.utils.teleop.kinematic_global import PICO_FOOT_JOINTS, KinematicGlobalTracker
from deploy.utils.teleop.pico_body import (
    DEFAULT_PICO_FRAME,
    PICO_FRAME_TRANSFORMS,
    body_forward_yaw,
    chirality_sign,
    pico_frame_to_robot,
    pico_global_to_soma_global,
    pico_rest_offsets,
    split_body_poses,
    validate_pico_profile_against_config,
)
from deploy.utils.teleop.pico_body_source import build_source, countdown
from deploy.utils.teleop.control_client import DEFAULT_CONTROL_ENDPOINT
from deploy.utils.teleop.pico_smpl_fk import smpl_fk_positions
from deploy.utils.teleop.sparse_human import (
    H_PRIME_LINK_NAMES,
    HumanToHPrimeMapper,
    SparseCausalWindow,
    SparseV5WindowPublisher,
    select_h_prime_vr5,
)
from deploy.utils.teleop.sparse_human_calibration import (
    validate_pns_root_scale_reference,
    validate_pico_root_scale_reference,
    profile_from_axis_samples,
    validate_profile_against_config,
)
from deploy.utils.teleop.zmq.zmq_planner_sender import pack_pose_message

TARGET_FPS = 50.0

# Seconds the operator gets to settle before the live startup validation reads
# the skeleton -- the same 3-beat countdown every PICO tool uses.
PICO_LIVE_COUNTDOWN_S = 3

# Per-source flags are declared with ``default=None`` so parse_args can tell
# "explicitly set" from "defaulted" when validating --source combinations; the
# effective defaults live here and are resolved at the top of the matching run
# function. The profile-check trio is shared by the two mocap-suit sources, so
_SKELETON_CHECK_DEFAULTS = {
    "skeleton_match_tolerance_cm": 1.0,
    "skeleton_match_mean_tolerance_cm": 0.25,
    "skeleton_profile_check_frames": 25,
}
_AXIS_FLAG_DEFAULTS = {
    "facing_direction": "Mujoco",
    "udp_port": 7012,
    "source_ip": "",
    **_SKELETON_CHECK_DEFAULTS,
}
_PICO_FLAG_DEFAULTS = {
    "smpl_fk": True,
    "pico_input": "live",
    "pico_npz": "",
    "pico_speed": 1.0,
    "pico_synthetic_fps": 72.0,
    "pico_frame": DEFAULT_PICO_FRAME,
    "stale_warn_s": 0.3,
    "stale_timeout_s": 3.0,
    "startup_frames": 25,
}


def _resolve_source_defaults(args: argparse.Namespace, defaults: dict) -> None:
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def save_h_prime_record(
    path: Path,
    positions: list[np.ndarray],
    quaternions_xyzw: list[np.ndarray],
    *,
    fps: float,
) -> None:
    """Write a replay-compatible full 14-link H-prime PKL atomically."""
    if not positions:
        print(f"[Sparse Human] No H-prime frames captured; not writing {path}")
        return
    position = np.stack(positions).astype(np.float32, copy=False)
    quaternion = np.stack(quaternions_xyzw).astype(np.float32, copy=False)
    if position.shape[1:] != (14, 3) or quaternion.shape != (len(position), 14, 4):
        raise ValueError(
            f"Invalid recorded H-prime shapes: position={position.shape}, "
            f"quaternion={quaternion.shape}"
        )
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError("Recorded H-prime data contains NaN or Inf")

    fps_value: int | float = int(fps) if float(fps).is_integer() else float(fps)
    payload = {
        "schema_version": HUMAN_SCALED_SCHEMA_VERSION,
        "fps": fps_value,
        "coordinate_frame": "global",
        "rotation_representation": "quaternion",
        "quaternion_component_order": ["x", "y", "z", "w"],
        "source_frame_interval": 1,
        "ik_target_link_names": np.asarray(H_PRIME_LINK_NAMES),
        "ik_target_pos": position,
        "ik_target_quat_xyzw": quaternion,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent, delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        joblib.dump(payload, temporary_path, compress=True)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    print(f"[Sparse Human] Recorded {len(position)} H-prime frames to {path}")


class _LiveViz:
    """``--viz`` for a live stream: draw the published window's target frame.

    The last five 14-link H-prime frames are kept in lockstep with the causal
    window, so the figure drawn is the same frame as the large orange wire
    points -- slot 1 of the window, the policy's current target -- and the
    window's other four frames are the faded dots, exactly as the replay's
    ``--viz`` shows them. Closing the window stops the drawing, never the
    stream. ``viewer`` is injectable for tests; by default a display-only
    ``HPrimeViewer`` (no keys) is opened.
    """

    def __init__(
        self, z_offset: float, tag: str, *, published_fix: str | None = None, viewer=None
    ) -> None:
        self.viewer = viewer if viewer is not None else HPrimeViewer(z_offset, controls={})
        self.z_offset = float(z_offset)
        self.tag = tag
        self.published_fix = published_fix
        self.h_prime: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=5)
        self.trail: deque[np.ndarray] = deque(maxlen=TRAIL_MAX)
        self.hinted = False

    def push(self, position_14: np.ndarray, quaternion_xyzw_14: np.ndarray, *, fresh: bool = True) -> None:
        """Record the H-prime frame that just entered the causal window."""
        self.h_prime.append(
            (
                np.asarray(position_14, dtype=np.float32).copy(),
                np.asarray(quaternion_xyzw_14, dtype=np.float32).copy(),
            )
        )
        if fresh:  # a held frame repeats the pelvis; the trail is the path, not the ticks
            self.trail.append(np.asarray(position_14[0, :2], dtype=np.float64).copy())

    def draw(self, position_window: np.ndarray, quaternion_window: np.ndarray) -> bool:
        """Draw the window just published; False once the window has been closed."""
        if not self.viewer.is_running():
            print(f"{self.tag} viewer closed; streaming continues")
            self.viewer.close()
            return False
        if len(self.h_prime) < 5:
            return True
        h_prime_position, _ = self.h_prime[1]
        if not self.hinted:
            hint = floor_hint(
                float(h_prime_position[:, 2].min()), self.z_offset, published_fix=self.published_fix
            )
            if hint:
                print(f"{self.tag} {hint}")
            self.hinted = True
        self.viewer.draw(
            HPrimeFrame(
                h_prime_position=h_prime_position,
                wire_position=position_window[1],
                wire_quaternion_wxyz=quaternion_window[1],
                window_positions=position_window[[0, 2, 3, 4]],
                trail_xy=np.asarray(self.trail) if self.trail else None,
            )
        )
        return True

    def close(self) -> None:
        self.viewer.close()


def _open_live_viz(args: argparse.Namespace, tag: str, *, published_fix: str | None) -> _LiveViz | None:
    if not args.viz:
        return None
    viz = _LiveViz(args.viz_z_offset, tag, published_fix=published_fix)
    print(
        f"{tag} --viz: MuJoCo view of the published H-prime at its global position "
        "(orange = the five wire points; closing the window does not stop the stream)"
        + (
            f"; drawing lifted by --viz-z-offset {args.viz_z_offset:g} m (wire untouched)"
            if args.viz_z_offset
            else ""
        )
    )
    return viz


def _run_axis(args: argparse.Namespace) -> None:
    _resolve_source_defaults(args, _AXIS_FLAG_DEFAULTS)
    mapper = HumanToHPrimeMapper.from_json(
        args.scaler_config, model_height=args.model_height
    )
    validate_pns_root_scale_reference(mapper.config)
    profile_metadata = mapper.config.get("source_skeleton", {})
    if (
        isinstance(profile_metadata, dict)
        and str(profile_metadata.get("schema", "")) == "pico_smpl_24_v1"
    ):
        # Without this gate a PICO config streams garbage silently: it has no
        # facing_direction (the check below passes vacuously) and no
        # nonroot_bone_lengths_cm (so the live profile check never runs).
        raise ValueError(
            f"Scaler config {args.scaler_config} was calibrated from PICO body "
            "tracking (generate_pico_scaler_config.py); run with --source pico. "
            "PICO and Noitom scalers encode different source skeletons and are "
            "not interchangeable."
        )
    calibrated_facing = (
        profile_metadata.get("facing_direction")
        if isinstance(profile_metadata, dict)
        else None
    )
    if calibrated_facing is not None and calibrated_facing != args.facing_direction:
        raise ValueError(
            "Live facing direction does not match the generated scaler profile: "
            f"config={calibrated_facing}, sender={args.facing_direction}"
        )
    publisher = SparseV5WindowPublisher(
        socket=getattr(args, "_shared_publisher", None),
        port=args.zmq_port, bind_ip=str(args.zmq_bind_ip),
        topic=args.zmq_topic, settle_seconds=args.zmq_settle
    )
    stream = AxisStudioStream(udp_port=args.udp_port, source_ip=args.source_ip)
    viz = _open_live_viz(args, "[Sparse Human]", published_fix=None)
    # Built before touching the network so a missing dex_retargeting package /
    # Revo2 URDF aborts startup instead of surfacing mid-session.
    hand_retargeter = (
        DexHandRetargeter(dex_type=args.dex_type, scale_multiplier=args.dex_scale)
        if args.full_hand
        else None
    )
    causal_window = SparseCausalWindow()
    left_hand_window: deque[np.ndarray] = deque(maxlen=5)
    right_hand_window: deque[np.ndarray] = deque(maxlen=5)
    recorded_positions: list[np.ndarray] = []
    recorded_quaternions: list[np.ndarray] = []

    frame_period = 1.0 / args.target_fps
    next_frame_time = 0.0
    frame_index = 0
    total_sent_count = 0
    stats_sent_count = 0
    stats_frame_count = 0
    stats_started_at = time.monotonic()
    profile_check_frames: list[np.ndarray] = []
    joint_order_checked = False
    has_embedded_profile = isinstance(mapper.config.get("source_skeleton"), dict) and (
        "nonroot_bone_lengths_cm" in mapper.config["source_skeleton"]
    )
    profile_checked = args.skip_skeleton_profile_check or not has_embedded_profile

    print(
        f"[Sparse Human] scaler={args.scaler_config}, scale_mode={mapper.scale_mode}, "
        f"model_height={mapper.model_height:g}, facing={args.facing_direction}"
    )
    print(
        f"[Sparse Human] publishing protocol v5 on tcp://{args.zmq_bind_ip}:{args.zmq_port}, "
        f"topic={args.zmq_topic!r}, target_fps={args.target_fps:g}"
    )
    print(
        "[Sparse Human] Revo2 control: "
        + (
            "full-hand 6-DOF per hand via dex-retargeting "
            f"({args.dex_type}, scale x{args.dex_scale:g})"
            if args.full_hand
            else "left/right grasp trigger"
        )
    )
    if args.record_skeleton:
        print(
            "[Sparse Human] --record-skeleton enabled: publishing raw 59-joint BVH skeleton "
            "(noitom_skeleton_position / noitom_skeleton_rotation) on topic 'skeleton'"
        )
    readiness_announced = False
    source_sequence = 0
    source_sample_time = None
    last_axis_sample = None
    print("[Sparse Human] Waiting for Axis Studio data; first packet needs 5 frames")

    try:
        reset_hand_rest_baselines()
        stream.start()
        while True:
            if stream.poll():
                source_sequence += 1
                source_sample_time = time.monotonic()
                if last_axis_sample is not None and source_sample_time - last_axis_sample > 0.25:
                    causal_window.clear()
                    left_hand_window.clear()
                    right_hand_window.clear()
                last_axis_sample = source_sample_time
            skeleton = stream.get_skeleton()
            if skeleton is None or source_sample_time is None:
                time.sleep(0.001)
                continue

            now = time.monotonic()
            if next_frame_time == 0.0:
                next_frame_time = now
            if now < next_frame_time:
                time.sleep(min(next_frame_time - now, 0.001))
                continue
            next_frame_time += frame_period
            if next_frame_time <= now:
                next_frame_time = now + frame_period

            local_position, local_quaternion_wxyz = skeleton
            if not joint_order_checked:
                joint_names = stream.get_joint_names()
                if joint_names is None:
                    continue
                if joint_names != tuple(BVH_JOINT_NAMES):
                    raise ValueError(
                        "Axis joint order does not match the expected PNS 59-joint order: "
                        f"{list(joint_names)}"
                    )
                joint_order_checked = True

            if not profile_checked:
                profile_check_frames.append(local_position.copy())
                if len(profile_check_frames) < args.skeleton_profile_check_frames:
                    continue
                live_profile = profile_from_axis_samples(
                    np.stack(profile_check_frames),
                    joint_names=BVH_JOINT_NAMES,
                    source=f"AxisStudio/MocapApi udp:{args.udp_port}",
                    max_allowed_nonroot_std_cm=args.skeleton_match_tolerance_cm,
                )
                validate_profile_against_config(
                    live_profile,
                    mapper.config,
                    max_abs_diff_cm=args.skeleton_match_tolerance_cm,
                    max_mean_diff_cm=args.skeleton_match_mean_tolerance_cm,
                )
                profile_checked = True
                print(
                    "[Sparse Human] Axis avatar matches scaler operator profile "
                    f"(frames={args.skeleton_profile_check_frames}, "
                    f"max_tolerance={args.skeleton_match_tolerance_cm:g} cm, "
                    f"mean_tolerance={args.skeleton_match_mean_tolerance_cm:g} cm)"
                )

            # Record-only side channel, published from the same frame the
            # H-prime mapping below consumes. It rides its own 'skeleton'
            # topic, which the C++ deploy never subscribes to, so it cannot
            # reach the control path or disturb the protocol-v5 pose stream.
            if args.record_skeleton:
                _send_skeleton(publisher.socket, local_position, local_quaternion_wxyz)

            world_position, world_rotation = _compute_bvh_fk(
                local_position, local_quaternion_wxyz
            )
            left_trigger, right_trigger = _compute_index_triggers(world_rotation)
            if args.full_hand:
                left_hand, right_hand = hand_retargeter.compute(
                    world_position, world_rotation
                )
                left_hand_window.append(left_hand)
                right_hand_window.append(right_hand)

            position_14, quaternion_xyzw_14 = mapper.map_axis_frame(
                local_position,
                local_quaternion_wxyz,
                facing_direction=args.facing_direction,
            )
            if args.record_out is not None:
                recorded_positions.append(position_14.copy())
                recorded_quaternions.append(quaternion_xyzw_14.copy())
            if viz is not None:
                viz.push(position_14, quaternion_xyzw_14)

            position_vr5, quaternion_wxyz_vr5 = select_h_prime_vr5(
                position_14, quaternion_xyzw_14
            )
            causal_window.append(position_vr5, quaternion_wxyz_vr5, frame_index,
                                 source_sequence=source_sequence, sample_time=source_sample_time)
            frame_index += 1
            stats_frame_count += 1

            if causal_window.ready:
                if not readiness_announced:
                    print("[PNL Sparse] checks passed; building five-frame live windows", flush=True)
                    readiness_announced = True
                position_window, quaternion_window, frame_indices = causal_window.arrays()
                publisher.send(
                    position_window,
                    quaternion_window,
                    frame_indices,
                    timing=causal_window.timing(),
                    left_trigger=left_trigger,
                    right_trigger=right_trigger,
                    left_hand_revo2=(
                        np.stack(left_hand_window).astype(np.float32, copy=False)
                        if args.full_hand
                        else None
                    ),
                    right_hand_revo2=(
                        np.stack(right_hand_window).astype(np.float32, copy=False)
                        if args.full_hand
                        else None
                    ),
                )
                total_sent_count += 1
                stats_sent_count += 1
                if total_sent_count == 1:
                    # The oldest frame anchors the window; the target is the next one.
                    latency_ms = (len(frame_indices) - 2) * frame_period * 1000.0
                    print(
                        "[Sparse Human] First complete live window sent: "
                        f"frames={frame_indices.tolist()}, causal_delay={latency_ms:.1f} ms"
                    )
                if viz is not None and not viz.draw(position_window, quaternion_window):
                    viz = None

            elapsed = now - stats_started_at
            if elapsed >= 2.0:
                print(
                    f"[Sparse Human] input_rate={stats_frame_count / elapsed:.1f} Hz, "
                    f"send_rate={stats_sent_count / elapsed:.1f} msg/s, "
                    f"latest_frame={frame_index - 1}, "
                    f"revo_trigger=L{left_trigger:.2f}/R{right_trigger:.2f}"
                )
                stats_started_at = now
                stats_frame_count = 0
                stats_sent_count = 0
    except KeyboardInterrupt:
        print("\n[Sparse Human] Interrupted by user")
    finally:
        stream.stop()
        publisher.close()
        if viz is not None:
            viz.close()
        if args.record_out is not None:
            save_h_prime_record(
                args.record_out,
                recorded_positions,
                recorded_quaternions,
                fps=args.target_fps,
            )




def _send_pico_skeleton(
    sock, positions: np.ndarray, quaternions_xyzw: np.ndarray
) -> None:
    """Publish the raw PICO body frame for run_data_exporter (--record-skeleton).

    The PICO counterpart of ``mocap_zmq_streamer._send_skeleton``: the 24
    global joint poses exactly as ``get_body_joints_pose`` delivered them, in
    the headset's device world frame — before the ``--pico-frame`` rotation,
    the world-yaw alignment and the SOMA/H-prime mapping. Only the quaternion
    component order changes, from the SDK's xyzw to the dataset-wide wxyz, so
    the columns read like every other rotation column in the dataset. Its own
    'skeleton' topic keeps the C++ deploy (which only subscribes to 'pose')
    untouched; a record-only channel needs just the latest single frame.
    """
    quaternions_xyzw = np.asarray(quaternions_xyzw, dtype=np.float32)
    quaternions_wxyz = np.concatenate(
        [quaternions_xyzw[:, 3:4], quaternions_xyzw[:, :3]], axis=1
    )
    sock.send(
        pack_pose_message(
            {
                "pico_skeleton_position": np.ascontiguousarray(positions, dtype=np.float32),
                "pico_skeleton_rotation": np.ascontiguousarray(quaternions_wxyz),
            },
            topic="skeleton",
            version=3,
        )
    )


def _pico_startup_checks(
    frames: list[np.ndarray],
    quaternion_frames: list[np.ndarray],
    args: argparse.Namespace,
    mapper: HumanToHPrimeMapper,
) -> float:
    """Validate the incoming PICO skeleton and return the world yaw to apply.

    Runs once, on the first ``--startup-frames`` device frames, before anything is
    published. Everything here is cheap and catches a class of fault that is
    otherwise invisible until the robot moves the wrong limb.
    """
    positions = np.asarray(frames)
    quaternions = np.asarray(quaternion_frames)

    # 1. Handedness. A mirrored stream still looks like a person, so nothing
    #    downstream would flag it -- but H-prime targets name specific left/right
    #    limbs, so the robot would use the wrong arm. Refuse to publish.
    chirality = float(np.median([chirality_sign(p) for p in positions]))
    if chirality <= 0.0:
        raise RuntimeError(
            f"PICO skeleton is left-handed (chirality {chirality:+.5f}; left x up must "
            "equal forward). Publishing it would drive the robot's opposite limbs. "
            "Check the --pico-frame convention against the SDK's actual output."
        )
    print(f"[PICO Sparse] chirality {chirality:+.5f} (right-handed)")

    # 2. Bone geometry vs. the calibrated profile, the analogue of the Axis
    #    streamer's live bone-length check.
    if not args.skip_skeleton_profile_check:
        try:
            offsets, _ = pico_rest_offsets(
                positions, quaternions, max_allowed_nonroot_std_m=1.0
            )
            report = validate_pico_profile_against_config(offsets, mapper.config)
        except ValueError as error:
            raise RuntimeError(f"PICO profile check failed: {error}") from error
        if not report["ok"]:
            raise RuntimeError(
                "Live PICO skeleton does not match the scaler profile "
                f"(max {report['max_abs_diff_m'] * 100:.1f} cm at {report['worst_joint']}, "
                f"mean {report['mean_abs_diff_m'] * 100:.2f} cm). "
                "This scaler was calibrated for a different operator; regenerate it with "
                "generate_pico_scaler_config.py, or pass --skip-skeleton-profile-check."
            )
        print(
            f"[PICO Sparse] profile matches (max {report['max_abs_diff_m'] * 100:.2f} cm "
            f"at {report['worst_joint']})"
        )

    # 3. Heading. In the deploy's default relocate frame heading_alignment is
    #    identity until the operator presses q/e, so unlike the 3-point path the
    #    streamer's world yaw is a real control input rather than a free constant.
    if args.world_yaw_deg is not None:
        world_yaw = float(np.radians(args.world_yaw_deg))
        print(f"[PICO Sparse] world yaw fixed at {args.world_yaw_deg:+.1f} deg")
        return world_yaw
    if args.no_align_yaw:
        print("[PICO Sparse] world yaw 0.0 deg (alignment disabled)")
        return 0.0
    robot_positions = [
        pico_frame_to_robot(p, q, transform=args.pico_frame)[0]
        for p, q in zip(positions, quaternions)
    ]
    measured = float(np.median([body_forward_yaw(p) for p in robot_positions]))
    print(
        f"[PICO Sparse] operator faced {np.degrees(measured):+.1f} deg; "
        f"applying {np.degrees(-measured):+.1f} deg so forward is robot +X"
    )
    return -measured


def _pico_pose_publication_allowed(buttons, *, body_ready: bool) -> bool:
    if buttons is None:
        return True
    # Validation must progress while publication is closed, so A can become ready.
    buttons.set_ready(body_ready)
    return buttons.pose_publication_allowed


def _run_pico(args: argparse.Namespace) -> None:
    _resolve_source_defaults(args, _PICO_FLAG_DEFAULTS)
    mapper = HumanToHPrimeMapper.from_json(
        args.scaler_config, model_height=args.model_height
    )
    validate_pico_root_scale_reference(mapper.config)
    metadata = mapper.config.get("source_skeleton") or {}
    schema = str(metadata.get("schema", "")) if isinstance(metadata, dict) else ""
    if schema != "pico_smpl_24_v1":
        raise ValueError(
            f"Scaler config {args.scaler_config} is not a PICO profile "
            f"(source_skeleton.schema={schema!r}). PICO and Noitom scalers encode "
            "different source skeletons and are not interchangeable; generate one with "
            "deploy/scripts/generate_pico_scaler_config.py."
        )
    calibrated_frame = metadata.get("pico_frame")
    if calibrated_frame and calibrated_frame != args.pico_frame:
        raise ValueError(
            "Live frame convention does not match the scaler profile: "
            f"config={calibrated_frame}, sender={args.pico_frame}"
        )
    # A profile calibrated on the SMPL-FK skeleton has SMPL bone lengths; one
    # calibrated on raw device positions has the operator's. Scaling the other
    # kind of skeleton with it is silently wrong, so the two must agree.
    calibrated_smpl_fk = bool(metadata.get("smpl_fk", False))
    if calibrated_smpl_fk != bool(args.smpl_fk):
        raise ValueError(
            f"Scaler config {args.scaler_config} was calibrated "
            + ("on the SMPL-FK skeleton; drop --no-smpl-fk (SMPL-FK is the default)"
               if calibrated_smpl_fk
               else "on raw device positions (generate_pico_scaler_config.py "
               "--no-smpl-fk); run with --no-smpl-fk, or recalibrate with the "
               "generator's SMPL-FK default")
        )

    source = build_source(
        args.pico_input,
        npz=args.pico_npz or None,
        loop=args.pico_loop,
        speed=args.pico_speed,
        synthetic_fps=args.pico_synthetic_fps,
        start_robotics_service=not args.no_start_robotics_service,
        read_triggers=not args.no_triggers,
    )
    buttons = (source.enable_buttons(args.control_endpoint or DEFAULT_CONTROL_ENDPOINT, hybrid=args.hybrid_controls)
               if args.pico_input == "live" else None)
    # No shared socket here, unlike the two suit sources: --hand pico is refused
    # with --source pico, so this path never has one to reuse.
    publisher = SparseV5WindowPublisher(
        port=args.zmq_port, bind_ip=str(args.zmq_bind_ip),
        topic=args.zmq_topic, settle_seconds=args.zmq_settle
    )
    viz = _open_live_viz(
        args,
        "[PICO Sparse]",
        published_fix="--kinematic-global stands the published skeleton on the floor",
    )
    causal_window = SparseCausalWindow()
    recorded_positions: list[np.ndarray] = []
    recorded_quaternions: list[np.ndarray] = []
    # --kinematic-global: the streaming twin of the replay's constraint. The
    # tracker never resets -- after a lost/recovered input (or the re-run of
    # the startup checks that follows it) the next frame is treated as adjacent
    # to the last one seen, so the published body stays continuous instead of
    # jumping with the device's re-created world frame.
    tracker = (
        KinematicGlobalTracker(contact_joints=PICO_FOOT_JOINTS, ground_z=args.ground_z)
        if args.kinematic_global
        else None
    )
    kinematic_steps = 0
    kinematic_still = 0

    frame_period = 1.0 / args.target_fps
    next_frame_time = 0.0
    frame_index = 0
    total_sent_count = 0
    stats_sent_count = 0
    stats_frame_count = 0
    stats_held_count = 0
    stats_started_at = time.monotonic()

    startup_positions: list[np.ndarray] = []
    startup_quaternions: list[np.ndarray] = []
    startup_stamps: set[int] = set()
    world_yaw = 0.0
    checks_done = False
    # Only a live operator needs time to settle; npz/synthetic replays are
    # already in position on frame one.
    countdown_pending = args.pico_input == "live"

    last_stamp_ns: int | None = None
    last_vr5: tuple[np.ndarray, np.ndarray] | None = None
    last_h_prime: tuple[np.ndarray, np.ndarray] | None = None
    stamp_dt_s: float | None = None
    last_fresh_monotonic = 0.0
    lost = False
    warned_stale_at = 0.0

    print(f"[PICO Sparse] source: {source.describe()}")
    print(
        f"[PICO Sparse] scaler={args.scaler_config}, scale_mode={mapper.scale_mode}, "
        f"model_height={mapper.model_height:g}, frame={args.pico_frame}"
    )
    if args.smpl_fk:
        print(
            "[PICO Sparse] smpl-fk (default; --no-smpl-fk opts out): joint positions "
            "rebuilt by FK on the SMPL rest "
            "skeleton from the device's rotations (device positions discarded except "
            "the root); --record-skeleton still records the raw device frame"
        )
    if tracker is not None:
        print(
            "[PICO Sparse] --kinematic-global: global position from the operator's own "
            f"feet -- lowest foot joint held on z={args.ground_z:g}, least-moving foot "
            "joint held still horizontally; a rigid per-frame shift of all joints"
            + (
                " (contact witnessed by the device feet, the FK feet only set the floor)"
                if args.smpl_fk
                else ""
            )
        )
    print(
        f"[PICO Sparse] publishing protocol v5 on tcp://{args.zmq_bind_ip}:{args.zmq_port}, "
        f"topic={args.zmq_topic!r}, target_fps={args.target_fps:g}"
    )
    print(
        "[PICO Sparse] Revo2 control: "
        + ("disabled" if args.no_triggers else "left/right grasp trigger")
        + " (PICO has no finger joints, so no 6-DOF full-hand stream)"
    )
    if args.record_skeleton:
        print(
            "[PICO Sparse] --record-skeleton enabled: publishing the raw 24-joint device "
            "frame (pico_skeleton_position / pico_skeleton_rotation) on topic 'skeleton'"
        )
    print(f"[PICO Sparse] validating the first {args.startup_frames} frames before publishing")

    try:
        source.start()
        while True:
            frame = source.latest()
            if frame is None:
                if buttons is not None:
                    buttons.set_ready(False)
                time.sleep(0.001)
                continue

            # --- startup validation, before anything is published. Runs again
            # after a lost/recovered input: an XRT app restart re-creates the
            # device's world frame, so the measured yaw alignment is void. ----
            if not checks_done:
                if buttons is not None:
                    buttons.set_ready(False)
                if countdown_pending:
                    print(
                        "[PICO Sparse] body tracking is live -- stand still facing "
                        "your forward direction while the startup checks run"
                    )
                    countdown(
                        PICO_LIVE_COUNTDOWN_S, template="[PICO Sparse] validating in {n}…"
                    )
                    countdown_pending = False
                    continue
                if frame.body_timestamp_ns not in startup_stamps:
                    startup_stamps.add(frame.body_timestamp_ns)
                    position, quaternion = split_body_poses(frame.body_poses)
                    if args.smpl_fk:
                        position = smpl_fk_positions(position, quaternion)
                    startup_positions.append(position)
                    startup_quaternions.append(quaternion)
                if len(startup_positions) < args.startup_frames:
                    time.sleep(0.002)
                    continue
                world_yaw = _pico_startup_checks(
                    startup_positions, startup_quaternions, args, mapper
                )
                checks_done = True
                # Force a remap of the next frame: a held last_vr5 would carry
                # the previous validation round's world yaw.
                last_stamp_ns = None
                last_vr5 = None
                last_fresh_monotonic = time.monotonic()
                print("[PICO Sparse] checks passed; building five-frame live windows"
                      + ("; pose publication waits for managed control and A" if buttons else ""))

            now = time.monotonic()
            if next_frame_time == 0.0:
                next_frame_time = now
                last_fresh_monotonic = now
            if now < next_frame_time:
                time.sleep(min(next_frame_time - now, 0.001))
                continue
            next_frame_time += frame_period
            if next_frame_time <= now:
                next_frame_time = now + frame_period

            # --- freshness, measured from the body clock ----------------------
            # is_body_data_available() latches true forever, so it cannot report a
            # stall; a stalled timestamp is the only honest signal.
            if last_stamp_ns is not None and frame.body_timestamp_ns < last_stamp_ns:
                lost = True
                causal_window.clear()
                if buttons is not None:
                    buttons.set_ready(False)
            fresh = frame.body_timestamp_ns != last_stamp_ns
            if fresh:
                stamp_dt_s = (
                    (frame.body_timestamp_ns - last_stamp_ns) * 1e-9
                    if last_stamp_ns is not None
                    else None
                )
                last_stamp_ns = frame.body_timestamp_ns
                last_fresh_monotonic = now
                if lost:
                    # Do not resume blind: whatever killed the input (usually an
                    # XRT app restart) may have re-created the device's world
                    # frame, so redo the whole startup validation first.
                    print("[PICO Sparse] input recovered; re-validating before resuming")
                    lost = False
                    checks_done = False
                    countdown_pending = args.pico_input == "live"
                    startup_positions.clear()
                    startup_quaternions.clear()
                    startup_stamps.clear()
                    if buttons is not None:
                        buttons.set_ready(False)
                    continue
            stale_for = now - last_fresh_monotonic
            if buttons is not None and stale_for > args.stale_warn_s:
                buttons.set_ready(False)

            if stale_for > args.stale_timeout_s:
                if not lost:
                    print(
                        f"[PICO Sparse] input lost ({stale_for:.1f}s without a new body "
                        "frame); holding publication until it returns (restarting the "
                        "XRT app on the headset is fine -- the stream re-validates; "
                        "live PICO requires release A/B and a new A press)"
                    )
                    lost = True
                    causal_window = SparseCausalWindow()
                continue
            if stale_for > args.stale_warn_s and now - warned_stale_at > 1.0:
                print(f"[PICO Sparse] input stale for {stale_for * 1000:.0f} ms; holding last pose")
                warned_stale_at = now

            # --- map, or reuse the previous mapping while the device is stalled -
            if fresh or last_vr5 is None:
                position, quaternion = split_body_poses(frame.body_poses)
                # Record-only side channel, from the same device frame the
                # H-prime mapping below consumes. Only on a fresh frame: a held
                # pose re-sent here would read as live skeleton data in the
                # dataset, hiding the stall the pose stream is bridging.
                if args.record_skeleton and fresh:
                    _send_pico_skeleton(publisher.socket, position, quaternion)
                # --smpl-fk: from here on the skeleton is the SMPL body posed by
                # the device's rotations; everything downstream (frame
                # conversion, SOMA selection, scaling) sees SMPL bone lengths.
                # The device's own positions are kept: under --kinematic-global
                # they are the feet that witness contact.
                device_position = position
                if args.smpl_fk:
                    position = smpl_fk_positions(position, quaternion)
                robot_position, robot_quaternion = pico_frame_to_robot(
                    position, quaternion, transform=args.pico_frame, world_yaw_rad=world_yaw
                )
                if tracker is not None:
                    # Same place, same math as the replay: a rigid shift of all
                    # 24 joints in the yaw-aligned robot frame. With --smpl-fk
                    # the FK feet slide along the stance leg's rotation by the
                    # bone-length mismatch, so the device feet witness contact.
                    reference = None
                    if args.smpl_fk:
                        reference = pico_frame_to_robot(
                            device_position,
                            quaternion,
                            transform=args.pico_frame,
                            world_yaw_rad=world_yaw,
                        )[0]
                    steps_before = tracker.steps
                    robot_position = robot_position + tracker.update(
                        robot_position, motion_reference=reference
                    )
                    if tracker.steps > steps_before and stamp_dt_s:
                        kinematic_steps += 1
                        if tracker.last_contact_displacement / stamp_dt_s <= 0.3:
                            kinematic_still += 1
                position_by_name, quaternion_by_name = pico_global_to_soma_global(
                    robot_position, robot_quaternion
                )
                position_14, quaternion_xyzw_14 = mapper.map_global_pose(
                    position_by_name, quaternion_by_name
                )
                if args.record_out is not None:
                    recorded_positions.append(position_14.copy())
                    recorded_quaternions.append(quaternion_xyzw_14.copy())
                last_vr5 = select_h_prime_vr5(position_14, quaternion_xyzw_14)
                last_h_prime = (position_14, quaternion_xyzw_14)
            else:
                stats_held_count += 1

            position_vr5, quaternion_wxyz_vr5 = last_vr5

            # frame_index must never skip: the receiver requires strict +1 within a
            # packet, and SparseCausalWindow refuses a gap outright. One tick is one
            # index, whether or not the device produced a new sample.
            causal_window.append(position_vr5, quaternion_wxyz_vr5, frame_index,
                                 source_sequence=frame.body_timestamp_ns, sample_time=frame.received_monotonic)
            if viz is not None and last_h_prime is not None:
                viz.push(*last_h_prime, fresh=fresh)
            frame_index += 1
            stats_frame_count += 1

            if causal_window.ready and _pico_pose_publication_allowed(
                    buttons, body_ready=stale_for <= args.stale_warn_s):
                position_window, quaternion_window, frame_indices = causal_window.arrays()
                publisher.send(
                    position_window,
                    quaternion_window,
                    frame_indices,
                    timing=causal_window.timing(),
                    left_trigger=None if args.no_triggers else frame.left_trigger,
                    right_trigger=None if args.no_triggers else frame.right_trigger,
                )
                total_sent_count += 1
                stats_sent_count += 1
                if total_sent_count == 1:
                    # The oldest frame anchors the window; the target is the next one.
                    latency_ms = (len(frame_indices) - 2) * frame_period * 1000.0
                    print(
                        "[PICO Sparse] First complete live window sent: "
                        f"frames={frame_indices.tolist()}, causal_delay={latency_ms:.1f} ms"
                    )
                if viz is not None and not viz.draw(position_window, quaternion_window):
                    viz = None

            elapsed = now - stats_started_at
            if elapsed >= 2.0:
                print(
                    f"[PICO Sparse] send_rate={stats_sent_count / elapsed:.1f} msg/s, "
                    f"held={stats_held_count}/{stats_frame_count} frames, "
                    f"latest_frame={frame_index - 1}, "
                    f"trigger=L{frame.left_trigger:.2f}/R{frame.right_trigger:.2f}"
                    + (
                        # steps whose anchored foot moved > 0.3 m/s had no still
                        # foot to anchor (PICO's legs gliding with the head)
                        f", still_foot={100 * kinematic_still / max(kinematic_steps, 1):.0f}%"
                        if tracker is not None
                        else ""
                    )
                )
                stats_started_at = now
                stats_frame_count = 0
                stats_sent_count = 0
                stats_held_count = 0
                kinematic_steps = 0
                kinematic_still = 0
    except KeyboardInterrupt:
        print("\n[PICO Sparse] Interrupted by user")
    finally:
        source.stop()
        publisher.close()
        if viz is not None:
            viz.close()
        if args.record_out is not None and recorded_positions:
            save_h_prime_record(
                args.record_out,
                recorded_positions,
                recorded_quaternions,
                fps=args.target_fps,
            )


def run(args: argparse.Namespace) -> None:
    hand = None
    try:
        if args.hand == "pico":
            from deploy.utils.teleop.pico_hand import PicoHandPublisher
            hand = PicoHandPublisher(args.zmq_port, args.hand_hz, args.hand_timeout_s,
                                     bind_ip=str(args.zmq_bind_ip))
            hand.start()
            args._shared_publisher = hand
            print(f"[PICO hand] publishing hand @ {args.zmq_bind_ip}:{args.zmq_port}")
        if args.source == "pico":
            _run_pico(args)
        else:
            _run_axis(args)
    finally:
        if hand is not None:
            hand.stop()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("axis", "pico"),
        default="axis",
        help="skeleton source: Noitom/Axis suit or PICO "
        "headset body tracking (default: axis)",
    )
    parser.add_argument(
        "--scaler-config",
        type=Path,
        required=True,
        help="operator scaler JSON: generate_mocap_scaler_config.py for --source axis, "
        "generate_pico_scaler_config.py for --source pico",
    )
    parser.add_argument(
        "--model-height",
        type=float,
        default=None,
        help="retarget model_height; default: scaler model_height_override or SOMA default 1.70",
    )
    parser.add_argument("--zmq-bind-ip", type=IPv4Address, default="0.0.0.0",
                        help="Local IPv4 address for pose PUB (standalone default: all interfaces)")
    parser.add_argument("--zmq-port", type=int, default=5556)
    parser.add_argument("--zmq-topic", default="pose")
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument(
        "--zmq-settle",
        type=float,
        default=0.5,
        help="seconds to wait after binding PUB before receiving skeleton data",
    )
    parser.add_argument(
        "--record-out",
        type=Path,
        default=None,
        help="optional full 14-link H-prime PKL written on exit",
    )
    parser.add_argument(
        "--record-skeleton",
        action="store_true",
        help=(
            "also publish the raw device skeleton on the 'skeleton' topic for "
            "run_data_exporter --record-skeleton (axis: 59-joint BVH as "
            "noitom_skeleton_*; pico: 24-joint global device frame as pico_skeleton_*); "
            "record-only, the C++ deploy does not subscribe to that topic"
        ),
    )
    parser.add_argument(
        "--skip-skeleton-profile-check",
        action="store_true",
        help="debug only: skip the active source's operator-profile geometry validation",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="open a MuJoCo viewer showing the published H-prime at its global position "
        "(the 14-link figure with bones, the five wire points in orange with orientation "
        "triads, the window's other four frames faded, the pelvis' ground path and the "
        "world origin); closing the window does not stop the stream",
    )
    parser.add_argument(
        "--viz-z-offset",
        "--viz_z_offset",
        dest="viz_z_offset",
        type=float,
        default=0.0,
        help="with --viz: lift the DRAWN figure by this many metres (the published "
        "stream is untouched) -- a raw PICO stream sits wherever the headset's origin "
        "left it, usually a metre under the floor",
    )
    # An independent PICO controller-trigger channel that rides alongside any
    # body source. It uses no body API, so it composes with axis; with
    # --source pico the v5 packet already carries the triggers.
    parser.add_argument("--hand", choices=("none", "pico"), default="none")
    parser.add_argument("--hand-hz", type=float, default=30.0)
    parser.add_argument("--hand-timeout-s", type=float, default=0.5)

    axis = parser.add_argument_group("axis source (Noitom/Axis Studio over MocapApi UDP)")
    axis.add_argument(
        "--facing-direction",
        choices=("Mujoco", "Maya"),
        default=None,
        help="match tools/retarget_bvh.py --facing-direction (default: Mujoco)",
    )
    axis.add_argument(
        "--udp-port", type=int, default=None, help="Axis Studio UDP port (default: 7012)"
    )
    axis.add_argument(
        "--source-ip",
        default=None,
        help=(
            "Only accept mocap UDP packets from this IPv4 address, plus the robot's "
            "wired subnet 192.168.123.0/24 (default: any sender)"
        ),
    )
    axis.add_argument(
        "--full-hand",
        action="store_true",
        help=(
            "publish per-finger Revo2 controls (left_hand_revo2/right_hand_revo2) "
            "via dex-retargeting; without this flag, publish left/right grasp "
            "triggers only. Requires the dex_retargeting package and the Revo2 "
            "URDFs (install_scripts/install_dex_retargeting.sh)"
        ),
    )
    axis.add_argument(
        "--dex-type",
        type=str,
        default="dexpilot",
        choices=("dexpilot", "vector", "position"),
        help="dex-retargeting optimizer type for --full-hand (default: dexpilot)",
    )
    axis.add_argument(
        "--dex-scale",
        type=float,
        default=0.9,
        help=(
            "multiplier on the auto-measured human→robot hand scale for "
            "--full-hand: >1 closes grasps harder at the cost of a more curled "
            "rest pose, <1 the opposite (default: 0.9)"
        ),
    )

    # Shared by the two mocap-suit sources: both validate the live skeleton
    # against the bone lengths embedded in the operator profile.
    suit = parser.add_argument_group("operator-profile validation (axis)")
    suit.add_argument(
        "--skeleton-match-tolerance-cm",
        type=float,
        default=None,
        help="maximum non-root bone-length difference from an embedded operator profile "
        "(default: 1.0)",
    )
    suit.add_argument(
        "--skeleton-match-mean-tolerance-cm",
        type=float,
        default=None,
        help="maximum mean non-root bone-length difference from an operator profile "
        "(default: 0.25)",
    )
    suit.add_argument(
        "--skeleton-profile-check-frames",
        type=int,
        default=None,
        help="startup frames used for robust operator-profile validation (default: 25)",
    )


    pico = parser.add_argument_group("pico source (XRoboToolkit body tracking)")
    pico.add_argument("--hybrid-controls", action="store_true", help="Pico chords and Planner joystick input")
    pico.add_argument("--control-endpoint", default=None,
                      help=f"live Pico A=start/B=pause controller endpoint (default: {DEFAULT_CONTROL_ENDPOINT}); "
                           "managed control and a new A authorization are required to publish live poses; "
                           "buttons stay enabled with --no-triggers")
    pico.add_argument(
        "--smpl-fk",
        "--smpl_fk",
        dest="smpl_fk",
        action="store_true",
        default=None,
        help=(
            "rebuild every joint position by forward kinematics on the SMPL rest skeleton "
            "(device rotations + device root), so frame conversion and scaling operate on "
            "SMPL bone lengths instead of the headset's own, operator- and "
            "posture-dependent positions. This is the DEFAULT for --source pico; the "
            "config must be calibrated the same way (generate_pico_scaler_config.py's "
            "default too)"
        ),
    )
    pico.add_argument(
        "--no-smpl-fk",
        "--no-smpl_fk",
        dest="smpl_fk",
        action="store_false",
        help=(
            "scale the headset's raw joint positions instead of the SMPL-FK skeleton; "
            "needs a config calibrated with generate_pico_scaler_config.py --no-smpl-fk"
        ),
    )
    pico.add_argument(
        "--kinematic-global",
        "--kinematic_global",
        dest="kinematic_global",
        action="store_true",
        help=(
            "derive the skeleton's global position from its own joints instead of the "
            "headset's origin, like replay_odom.py --z proprio: per frame the lowest foot "
            "joint is put on the floor and the least-moving foot joint is held still "
            "horizontally, so the body moves by what the planted foot accounts for. A "
            "rigid per-frame translation of all joints: relative positions and rotations "
            "are untouched; the same constraint as human_scaled_zmq_replay_pico's"
        ),
    )
    pico.add_argument(
        "--ground-z",
        type=float,
        default=0.0,
        help="with --kinematic-global: height (m) the grounded foot joint is held at; "
        "it is the joint centre, so a small positive value stands in for the sole",
    )
    pico.add_argument(
        "--pico-input",
        choices=("live", "npz", "synthetic"),
        default=None,
        help="PICO frame backend; npz and synthetic need no headset (default: live)",
    )
    pico.add_argument(
        "--pico-npz",
        default=None,
        help="recording for --pico-input npz: a .npz take, or the headset's own "
        "trackingData_*.txt dump",
    )
    pico.add_argument("--pico-loop", action="store_true", help="loop an npz replay")
    pico.add_argument(
        "--pico-speed", type=float, default=None, help="npz replay speed multiplier (default: 1.0)"
    )
    pico.add_argument(
        "--pico-synthetic-fps",
        type=float,
        default=None,
        help="synthetic source frame rate (default: 72)",
    )
    pico.add_argument(
        "--pico-frame",
        choices=sorted(PICO_FRAME_TRANSFORMS),
        default=None,
        help=f"device->robot frame convention (default: {DEFAULT_PICO_FRAME})",
    )
    pico.add_argument(
        "--world-yaw-deg",
        type=float,
        default=None,
        help="fixed world yaw in degrees; overrides the measured start alignment",
    )
    pico.add_argument(
        "--no-align-yaw",
        action="store_true",
        help="do not measure the operator's facing at start (implies 0 deg)",
    )
    pico.add_argument(
        "--stale-warn-s",
        type=float,
        default=None,
        help="warn and revoke live PICO authorization once the body clock has not "
        "advanced for this long (default: 0.3)",
    )
    pico.add_argument(
        "--stale-timeout-s",
        type=float,
        default=None,
        help="discard the stale window and revalidate on recovery after this long "
        "(default: 3.0); live PICO stops earlier at --stale-warn-s",
    )
    pico.add_argument(
        "--no-start-robotics-service",
        action="store_true",
        help="do not launch the PICO PC service (it is already running)",
    )
    pico.add_argument(
        "--no-triggers",
        action="store_true",
        help="omit left_trigger/right_trigger, leaving the minimal three-field v5 packet",
    )
    pico.add_argument(
        "--startup-frames",
        type=int,
        default=None,
        help="device frames validated before publishing (default: 25)",
    )

    args = parser.parse_args(argv)
    if not (0 < args.hand_hz < float("inf") and 0 < args.hand_timeout_s < float("inf")):
        parser.error("hand rate and timeout must be finite and positive")
    if args.hand == "pico" and args.full_hand:
        parser.error("PICO hand cannot use --full-hand")
    if args.hand == "pico" and args.source == "pico":
        parser.error(
            "--hand pico is redundant with --source pico (the v5 packet already carries "
            "the controller triggers) and would open a second XRT SDK session"
        )
    if args.target_fps <= 0.0:
        parser.error("--target-fps must be positive")
    if args.zmq_settle < 0.0:
        parser.error("--zmq-settle must be non-negative")
    if args.record_out is not None and args.record_out.suffix.lower() != ".pkl":
        parser.error("--record-out must end in .pkl")
    if args.viz_z_offset and not args.viz:
        parser.error("--viz-z-offset only applies with --viz")

    if args.source == "pico":
        if args.ground_z and not args.kinematic_global:
            parser.error("--ground-z only applies with --kinematic-global")
        if args.kinematic_global and (args.pico_frame or DEFAULT_PICO_FRAME) == "identity":
            parser.error(
                "--kinematic-global stands the skeleton on its lowest foot along +z, which "
                "--pico-frame identity does not point up; use a robot-frame convention "
                "such as openxr"
            )
        if args.full_hand:
            parser.error(
                "--full-hand requires --source axis: PICO exposes no finger joints, so "
                "a 6-DOF per-finger Revo2 stream cannot be derived; PICO mode publishes "
                "left/right grasp triggers only"
            )
        if args.facing_direction is not None:
            parser.error(
                "--facing-direction is a Noitom/Axis flag; PICO configs carry pico_frame "
                "instead -- see --pico-frame"
            )
        for flag, is_set in (
            ("--udp-port", args.udp_port is not None),
            ("--source-ip", args.source_ip is not None),
            ("--skeleton-match-tolerance-cm", args.skeleton_match_tolerance_cm is not None),
            (
                "--skeleton-match-mean-tolerance-cm",
                args.skeleton_match_mean_tolerance_cm is not None,
            ),
            ("--skeleton-profile-check-frames", args.skeleton_profile_check_frames is not None),
        ):
            if is_set:
                parser.error(
                    f"{flag} tunes the Axis/Noitom source and has no meaning with --source pico"
                )
        effective_input = args.pico_input or _PICO_FLAG_DEFAULTS["pico_input"]
        if args.control_endpoint is not None and effective_input != "live":
            parser.error("--control-endpoint requires live Pico buttons, not npz/synthetic playback")
        if effective_input == "npz" and not args.pico_npz:
            parser.error("--pico-input npz requires --pico-npz PATH")
        if args.pico_npz and effective_input != "npz":
            parser.error("--pico-npz requires --pico-input npz")
        if args.pico_speed is not None and args.pico_speed <= 0.0:
            parser.error("--pico-speed must be positive")
        if args.pico_synthetic_fps is not None and args.pico_synthetic_fps <= 0.0:
            parser.error("--pico-synthetic-fps must be positive")
        stale_warn = (
            args.stale_warn_s
            if args.stale_warn_s is not None
            else _PICO_FLAG_DEFAULTS["stale_warn_s"]
        )
        stale_timeout = (
            args.stale_timeout_s
            if args.stale_timeout_s is not None
            else _PICO_FLAG_DEFAULTS["stale_timeout_s"]
        )
        if stale_warn <= 0.0 or stale_timeout <= stale_warn:
            parser.error("--stale-warn-s must be positive and less than --stale-timeout-s")
        if args.startup_frames is not None and args.startup_frames < 5:
            parser.error("--startup-frames must be at least 5")
    else:
        for flag, is_set in (
            ("--control-endpoint", args.control_endpoint is not None),
            ("--smpl-fk/--no-smpl-fk", args.smpl_fk is not None),
            ("--kinematic-global", args.kinematic_global),
            ("--ground-z", bool(args.ground_z)),
            ("--pico-input", args.pico_input is not None),
            ("--pico-npz", args.pico_npz is not None),
            ("--pico-loop", args.pico_loop),
            ("--pico-speed", args.pico_speed is not None),
            ("--pico-synthetic-fps", args.pico_synthetic_fps is not None),
            ("--pico-frame", args.pico_frame is not None),
            ("--world-yaw-deg", args.world_yaw_deg is not None),
            ("--no-align-yaw", args.no_align_yaw),
            ("--stale-warn-s", args.stale_warn_s is not None),
            ("--stale-timeout-s", args.stale_timeout_s is not None),
            ("--no-start-robotics-service", args.no_start_robotics_service),
            ("--no-triggers", args.no_triggers),
            ("--startup-frames", args.startup_frames is not None),
        ):
            if is_set:
                parser.error(f"{flag} requires --source pico")
        if (
            args.skeleton_match_tolerance_cm is not None
            and args.skeleton_match_tolerance_cm <= 0.0
        ):
            parser.error("--skeleton-match-tolerance-cm must be positive")
        if (
            args.skeleton_match_mean_tolerance_cm is not None
            and args.skeleton_match_mean_tolerance_cm <= 0.0
        ):
            parser.error("--skeleton-match-mean-tolerance-cm must be positive")
        if (
            args.skeleton_profile_check_frames is not None
            and args.skeleton_profile_check_frames < 5
        ):
            parser.error("--skeleton-profile-check-frames must be at least 5")

    return args


if __name__ == "__main__":
    run(parse_args())
