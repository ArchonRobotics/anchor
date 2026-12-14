#!/usr/bin/env python3
# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Replay raw PICO body-tracking recordings through the Sparse Human v5 ZMQ protocol.

Raw-recording counterpart of ``human_scaled_zmq_replay.py`` (H-prime PKL
sidecars) and ``human_scaled_zmq_replay_lerobot.py`` (recorded episodes).  The
five-point window comes from a raw PICO capture, in either on-disk shape the
tree carries:

  ``.npz``   a host capture — ``pico_skeleton_record.py record`` or
             ``record_pico_body_raw.py``;
  ``.txt``   the dump the headset writes itself — XRoboToolkit's own **Record**
             button saves ``/sdcard/Download/trackingData_<date>_<time>.txt``,
             one JSON object per XR frame (~90 Hz), the exact payload its PC
             service hands to the SDK. ``adb pull`` it and replay it directly;
             no headset, no PC service and no SDK are involved.

Both are the same device stream, so both are mapped through the same chain the
live ``--source pico`` streamer uses (frame transform, facing alignment,
``pico_global_to_soma_global``, ``HumanToHPrimeMapper.map_global_pose``), and a
PICO scaler config from ``generate_pico_scaler_config.py`` is required either
way.  Everything downstream is shared with the other replays: the same window
layout, the same packer and the same publisher, so deploy cannot tell them
apart.

This differs from ``human_scaled_zmq_streamer.py --source pico --pico-input
npz``, which replays a recording through the *live* path (publishes
immediately, wall-clock pacing, stall handling).  This script is the
deploy-testing workflow instead: hold the first window while the policy
engages, then play on demand.

Run from ``release/`` after starting deploy and switching it to ZMQ input::

    .venv/bin/python \
      deploy/scripts/human_scaled_zmq_replay_pico.py \
      outputs/pico_skeleton/pico_skeleton_2026-08-24_19-40-23.npz \
      --scaler-config _assets/tmp/current_operator_pico_scaler_v6.json

    # a dump the headset recorded itself
    .venv/bin/python \
      deploy/scripts/human_scaled_zmq_replay_pico.py \
      outputs/pico_xrt_raw/trackingData_20260827_131349.txt \
      --scaler-config _assets/tmp/current_operator_pico_scaler_v6.json

    # global position from the grounded foot instead of the headset's origin
    .venv/bin/python \
      deploy/scripts/human_scaled_zmq_replay_pico.py \
      outputs/pico_skeleton/pico_skeleton_2026-08-26_18-58-50.npz --kinematic-global \
      --scaler-config _assets/tmp/current_operator_pico_scaler_v6.json

    # and watch what goes on the wire, at its global position
    .venv/bin/python \
      deploy/scripts/human_scaled_zmq_replay_pico.py \
      outputs/pico_skeleton/pico_skeleton_2026-08-26_18-58-50.npz --kinematic-global --viz \
      --scaler-config _assets/tmp/current_operator_pico_scaler_v6.json

Pass one or more recordings, or a directory whose direct ``*.npz``/``*.txt``
children form a lexically sorted playlist (the two shapes mix freely in one
playlist). Press ``r`` to publish/hold the first window, ``space`` to play,
``n`` to select the next recording, and ``q`` to quit.

``--viz`` opens a MuJoCo viewer beside the publisher showing the H-prime frame
that is on the wire, at its global position: the 14-link figure with bones
(blue left, red right), the five VR-5 points in orange with their orientation
triads, the other four frames of the published window as faded orange dots,
the pelvis' ground path so far, and the world origin triad. It is drawn from
the same resampled track the packets are cut from, one frame per tick, so it
shows what deploy receives -- including the effect of ``--kinematic-global``
and ``--smpl-fk``. The same keys work in the viewer window; closing it quits.
Needs mujoco (``.venv`` has it); without ``--viz`` it is never
imported. ``--viz-z-offset`` lifts the *drawing* by a constant -- a take
replayed without ``--kinematic-global`` sits wherever the headset's origin left
it, usually a metre under the floor, and the replay prints the value that
would surface it; the published track is untouched.

The recording's device timestamps drive the resampling: frames are mapped to
H-prime first, then the VR-5 track is lerp/slerp-resampled onto a uniform
``--fps`` grid, so device-rate jitter (~76 Hz PICO body clock, ~90 Hz in a
headset dump) never reaches the wire schedule.

The recorded controller triggers are replayed too: both recorders save the
left/right index-finger trigger per frame, it is lerped onto the same grid,
and every packet carries the value of the window's newest frame as
``left_trigger``/``right_trigger`` -- exactly what the live streamer sends
(the frame it just mapped, three frames ahead of the pose target), so the
Revo2 grasp follows the recording with live timing. ``--no-triggers`` leaves
them off (the minimal three-field packet the PKL and lerobot replays send); a
recording without controller data gets the minimal packet automatically and
says so.

``--smpl-fk`` is the streamer's flag, applied to a recording: joint positions
are rebuilt by forward kinematics on the SMPL rest body from the recorded
rotations and root, so what gets frame-converted, scaled and published has SMPL
bone lengths whoever wore the headset. The substitution happens at the same
point in the chain as it does live, so a replay exercises what deploy will see.

``--kinematic-global`` replaces the recording's global *translation* with one
the joints themselves account for, the way ``replay_odom.py --z proprio``
stands the robot on its lowest geom: per frame the lowest foot joint is put on
the floor (``--ground-z``, default 0) and the foot joint that moved least is
held still horizontally -- the body moves by exactly what the planted foot's
motion says it did, integrated step by step. (Motion, not height, picks the
planted foot: PICO's estimated legs routinely report the swinging foot below
the planted one.) Without it the translation is the headset's:
its origin is wherever the headset booted (the floor sits at z = -0.96..-1.74 m
across the takes in ``outputs/pico_skeleton``), so the published pelvis height
is an accident of the session, and the feet slide (p90 0.49 m/s while
stepping). The constraint is a per-frame rigid translation of all 24 joints,
applied in the robot frame after facing alignment: relative joint positions
and every rotation are exactly the recording's, and without the flag the track
is bit-for-bit what it was before the flag existed. With ``--smpl-fk`` the
planted foot is still witnessed by the *device's* feet -- the FK feet hang off
the pelvis through SMPL bone lengths and slide along the stance leg's rotation
by the length mismatch (a 4 cm shorter shin cost 0.23 m of pelvis drift over a
93 s dump) -- so the published pelvis path is the same with and without the
FK substitution; only the floor is taken from the skeleton being published.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import select
import sys
import termios
import time
import tty

import numpy as np
import torch

from deploy.scripts.human_scaled_zmq_replay import (
    TARGET_FPS,
    WINDOW_FRAMES,
    window_source_indices,
)
from deploy.utils.interpolation import slerp
from deploy.utils.teleop.h_prime_viz import (  # noqa: F401  (re-exported for callers/tests)
    H_PRIME_BONES,
    VR5_ROWS,
    WIRE_RADIUS,
    HPrimeFrame,
    HPrimeViewer,
    draw_h_prime,
    floor_hint,
    viewer_key_to_control,
)
from deploy.utils.teleop.kinematic_global import PICO_FOOT_JOINTS, stand_on_grounded_foot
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
from deploy.utils.teleop.pico_body_source import load_pico_body_recording
from deploy.utils.teleop.pico_smpl_fk import smpl_fk_frames
from deploy.utils.teleop.sparse_human import (
    HumanToHPrimeMapper,
    SparseV5WindowPublisher,
    select_h_prime_vr5,
)

# Both on-disk shapes of the raw PICO body stream: a host-side npz take, and the
# trackingData_*.txt dump the headset's own Record button writes.
RECORDING_SUFFIXES = (".npz", ".txt")


def resolve_recording_paths(inputs: list[Path] | Path) -> list[Path]:
    """Expand explicit recordings and directories into a stable, de-duplicated playlist."""
    if isinstance(inputs, Path):
        inputs = [inputs]

    suffixes = "/".join(RECORDING_SUFFIXES)
    recordings: list[Path] = []
    seen: set[Path] = set()
    for entry in inputs:
        if entry.is_dir():
            candidates = sorted(
                child
                for child in entry.glob("*")
                if child.is_file() and child.suffix.lower() in RECORDING_SUFFIXES
            )
            if not candidates:
                raise ValueError(
                    f"No {suffixes} recordings found directly under directory: {entry}"
                )
        elif entry.is_file():
            if entry.suffix.lower() not in RECORDING_SUFFIXES:
                raise ValueError(f"Recording must be a {suffixes} file: {entry}")
            candidates = [entry]
        else:
            raise FileNotFoundError(f"Recording path does not exist: {entry}")

        for candidate in candidates:
            identity = candidate.resolve()
            if identity not in seen:
                recordings.append(candidate)
                seen.add(identity)

    if not recordings:
        raise ValueError("No recordings selected")
    return recordings


def load_pico_mapper(
    scaler_config: Path, *, pico_frame: str, model_height: float | None, smpl_fk: bool = False
) -> HumanToHPrimeMapper:
    """Load the scaler config with the same gates as the live PICO streamer."""
    mapper = HumanToHPrimeMapper.from_json(scaler_config, model_height=model_height)
    metadata = mapper.config.get("source_skeleton") or {}
    schema = str(metadata.get("schema", "")) if isinstance(metadata, dict) else ""
    if schema != "pico_smpl_24_v1":
        raise ValueError(
            f"Scaler config {scaler_config} is not a PICO profile "
            f"(source_skeleton.schema={schema!r}). PICO and Noitom scalers encode "
            "different source skeletons and are not interchangeable; generate one with "
            "deploy/scripts/generate_pico_scaler_config.py."
        )
    calibrated_frame = metadata.get("pico_frame")
    if calibrated_frame and calibrated_frame != pico_frame:
        raise ValueError(
            "Replay frame convention does not match the scaler profile: "
            f"config={calibrated_frame}, replayer={pico_frame}"
        )
    # Same gate ``run_pico`` applies: a profile calibrated on the SMPL-FK
    # skeleton carries SMPL bone lengths, one calibrated on raw device positions
    # carries the operator's. Scaling the other kind of skeleton with it is
    # silently wrong, so the two must agree.
    calibrated_smpl_fk = bool(metadata.get("smpl_fk", False))
    if calibrated_smpl_fk != bool(smpl_fk):
        raise ValueError(
            f"Scaler config {scaler_config} was calibrated "
            + (
                "on the SMPL-FK skeleton (generate_pico_scaler_config.py --smpl-fk); "
                "replay with --smpl-fk"
                if calibrated_smpl_fk
                else "on raw device positions; drop --smpl-fk, or calibrate with "
                "generate_pico_scaler_config.py --smpl-fk"
            )
        )
    return mapper


def _resample_grid(
    times: np.ndarray, target_fps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(lo, hi, blend)``: the device frames each uniform-grid tick interpolates between."""
    duration = float(times[-1])
    count = max(2, int(round(duration * target_fps)) + 1)
    t_out = np.clip(np.arange(count, dtype=np.float64) / target_fps, 0.0, duration)
    hi = np.clip(np.searchsorted(times, t_out, side="left"), 1, len(times) - 1)
    lo = hi - 1
    span = times[hi] - times[lo]
    blend = ((t_out - times[lo]) / np.where(span > 0.0, span, 1.0)).astype(np.float32)
    return lo, hi, blend


def _resample_track(
    position: np.ndarray,
    quaternion_wxyz: np.ndarray,
    times: np.ndarray,
    target_fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Lerp/slerp an ``(n, links, ·)`` track from device timestamps onto a uniform fps grid."""
    links = quaternion_wxyz.shape[1]
    lo, hi, blend = _resample_grid(times, target_fps)

    out_position = position[lo] + blend[:, None, None] * (position[hi] - position[lo])
    out_quaternion = (
        slerp(
            torch.from_numpy(quaternion_wxyz[lo].reshape(-1, 4)),
            torch.from_numpy(quaternion_wxyz[hi].reshape(-1, 4)),
            torch.from_numpy(np.repeat(blend, links)),
        )
        .numpy()
        .reshape(-1, links, 4)
    )
    return out_position.astype(np.float32), out_quaternion.astype(np.float32)


def _resample_scalars(values: np.ndarray, times: np.ndarray, target_fps: float) -> np.ndarray:
    """Lerp per-frame scalar rows ``(n, k)`` onto the same grid ``_resample_track`` uses."""
    lo, hi, blend = _resample_grid(times, target_fps)
    values = np.asarray(values, dtype=np.float32)
    return (values[lo] + blend[:, None] * (values[hi] - values[lo])).astype(np.float32)


@dataclass
class ReplayTrack:
    """One recording mapped to H-prime and resampled onto the wire's fps grid.

    ``position``/``quaternion`` are the VR-5 wire points (``(n, 5, 3)`` and
    ``(n, 5, 4)`` wxyz) — exactly what gets published. ``h_prime_position`` /
    ``h_prime_quaternion`` are the full 14-link H-prime (``(n, 14, ·)``, the
    ``H_PRIME_LINK_NAMES`` order) the five were selected from, kept for
    ``--viz`` so the figure can be drawn with bones; the wire never sees them.
    ``trigger`` ``(n, 2)`` is the recorded left/right index-finger trigger on
    the same grid, published as the packet's ``left_trigger``/``right_trigger``
    -- ``None`` when the recording carries none or ``--no-triggers`` was given.
    """

    position: np.ndarray
    quaternion: np.ndarray
    h_prime_position: np.ndarray
    h_prime_quaternion: np.ndarray
    notes: str
    trigger: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.position)


def load_pico_recording_vr5(
    path: Path,
    mapper: HumanToHPrimeMapper,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Map one raw PICO recording to a uniform-rate VR-5 track: ``(position, quaternion, notes)``.

    Thin view over :func:`load_pico_recording_track` for callers that only
    need what goes on the wire; same keyword arguments.
    """
    track = load_pico_recording_track(path, mapper, **kwargs)
    return track.position, track.quaternion, track.notes


def load_pico_recording_track(
    path: Path,
    mapper: HumanToHPrimeMapper,
    *,
    pico_frame: str = DEFAULT_PICO_FRAME,
    world_yaw_deg: float | None = None,
    align_yaw: bool = True,
    skip_profile_check: bool = False,
    smpl_fk: bool = False,
    kinematic_global: bool = False,
    ground_z: float = 0.0,
    triggers: bool = True,
    target_fps: float = TARGET_FPS,
) -> ReplayTrack:
    """Map one raw PICO recording (npz take or headset dump) to a uniform-rate H-prime track."""
    if kinematic_global and pico_frame == "identity":
        raise ValueError(
            "--kinematic-global stands the skeleton on its lowest foot along +z, which "
            "--pico-frame identity does not point up (it keeps the device's y-up axes); "
            "use a robot-frame convention such as openxr"
        )
    # Triggers ride along (the live streamer publishes them, so a replay must
    # too or the Revo2 grasp is silently absent); grips are not on the v5 wire.
    poses, times, recorded_triggers, _ = load_pico_body_recording(path)
    if np.any(np.diff(times) <= 0.0):
        raise ValueError(f"{path}: recording timestamps are not strictly increasing")

    split = [split_body_poses(frame) for frame in poses]
    positions = np.asarray([entry[0] for entry in split])
    quaternions = np.asarray([entry[1] for entry in split])

    # --smpl-fk substitutes here, at the same point in the chain the streamer
    # does it: on the raw device frame, before anything downstream. Every gate
    # below (chirality, bone-length profile, facing) then measures the skeleton
    # that is actually going to be scaled and published, not the one on disk.
    # The device's own positions are kept: under --kinematic-global they are
    # the feet that witness contact (see below).
    device_positions = positions
    if smpl_fk:
        positions = smpl_fk_frames(positions, quaternions)

    # Same three startup gates as the live streamer, but measured over the whole
    # recording instead of its first 25 frames -- offline, the full-take median
    # is the better estimator and an unstable lead-in cannot poison it.
    chirality = float(np.median([chirality_sign(p) for p in positions]))
    if chirality <= 0.0:
        raise ValueError(
            f"{path}: PICO skeleton is left-handed (chirality {chirality:+.5f}). "
            "Publishing it would drive the robot's opposite limbs; check --pico-frame."
        )

    if not skip_profile_check:
        offsets, _ = pico_rest_offsets(positions, quaternions, max_allowed_nonroot_std_m=1.0)
        report = validate_pico_profile_against_config(offsets, mapper.config)
        if not report["ok"]:
            raise ValueError(
                f"{path}: recording does not match the scaler profile "
                f"(max {report['max_abs_diff_m'] * 100:.1f} cm at {report['worst_joint']}, "
                f"mean {report['mean_abs_diff_m'] * 100:.2f} cm). Regenerate the scaler "
                f"with generate_pico_scaler_config.py{' --smpl-fk' if smpl_fk else ''}, "
                "or pass --skip-skeleton-profile-check."
            )

    if world_yaw_deg is not None:
        world_yaw = float(np.radians(world_yaw_deg))
    elif not align_yaw:
        world_yaw = 0.0
    else:
        robot_positions = [
            pico_frame_to_robot(p, q, transform=pico_frame)[0]
            for p, q in zip(positions, quaternions)
        ]
        world_yaw = -float(np.median([body_forward_yaw(p) for p in robot_positions]))

    robot_frames = [
        pico_frame_to_robot(position, quaternion, transform=pico_frame, world_yaw_rad=world_yaw)
        for position, quaternion in zip(positions, quaternions)
    ]
    robot_positions = np.asarray([frame[0] for frame in robot_frames])
    robot_quaternions = np.asarray([frame[1] for frame in robot_frames])

    # --kinematic-global acts here, on the yaw-aligned robot frame and before the
    # SOMA selection, as a per-frame translation of all 24 joints: the profile
    # and facing gates above are translation-invariant, and everything below
    # only ever sees relative offsets plus the root, so the constraint reaches
    # the wire as a rigid shift of the whole H-prime frame and nothing else.
    kinematic_note = ""
    if kinematic_global:
        raw_travel = float(np.linalg.norm(robot_positions[-1, 0, :2] - robot_positions[0, 0, :2]))
        # Under --smpl-fk the published feet are forward-kinematics through SMPL
        # bone lengths, not the tracker's, and they slide along the stance leg's
        # rotation by the bone-length mismatch (measured 0.23 m of pelvis drift
        # over a 93 s dump). Contact is therefore witnessed by the device's own
        # feet, mapped by the same frame transform; the FK skeleton is stood on
        # the floor by its own feet and moved by the device's, which makes this
        # track's pelvis path identical to the raw-skeleton one.
        motion_reference = None
        if smpl_fk:
            motion_reference = np.asarray(
                [
                    pico_frame_to_robot(p, q, transform=pico_frame, world_yaw_rad=world_yaw)[0]
                    for p, q in zip(device_positions, quaternions)
                ]
            )
        robot_positions, offsets, report = stand_on_grounded_foot(
            robot_positions,
            contact_joints=PICO_FOOT_JOINTS,
            ground_z=ground_z,
            motion_reference=motion_reference,
        )
        # Steps in which even the least-moving foot joint moved fast: PICO's
        # synthesized legs gliding with the head, which no contact rule can
        # anchor. Reported so a replay that looks wrong can be read against it.
        contact_speed = report["contact_displacement"] / np.diff(times)
        still = float(np.mean(contact_speed <= 0.3)) if contact_speed.size else 1.0
        kinematic_note = (
            f"; kinematic global: lowest foot on z={ground_z:g} "
            f"(raw floor at z={np.median(report['raw_floor_z']):+.2f} m), "
            f"foot slide removed {np.linalg.norm(offsets[-1, :2]):.2f} m over "
            f"{times[-1]:.1f} s (pelvis travel {raw_travel:.2f} m), "
            f"a still foot found in {100 * still:.0f}% of steps"
            + ("; contact witnessed by the device feet" if smpl_fk else "")
        )

    vr5_positions: list[np.ndarray] = []
    vr5_quaternions: list[np.ndarray] = []
    h_prime_positions: list[np.ndarray] = []
    h_prime_quaternions: list[np.ndarray] = []
    for robot_position, robot_quaternion in zip(robot_positions, robot_quaternions):
        position_by_name, quaternion_by_name = pico_global_to_soma_global(
            robot_position, robot_quaternion
        )
        position_14, quaternion_xyzw_14 = mapper.map_global_pose(
            position_by_name, quaternion_by_name
        )
        position_vr5, quaternion_wxyz_vr5 = select_h_prime_vr5(position_14, quaternion_xyzw_14)
        vr5_positions.append(position_vr5)
        vr5_quaternions.append(quaternion_wxyz_vr5)
        h_prime_positions.append(position_14)
        h_prime_quaternions.append(quaternion_xyzw_14[:, [3, 0, 1, 2]])

    track_position, track_quaternion = _resample_track(
        np.asarray(vr5_positions, dtype=np.float32),
        np.asarray(vr5_quaternions, dtype=np.float32),
        times,
        target_fps,
    )
    h_prime_position, h_prime_quaternion = _resample_track(
        np.asarray(h_prime_positions, dtype=np.float32),
        np.asarray(h_prime_quaternions, dtype=np.float32),
        times,
        target_fps,
    )

    track_trigger = None
    if not triggers:
        trigger_note = "; triggers omitted (--no-triggers)"
    elif recorded_triggers is None:
        trigger_note = "; no controller triggers in the recording"
    else:
        track_trigger = np.clip(_resample_scalars(recorded_triggers, times, target_fps), 0.0, 1.0)
        peak = track_trigger.max(axis=0)
        trigger_note = f"; triggers replayed (peak L {peak[0]:.2f} / R {peak[1]:.2f})"

    source_fps = (len(times) - 1) / float(times[-1]) if times[-1] > 0.0 else 0.0
    notes = (
        f"{len(poses)} device frames ({times[-1]:.1f} s at {source_fps:.1f} Hz) -> "
        f"{len(track_position)} frames at {target_fps:g} Hz; "
        f"chirality {chirality:+.4f}; world yaw {np.degrees(world_yaw):+.1f} deg"
        + ("; SMPL-FK skeleton" if smpl_fk else "")
        + kinematic_note
        + trigger_note
    )
    return ReplayTrack(
        position=track_position,
        quaternion=track_quaternion,
        h_prime_position=h_prime_position,
        h_prime_quaternion=h_prime_quaternion,
        notes=notes,
        trigger=track_trigger,
    )


def _read_key() -> str | None:
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    return sys.stdin.read(1) if ready else None


# ── --viz: the H-prime track in a MuJoCo viewer ─────────────────────────────
# The drawing and the viewer live in deploy.utils.teleop.h_prime_viz,
# shared with the live streamer's --viz; this script only cuts one HPrimeFrame
# per tick out of the resampled track.

_VR5_ROWS = VR5_ROWS
_VIZ_WIRE_RADIUS = WIRE_RADIUS


def replay_frame(track: ReplayTrack, playhead: int, source_indices: np.ndarray) -> HPrimeFrame:
    """The picture for ``playhead``: its H-prime, the wire's five points, the
    window's other four frames (anchor + three futures) and the pelvis' ground
    path so far -- everything drawn is cut from the same track the packets are."""
    others = [
        row
        for window_slot, row in enumerate(source_indices)
        if not (row == playhead and window_slot == 1)  # the current frame is drawn large
    ]
    return HPrimeFrame(
        h_prime_position=track.h_prime_position[playhead],
        wire_position=track.position[playhead],
        wire_quaternion_wxyz=track.quaternion[playhead],
        window_positions=track.position[others],
        trail_xy=track.h_prime_position[: playhead + 1, 0, :2] if playhead >= 1 else None,
    )


def draw_h_prime_frame(
    scn,
    track: ReplayTrack,
    playhead: int,
    source_indices: np.ndarray,
    z_offset: float = 0.0,
) -> None:
    """Append the picture for ``playhead`` to a MuJoCo scene (see ``h_prime_viz.draw_h_prime``)."""
    draw_h_prime(scn, replay_frame(track, playhead, source_indices), z_offset=z_offset)


def viz_floor_hint(track: ReplayTrack, z_offset: float) -> str | None:
    """A one-line hint when the drawn figure would be under the floor, else None."""
    return floor_hint(
        float(track.h_prime_position[:, :, 2].min()),
        z_offset,
        published_fix="--kinematic-global stands the published skeleton on the floor",
    )


def _load_entry(
    recordings: list[Path], index: int, mapper: HumanToHPrimeMapper, args: argparse.Namespace
) -> ReplayTrack:
    track = load_pico_recording_track(
        recordings[index],
        mapper,
        pico_frame=args.pico_frame,
        world_yaw_deg=args.world_yaw_deg,
        align_yaw=not args.no_align_yaw,
        skip_profile_check=args.skip_skeleton_profile_check,
        smpl_fk=args.smpl_fk,
        kinematic_global=args.kinematic_global,
        ground_z=args.ground_z,
        triggers=not args.no_triggers,
        target_fps=args.fps,
    )
    print(f"Loaded [{index + 1}/{len(recordings)}] {recordings[index]}: {track.notes}")
    return track


def select_recording(
    recordings: list[Path], start: int, mapper: HumanToHPrimeMapper, args: argparse.Namespace
) -> tuple[int, ReplayTrack] | None:
    """The first recording at or after ``start`` that loads, wrapping once.

    A playlist pulled off a headset routinely holds entries that carry no
    skeleton at all — XRT keeps recording with the headset off the head and
    writes a dump of ``appState`` heartbeats — so one unusable file must not
    take the session down with it, at startup or on ``n``. Each rejection is
    printed with its reason; ``None`` means the whole playlist is unusable.
    """
    for step in range(len(recordings)):
        index = (start + step) % len(recordings)
        try:
            track = _load_entry(recordings, index, mapper, args)
        except Exception as error:
            print(f"SKIPPED [{index + 1}/{len(recordings)}]: {error}")
            continue
        return index, track
    return None


def run(args: argparse.Namespace) -> None:
    recordings = resolve_recording_paths(args.recording)
    mapper = load_pico_mapper(
        args.scaler_config,
        pico_frame=args.pico_frame,
        model_height=args.model_height,
        smpl_fk=args.smpl_fk,
    )
    selected = select_recording(recordings, 0, mapper, args)
    if selected is None:
        raise SystemExit(
            f"No usable recording among the {len(recordings)} selected (see the reasons above)"
        )
    recording_index, track = selected

    publisher = SparseV5WindowPublisher(port=args.port, topic=args.topic)
    print(f"Publishing protocol v5 on tcp://*:{args.port}, topic={args.topic!r}")
    print("Controls: r=ready/hold first window, SPACE=play, n=next recording, q=quit")
    viewer = None
    if args.viz:
        viewer = HPrimeViewer(z_offset=args.viz_z_offset)
        print(
            "Viewer: H-prime at its global position (orange = the five wire points); "
            "the same keys work in the viewer window"
            + (
                f"; drawing lifted by --viz-z-offset {args.viz_z_offset:g} m (wire untouched)"
                if args.viz_z_offset
                else ""
            )
        )
        hint = viz_floor_hint(track, args.viz_z_offset)
        if hint:
            print(hint)

    state = "READY" if args.auto_play else "IDLE"
    playhead = 0
    wire_frame = 0
    started_at = time.monotonic() + args.settle if args.auto_play else 0.0
    next_tick = time.monotonic()
    old_terminal = None
    if sys.stdin.isatty():
        old_terminal = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    try:
        while True:
            key = _read_key() if sys.stdin.isatty() else None
            if key is None and viewer is not None:
                key = viewer.pop_key()
            if viewer is not None and not viewer.is_running():
                break
            if key in {"q", "Q"}:
                break
            if key in {"n", "N"}:
                selected = select_recording(recordings, recording_index + 1, mapper, args)
                if selected is None or selected[0] == recording_index:
                    print("No other recording in the playlist loads; staying put")
                else:
                    recording_index, track = selected
                    state, playhead, wire_frame = "READY", 0, 0
                    started_at = time.monotonic() + args.settle if args.auto_play else 0.0
                    print(
                        f"READY [{recording_index + 1}/{len(recordings)}] "
                        f"{recordings[recording_index]}: {len(track)} frames; "
                        "holding the first sparse window"
                    )
                    if viewer is not None:
                        hint = viz_floor_hint(track, args.viz_z_offset)
                        if hint:
                            print(hint)
            if key in {"r", "R"}:
                state, playhead, wire_frame = "READY", 0, 0
                started_at = time.monotonic() + args.settle if args.auto_play else 0.0
                print(
                    f"READY [{recording_index + 1}/{len(recordings)}] "
                    f"{recordings[recording_index]}: holding the first sparse window"
                )
            if key == " " and state in {"READY", "DONE"}:
                if state == "DONE":
                    wire_frame = 0
                state, playhead, started_at = "PLAYING", 0, time.monotonic()
                print("PLAYING")
            if args.auto_play and state == "READY" and time.monotonic() >= started_at:
                state, playhead, started_at = "PLAYING", 0, time.monotonic()
                print("PLAYING")

            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.005))
                continue
            next_tick += 1.0 / args.fps
            if now - next_tick > 0.5:
                next_tick = now

            if state == "IDLE":
                if viewer is not None:  # nothing on the wire yet; show what `r` would hold
                    viewer.draw(replay_frame(track, 0, window_source_indices(0, len(track))))
                continue
            if state == "PLAYING":
                playhead = min(int((now - started_at) * args.fps), len(track) - 1)
                if playhead == len(track) - 1:
                    state = "DONE"
                    print("DONE: holding the final sparse window")

            source_indices = window_source_indices(playhead, len(track))
            # The trigger is a per-packet scalar, not a windowed track: the
            # live streamer sends the value of the frame it just mapped -- the
            # NEWEST frame of the window, not the target -- so the grasp leads
            # the pose target by the window's three newer frames. Same here.
            trigger = track.trigger[source_indices[-1]] if track.trigger is not None else None
            publisher.send(
                track.position[source_indices],
                track.quaternion[source_indices],
                wire_frame + np.arange(WINDOW_FRAMES, dtype=np.int64),
                left_trigger=None if trigger is None else float(trigger[0]),
                right_trigger=None if trigger is None else float(trigger[1]),
            )
            wire_frame += 1
            if viewer is not None:
                viewer.draw(replay_frame(track, playhead, source_indices))
    finally:
        if old_terminal is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_terminal)
        if viewer is not None:
            viewer.close()
        publisher.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording",
        type=Path,
        nargs="+",
        help="one or more raw PICO body recordings (.npz takes or the headset's own "
        "trackingData_*.txt dumps), or directories expanded as sorted playlists",
    )
    parser.add_argument(
        "--scaler-config",
        type=Path,
        required=True,
        help="per-operator PICO v6 scaler JSON from generate_pico_scaler_config.py",
    )
    parser.add_argument("--model-height", type=float, default=None)
    parser.add_argument(
        "--pico-frame",
        default=DEFAULT_PICO_FRAME,
        choices=sorted(PICO_FRAME_TRANSFORMS),
        help="device->robot frame convention (default: %(default)s)",
    )
    parser.add_argument(
        "--world-yaw-deg",
        type=float,
        default=None,
        help="fixed world yaw in degrees; overrides the measured facing alignment",
    )
    parser.add_argument(
        "--no-align-yaw",
        action="store_true",
        help="do not cancel the operator's recorded facing (implies 0 deg)",
    )
    parser.add_argument(
        "--skip-skeleton-profile-check",
        action="store_true",
        help="debug only: skip the recording-vs-scaler bone-geometry validation",
    )
    parser.add_argument(
        "--smpl-fk",
        "--smpl_fk",
        dest="smpl_fk",
        action="store_true",
        help="rebuild every joint position by forward kinematics on the SMPL rest "
        "skeleton (recorded rotations + recorded root) before frame conversion and "
        "scaling, exactly as human_scaled_zmq_streamer --smpl-fk does live; needs a "
        "config calibrated with generate_pico_scaler_config.py --smpl-fk",
    )
    parser.add_argument(
        "--kinematic-global",
        "--kinematic_global",
        dest="kinematic_global",
        action="store_true",
        help="derive the skeleton's global position from its own joints instead of "
        "the headset's origin, like replay_odom.py --z proprio: per frame the lowest "
        "foot joint is put on the floor and the least-moving foot joint is held still "
        "horizontally, so the body moves by what the planted foot accounts for. A "
        "rigid per-frame translation of all joints: relative positions and rotations "
        "are untouched",
    )
    parser.add_argument(
        "--ground-z",
        type=float,
        default=0.0,
        help="with --kinematic-global: height (m) the grounded foot joint is held at; "
        "it is the joint centre, so a small positive value stands in for the sole",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="open a MuJoCo viewer showing the published H-prime at its global "
        "position: the 14-link figure with bones, the five wire points in orange "
        "(with orientation triads; the window's other four frames faded), the "
        "pelvis' ground path and the world origin. space/r/n/q work in the window too",
    )
    parser.add_argument(
        "--viz-z-offset",
        "--viz_z_offset",
        dest="viz_z_offset",
        type=float,
        default=0.0,
        help="with --viz: lift the DRAWN figure by this many metres (the published "
        "track is untouched) -- a raw take without --kinematic-global sits wherever "
        "the headset's origin left it, usually a metre under the floor",
    )
    parser.add_argument(
        "--no-triggers",
        action="store_true",
        help="omit left_trigger/right_trigger, leaving the minimal three-field v5 packet "
        "the PKL and lerobot replays send (default: replay the recorded controller "
        "triggers, so the Revo2 grasp follows the recording as it did live)",
    )
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--topic", default="pose")
    parser.add_argument("--fps", type=float, default=TARGET_FPS)
    parser.add_argument("--auto-play", action="store_true", help="play after --settle seconds")
    parser.add_argument("--settle", type=float, default=3.0)
    args = parser.parse_args()
    if args.fps <= 0.0:
        parser.error("--fps must be positive")
    if args.ground_z and not args.kinematic_global:
        parser.error("--ground-z only applies with --kinematic-global")
    if args.viz_z_offset and not args.viz:
        parser.error("--viz-z-offset only applies with --viz")
    return args


if __name__ == "__main__":
    run(parse_args())
