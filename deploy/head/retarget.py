# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Retarget a mocap head onto the two-axis (yaw / pitch) G1 head gimbal.

**The gimbal command is a relative quantity, always.** The gimbal is bolted to
the robot's torso, so the only orientation it can be driven by is the head
*relative to the torso*::

    R_rel = R_torso_world.T @ R_head_world

World-frame head orientation is the wrong command source: if the operator turns
their whole body 90 deg left without moving their neck, the head has not moved
relative to the torso and the gimbal must stay put. The two agree only when the
torso happens to be still -- which is true of the 2026-08-28 sample takes and
will not be true on a walking robot. :func:`frame_invariance_report` turns that
requirement into a check you can run on any take.

The reference joint is the skeleton segment that corresponds to whatever the
gimbal is bolted to. ``Spine2`` (the chest, parent of ``Neck``) is the default.
Any rotation applied at or above that joint cancels out; only the neck chain
below it moves the gimbal.

Axis conventions
----------------
BVH skeleton (read off this skeleton family's rest-pose offsets): ``RightUpLeg``
sits at -X so **+X is the actor's left**; the foot End Site is at +Z so **+Z is
forward**; **+Y is up**. The head's gaze is its local +Z.

Gimbal (matching the dashboard's "Yaw 左(+)/右(−), Pitch 下(+)/上(−)"):
**yaw positive to the left, pitch positive downward.** Roll is discarded -- the
gimbal has no roll axis.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from deploy.head.bvh import BvhMotion, world_rotations

__all__ = [
    "HeadTrack",
    "clamp_to_limits",
    "extract_head_track",
    "frame_invariance_report",
    "fit_to_envelope",
    "gaze_yaw_pitch",
    "perturb_joint",
    "relative_rotations",
]

DEFAULT_TORSO_JOINT = "Spine2"
DEFAULT_HEAD_JOINT = "Head"

GAZE_AXIS = np.array([0.0, 0.0, 1.0])

# gimbal_config.json (schema 2) as deployed on the 2026-08-25 robot.
YAW_LIMIT_DEG = 90.0
PITCH_LIMIT_DEG = 45.0
MAX_SPEED_DEG_S = 360.0


def relative_rotations(world: np.ndarray, torso_index: int, head_index: int) -> np.ndarray:
    """``R_torso.T @ R_head`` per frame -- the head pose the gimbal must produce."""
    return np.transpose(world[:, torso_index], (0, 2, 1)) @ world[:, head_index]


def gaze_yaw_pitch(rotations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(T, 3, 3)`` rotations onto the gimbal's two axes, in degrees."""
    gaze = rotations @ GAZE_AXIS
    yaw = np.degrees(np.arctan2(gaze[:, 0], gaze[:, 2]))
    pitch = -np.degrees(np.arcsin(np.clip(gaze[:, 1], -1.0, 1.0)))
    return yaw, pitch


@dataclass(frozen=True)
class HeadTrack:
    """Head motion expressed both ways, so the two can be compared."""

    name: str
    fps: float
    time_s: np.ndarray
    yaw_deg: np.ndarray  # relative to the torso -- the gimbal command
    pitch_deg: np.ndarray
    world_yaw_deg: np.ndarray  # absolute; for comparison only, never a command
    world_pitch_deg: np.ndarray
    torso_yaw_deg: np.ndarray  # the reference joint's own world orientation
    torso_pitch_deg: np.ndarray
    torso_joint: str
    head_joint: str
    first_step_deg: float  # relative-pose jump between the first two frames
    dropped_first_frame: bool

    @property
    def speed_deg_s(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-axis angular speed, one sample shorter than the track."""
        return (
            np.abs(np.diff(self.yaw_deg)) * self.fps,
            np.abs(np.diff(self.pitch_deg)) * self.fps,
        )


def extract_head_track(
    motion: BvhMotion,
    name: str = "",
    torso_joint: str = DEFAULT_TORSO_JOINT,
    head_joint: str = DEFAULT_HEAD_JOINT,
    drop_first_frame: bool = True,
) -> HeadTrack:
    """Reduce a BVH take to a gimbal-ready yaw/pitch track.

    Axis Studio exports a synthetic all-zero reference frame at index 0; feeding
    it to the gimbal is a step input on frame 1. ``drop_first_frame`` removes it
    and the discarded step is reported as ``first_step_deg``.
    """
    world = world_rotations(motion)
    torso = motion.index(torso_joint)
    head = motion.index(head_joint)

    yaw, pitch = gaze_yaw_pitch(relative_rotations(world, torso, head))
    world_yaw, world_pitch = gaze_yaw_pitch(world[:, head])
    torso_yaw, torso_pitch = gaze_yaw_pitch(world[:, torso])

    first_step = float(np.hypot(yaw[1] - yaw[0], pitch[1] - pitch[0])) if len(yaw) > 1 else 0.0
    start = 1 if drop_first_frame and len(yaw) > 1 else 0
    time_s = np.arange(len(yaw) - start) / motion.fps

    return HeadTrack(
        name=name,
        fps=motion.fps,
        time_s=time_s,
        yaw_deg=yaw[start:],
        pitch_deg=pitch[start:],
        world_yaw_deg=world_yaw[start:],
        world_pitch_deg=world_pitch[start:],
        torso_yaw_deg=torso_yaw[start:],
        torso_pitch_deg=torso_pitch[start:],
        torso_joint=torso_joint,
        head_joint=head_joint,
        first_step_deg=first_step,
        dropped_first_frame=bool(start),
    )


def perturb_joint(motion: BvhMotion, joint: str, axis: str, delta_deg: float) -> BvhMotion:
    """Copy of ``motion`` with ``delta_deg`` added to one rotation channel."""
    frames = motion.frames.copy()
    frames[:, motion.rotation_columns(joint)[axis]] += delta_deg
    return replace(motion, frames=frames)


def frame_invariance_report(
    motion: BvhMotion,
    torso_joint: str = DEFAULT_TORSO_JOINT,
    head_joint: str = DEFAULT_HEAD_JOINT,
    delta_deg: float = 90.0,
    joints: tuple[str, ...] = ("Hips", "Spine", "Spine1", "Spine2", "Neck"),
    tolerance_deg: float = 1e-6,
) -> list[dict]:
    """Check that the gimbal command really is a relative quantity.

    Adds ``delta_deg`` of yaw to one joint at a time and re-derives the track.
    Rotating a joint at or above the gimbal's base must leave the command
    **bit-identical** (the operator turned their body, not their neck); rotating
    a neck joint must change it. Each row carries ``passed``.
    """
    base = extract_head_track(
        motion, torso_joint=torso_joint, head_joint=head_joint, drop_first_frame=False
    )
    rows: list[dict] = []
    for joint in joints:
        if joint not in motion.joint_names or "Y" not in motion.rotation_columns(joint):
            continue
        turned = extract_head_track(
            perturb_joint(motion, joint, "Y", delta_deg),
            torso_joint=torso_joint,
            head_joint=head_joint,
            drop_first_frame=False,
        )
        relative_shift = float(
            np.abs(np.hypot(turned.yaw_deg - base.yaw_deg, turned.pitch_deg - base.pitch_deg)).max()
        )
        world_shift = float(np.abs(turned.world_yaw_deg - base.world_yaw_deg).max())
        should_be_invariant = motion.is_ancestor_or_self(joint, torso_joint)
        rows.append(
            {
                "joint": joint,
                "at_or_above_gimbal_base": should_be_invariant,
                "relative_shift_deg": relative_shift,
                "world_shift_deg": world_shift,
                "passed": (relative_shift <= tolerance_deg) == should_be_invariant,
            }
        )
    return rows


def _resolve_limits(
    limits_deg: tuple[float, float] | None,
    default_limit_deg: float,
    margin_deg: float,
    axis: str,
) -> tuple[float, float]:
    low, high = limits_deg if limits_deg is not None else (-default_limit_deg, default_limit_deg)
    low, high = low + margin_deg, high - margin_deg
    if low > high:
        raise ValueError(
            f"{axis} margin {margin_deg} deg is larger than half its usable range; "
            f"nothing would be commandable"
        )
    return low, high


def clamp_to_limits(
    yaw_deg: np.ndarray,
    pitch_deg: np.ndarray,
    margin_deg: float = 0.0,
    yaw_limits_deg: tuple[float, float] | None = None,
    pitch_limits_deg: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Saturate a command at the gimbal's soft limits. **The safety gate.**

    Policy: an out-of-range head pose parks the axis *at* its limit. It is never
    scaled away (which would silently shrink the whole take) and never passed
    through (which the runtime would reject outright, aborting a live session).
    Saturating keeps the axis at a known-legal pose and lets the rest of the
    motion continue.

    Clamping to exactly the limit is a legal command: ``AxisConfig.validate_target``
    bounds inclusively, and ``validate_feedback`` still allows 2 deg of overshoot
    past the limit before it faults, so the physical axis has room to settle.
    ``margin_deg`` buys extra headroom if a mechanism needs it.

    ``yaw_limits_deg`` / ``pitch_limits_deg`` carry the axis's ``(min, max)`` when
    the robot's ``gimbal_config.json`` is asymmetric -- the schema keeps
    ``min_deg`` and ``max_deg`` independent, and only *happens* to be symmetric on
    the 2026-08-25 robot. They default to the symmetric module constants, so
    offline mocap callers need not pass anything. Live callers should pass the
    loaded config's limits (see :class:`deploy.head.gimbal.AxisConfig`) rather
    than clamping themselves -- this stays the single gate.

    Every command path must end here -- callers producing gimbal targets from
    mocap should clamp last, after any scaling or resampling.
    """
    yaw_low, yaw_high = _resolve_limits(yaw_limits_deg, YAW_LIMIT_DEG, margin_deg, "yaw")
    pitch_low, pitch_high = _resolve_limits(pitch_limits_deg, PITCH_LIMIT_DEG, margin_deg, "pitch")
    return (
        np.clip(yaw_deg, yaw_low, yaw_high),
        np.clip(pitch_deg, pitch_low, pitch_high),
    )


def fit_to_envelope(
    yaw_deg: np.ndarray,
    pitch_deg: np.ndarray,
    mode: str = "clamp",
    margin_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Bring a track inside the gimbal's soft limits and report what it cost.

    ``"clamp"`` (default, and the shipping policy) saturates at the limit via
    :func:`clamp_to_limits`: full amplitude everywhere the take is legal, a flat
    top where it is not. ``"scale"`` instead shrinks each axis uniformly -- it
    keeps the shape of an over-range take at reduced amplitude, which is useful
    when authoring a motion but is *not* the safety behaviour. ``"none"`` passes
    the track through so the raw excursion stays visible in a plot; it must not
    reach hardware.
    """
    limits = {"yaw": YAW_LIMIT_DEG - margin_deg, "pitch": PITCH_LIMIT_DEG - margin_deg}
    peaks = {"yaw": float(np.abs(yaw_deg).max()), "pitch": float(np.abs(pitch_deg).max())}
    factors = {"yaw": 1.0, "pitch": 1.0}

    if mode == "clamp":
        out_yaw, out_pitch = clamp_to_limits(yaw_deg, pitch_deg, margin_deg)
    elif mode == "scale":
        factors = {
            axis: min(1.0, limits[axis] / peaks[axis]) if peaks[axis] > 0 else 1.0
            for axis in limits
        }
        out_yaw = yaw_deg * factors["yaw"]
        out_pitch = pitch_deg * factors["pitch"]
    elif mode == "none":
        out_yaw, out_pitch = yaw_deg, pitch_deg
    else:
        raise ValueError(f"unknown mode {mode!r}; expected clamp, scale or none")

    outside = {
        "yaw": int(np.sum(np.abs(yaw_deg) > limits["yaw"])),
        "pitch": int(np.sum(np.abs(pitch_deg) > limits["pitch"])),
    }
    report = {
        "mode": mode,
        "margin_deg": margin_deg,
        "peak_deg": peaks,
        "scale": factors,
        "frames_outside": outside,
        "clamped_deg": {
            "yaw": max(0.0, peaks["yaw"] - limits["yaw"]) if mode == "clamp" else 0.0,
            "pitch": max(0.0, peaks["pitch"] - limits["pitch"]) if mode == "clamp" else 0.0,
        },
    }
    return out_yaw, out_pitch, report
