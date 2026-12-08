# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Full-hand retargeting for the mocap streamers (dex-retargeting only).

The streamers (``mocap_zmq_streamer.py`` / ``human_scaled_zmq_streamer.py``)
run BVH forward kinematics once per frame and hand the world-space joint poses
to a :class:`DexHandRetargeter`.  The retargeter turns them into the two 6-DOF
normalized position vectors published as ``left_hand_revo2`` /
``right_hand_revo2`` and consumed by the Revo2 bridge.

Output slot order (both hands, [0, 1] each, matching ``revo2_hand_model``'s
motor order [Thumb(flex), ThumbAux(rotation), Index, Middle, Ring, Pinky]):

    [thumb_flex, thumb_rot, index, middle, ring, pinky]

where ``thumb_flex`` drives ``thumb_proximal`` (curl) and ``thumb_rot`` drives
``thumb_metacarpal`` (opposition -- the jaw the four fingers close against).

Retargeting is optimizer-based fingertip retargeting via the
``dex-retargeting`` library (DexPilot by default): human fingertip positions
are expressed in the robot hand base frame, scaled by the measured human/robot
hand-size ratio and fed to a per-hand differential-IK optimizer over the Revo2
URDF.

The legacy ``direct`` flexion-angle mapping has been removed on purpose: it
must never run silently in place of dex again.  Construction FAILS HARD when
the ``dex_retargeting`` package or the Revo2 URDFs are missing — install both
with ``install_scripts/install_dex_retargeting.sh``.
"""

from __future__ import annotations

import os

import numpy as np

from deploy.utils.teleop.constants import (
    BVH_JOINT_NAMES,
    BVH_PARENT_INDICES,
)

# ── Skeleton indices (derived by joint name — no hardcoded numbers) ─────────

_SIDES = ("left", "right")
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _bvh_index(joint_name: str) -> int:
    return BVH_JOINT_NAMES.index(joint_name)


def _finger_chain(side: str, finger: str) -> list[int]:
    """Indices of the three phalanx joints of one finger (proximal→distal)."""
    prefix = side.capitalize() + "Hand" + finger.capitalize()
    return [_bvh_index(f"{prefix}{i}") for i in (1, 2, 3)]


# Per-DOF joint chains in output slot order, for diagnostics that want the raw
# human flexion behind each output slot. ``thumb_flex`` is the full thumb chain
# (curl); ``thumb_rot`` is the thumb CMC joint alone (opposition); the four
# fingers each use their three phalanx joints.
#
# The order here has to match ``_SLOT_JOINT_SUFFIXES``, which is what actually
# decides the output -- these two used to disagree about which thumb slot was
# which, so every diagnostic plotted the two thumb DOFs under swapped names.
_DOF_CHAINS: dict[str, list[list[int]]] = {
    side: [
        _finger_chain(side, "thumb"),        # thumb_flex  -> thumb_proximal
        [_finger_chain(side, "thumb")[0]],   # thumb_rot   -> thumb_metacarpal
        _finger_chain(side, "index"),
        _finger_chain(side, "middle"),
        _finger_chain(side, "ring"),
        _finger_chain(side, "pinky"),
    ]
    for side in _SIDES
}

# Wrist and knuckle joints used to build the palm-orientation frame.
_PALM_JOINTS: dict[str, dict[str, int]] = {
    side: {
        "wrist": _bvh_index(side.capitalize() + "Hand"),
        "index": _finger_chain(side, "index")[0],
        "middle": _finger_chain(side, "middle")[0],
        "ring": _finger_chain(side, "ring")[0],
    }
    for side in _SIDES
}

# ── Dex strategy constants ────────────────────────────────────────────────────

# BVH has no fingertip end sites; the fingertip is estimated by extending the
# distal joint along its own orientation by this fraction of the middle-phalanx
# length (anthropometric distal/middle phalanx length ratio).
_DISTAL_TO_MIDDLE_PHALANX_RATIO = 0.8

# BVH world positions are centimeters; the URDF / optimizer work in meters.
_CM_TO_M = 0.01

# Sanity floor for the measured human hand length (wrist→middle fingertip)
# when computing the human→robot scale on the first frame.
_MIN_HUMAN_HAND_LENGTH_M = 0.05

# DexPilot pinch-projection thresholds, in meters of *unscaled human* thumb→tip
# distance (the optimizer evaluates them before applying the human→robot
# scale, so ``dex_scale`` does not affect them).  Projection turns on below
# ``PROJECT`` and snaps the pair to contact with a near-hard weight; it stays
# on (latched) until the pair opens beyond ``ESCAPE``.  Library defaults are
# 0.03 / 0.05.
#
# Chosen against tools/hand_diag session_2026-08-31_20-05-28 measurements:
# a closed FIST measures ~3.6 cm thumb-index, and projection firing inside a
# fist tears it apart (verified offline: four fingers dropped from 0.84–0.95
# to 0.43–0.58).  Both thresholds therefore sit BELOW 3.6 cm — ESCAPE too,
# so a latched pinch releases as soon as the hand leaves pinch range instead
# of dragging the projection into a subsequent grasp.
#
# ⚠ Known limitation, same session: that operator's RIGHT glove bottomed out
# at 3.3–3.6 cm on a full thumb-index pinch (left hand: 0.9 cm), so its
# pinches sit right at / above the trigger and may not snap.  That is a glove
# calibration problem; fix it on the glove side, not by widening the trigger
# past the fist distance.
_DEXPILOT_PROJECT_DIST_M = 0.03
_DEXPILOT_ESCAPE_DIST_M = 0.035

# Human keypoints are laid out as the MediaPipe 21-point hand so that the
# ``dex_retargeting`` optimizers' default human-index tables apply directly.
_MEDIAPIPE_NUM_KEYPOINTS = 21
_MEDIAPIPE_WRIST_INDEX = 0
_MEDIAPIPE_TIP_INDICES = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
_FINGER_BY_TIP_INDEX = {v: k for k, v in _MEDIAPIPE_TIP_INDICES.items()}

# Fingers whose scale is corrected per finger.  The thumb is deliberately left
# on the global scale: its wrist→tip reach is not what drives it (DexPilot's
# pinch projection is), and the human wrist→thumb-tip length is strongly
# dependent on thumb abduction, so measuring it on one frame is unreliable.
_PER_FINGER_SCALE_FINGERS = ("index", "middle", "ring", "pinky")

# Output slots → Revo2 URDF actuated joints (see ``revo2_hand_model._driven``:
# slot 0 drives ``thumb_proximal``, slot 1 drives ``thumb_metacarpal``, and the
# four fingers each drive their ``*_proximal`` joint; distal joints mimic).
_SLOT_JOINT_SUFFIXES = (
    "thumb_proximal_joint",
    "thumb_metacarpal_joint",
    "index_proximal_joint",
    "middle_proximal_joint",
    "ring_proximal_joint",
    "pinky_proximal_joint",
)

# Default Revo2 URDF location (same package as revo2_hand_model / tactile HUD).
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
_DEFAULT_URDF_DIR = os.path.join(
    _REPO_ROOT, "external_dependencies", "revo2_description", "urdf"
)


# ── Shared geometry helpers ──────────────────────────────────────────────────


def _chain_flexion_raw(chain: list[int], world_rot_bvh: np.ndarray) -> float:
    """Sum the total local-rotation angle along a finger joint chain.

    Not used by the dex retargeter itself; kept as an analysis helper for
    offline diagnostics (e.g. ``tools/hand_diag``) that quantify raw mocap
    finger flexion independently of the optimizer.
    """
    total = 0.0
    for idx in chain:
        parent = BVH_PARENT_INDICES[idx]
        local_rot = world_rot_bvh[parent].T @ world_rot_bvh[idx]
        angle = np.arccos(np.clip((np.trace(local_rot) - 1.0) / 2.0, -1.0, 1.0))
        total += angle
    return total


def _palm_basis(points: dict[str, np.ndarray]) -> np.ndarray:
    """Orthonormal palm frame [forward, palm normal, lateral] as columns.

    Built from the wrist and the index / middle / ring knuckle positions.  The
    same construction applied to the human hand (per frame) and to the robot
    hand (zero pose, once) yields the alignment rotation between the two.
    """
    forward = points["middle"] - points["wrist"]
    forward = forward / np.linalg.norm(forward)
    across = points["index"] - points["ring"]
    normal = np.cross(across, forward)
    normal = normal / np.linalg.norm(normal)
    return np.stack([forward, normal, np.cross(forward, normal)], axis=1)


def _estimate_fingertip(
    world_pos: np.ndarray, world_rot: np.ndarray, chain: list[int]
) -> np.ndarray:
    """Estimate the fingertip position from the last two chain joints.

    The distal phalanx direction is taken from the distal joint's own world
    orientation (rather than extending the middle phalanx in a straight line,
    which over-estimates the wrist→tip distance whenever the distal joint is
    curled, e.g. in a fist).
    """
    mid, dist = chain[-2], chain[-1]
    middle_phalanx = world_pos[dist] - world_pos[mid]
    direction_local = world_rot[mid].T @ middle_phalanx
    return world_pos[dist] + (
        world_rot[dist] @ direction_local
    ) * _DISTAL_TO_MIDDLE_PHALANX_RATIO


# ── dex-retargeting (optimizer-based) ────────────────────────────────────────


class DexHandRetargeter:
    """Fingertip retargeting through the ``dex-retargeting`` library.

    Per hand, human fingertip positions are expressed in the Revo2 base frame
    (via palm-frame alignment), scaled by the human→robot hand-size ratio, and
    solved by a differential-IK optimizer over the hand URDF.  The optimizer
    type follows the library's taxonomy:

    - ``dexpilot`` (default): wrist→tip vector matching plus DexPilot's
      fingertip-clustering projection, which snaps near-pinches to contact.
    - ``vector``: plain wrist→tip vector matching.
    - ``position``: absolute fingertip position matching.

    The human→robot scale is measured once on the first frame (robot hand
    length / human hand length, both wrist→middle-fingertip) and multiplied by
    ``scale_multiplier`` — the main tightness knob: >1 closes grasps harder at
    the cost of a more curled rest pose, <1 the opposite.

    A single scale would assume the human and the robot share the same
    proportions between fingers.  They do not: the Revo2 pinky is ~0.89 of its
    own middle finger where a human pinky is ~0.79 of theirs, so a scale
    calibrated on the middle finger alone leaves the pinky's target shorter than
    it can reach straight, and it curls even for a flat human hand.  Each finger
    is therefore corrected by its own human→robot ratio; see
    :meth:`_lock_finger_corrections`.
    """

    def __init__(
        self,
        dex_type: str = "dexpilot",
        scale_multiplier: float = 0.9,
        urdf_dir: str | None = None,
    ) -> None:
        # Imported lazily so this module stays importable in environments
        # without the dependency (e.g. trigger-only teleop); constructing the
        # retargeter without it is a hard error — never a silent fallback.
        try:
            from dex_retargeting.retargeting_config import RetargetingConfig
        except ImportError as exc:
            raise ImportError(
                "dex_retargeting is required for full-hand retargeting (the "
                "legacy direct mapping has been removed). Install it into the "
                "robot venv with: bash install_scripts/install_dex_retargeting.sh"
            ) from exc

        if dex_type not in ("dexpilot", "vector", "position"):
            raise ValueError(f"Unknown dex retargeting type: {dex_type!r}")
        self.dex_type = dex_type
        self.scale_multiplier = float(scale_multiplier)
        urdf_dir = urdf_dir or _DEFAULT_URDF_DIR

        tip_indices = np.array([_MEDIAPIPE_TIP_INDICES[f] for f in _FINGERS])
        self._retargetings: dict[str, object] = {}
        self._slot_joint_names: dict[str, list[str]] = {}
        self._slot_upper_limits: dict[str, np.ndarray] = {}
        self._robot_palm_basis: dict[str, np.ndarray] = {}
        self._robot_hand_length_m: dict[str, float] = {}
        self._robot_finger_length_m: dict[str, dict[str, float]] = {}
        # Human→robot scale, locked on the first frame (None until then).
        self._scale: dict[str, float] | None = None
        # Per-row multiplier applied to the reference vectors; locked together
        # with ``_scale``.
        self._ref_row_scale: dict[str, np.ndarray] = {}

        for side in _SIDES:
            urdf_path = os.path.join(urdf_dir, f"revo2_{side}_hand.urdf")
            if not os.path.isfile(urdf_path):
                raise FileNotFoundError(
                    f"Revo2 URDF not found: {urdf_path} — sync revo2_description "
                    "into release/external_dependencies/ (see "
                    "install_scripts/install_dex_retargeting.sh)"
                )
            tip_links = [f"{side}_{f}_tip_link" for f in _FINGERS]
            slot_joints = [f"{side}_{suffix}" for suffix in _SLOT_JOINT_SUFFIXES]

            # The human→robot scale is only known after the first frame, so the
            # config is built with scaling_factor 1.0 and the measured scale is
            # written to ``optimizer.scaling`` in _lock_scale().  Keypoints must
            # stay at human scale: DexPilot's pinch-projection trigger distances
            # are evaluated on the unscaled vectors, so pre-scaling them would
            # silently shift the projection thresholds.  The position optimizer
            # has no scaling parameter (and no projection logic), so its
            # reference positions are pre-scaled in compute() instead.
            if self.dex_type == "dexpilot":
                config = RetargetingConfig(
                    type="dexpilot",
                    urdf_path=urdf_path,
                    wrist_link_name=f"{side}_base_link",
                    finger_tip_link_names=tip_links,
                    target_joint_names=slot_joints,
                    project_dist=_DEXPILOT_PROJECT_DIST_M,
                    escape_dist=_DEXPILOT_ESCAPE_DIST_M,
                )
            elif self.dex_type == "vector":
                config = RetargetingConfig(
                    type="vector",
                    urdf_path=urdf_path,
                    target_origin_link_names=[f"{side}_base_link"] * len(_FINGERS),
                    target_task_link_names=tip_links,
                    target_link_human_indices=np.stack(
                        [np.full(len(_FINGERS), _MEDIAPIPE_WRIST_INDEX), tip_indices]
                    ),
                    target_joint_names=slot_joints,
                )
            else:  # position
                config = RetargetingConfig(
                    type="position",
                    urdf_path=urdf_path,
                    target_link_names=tip_links,
                    target_link_human_indices=tip_indices,
                    target_joint_names=slot_joints,
                )
            retargeting = config.build()
            self._retargetings[side] = retargeting
            self._slot_joint_names[side] = slot_joints

            # Robot-side geometry from the optimizer's pinocchio wrapper at the
            # zero pose: palm frame for alignment, hand length for scaling, and
            # per-slot upper joint limits for [0,1] normalization.
            robot = retargeting.optimizer.robot
            robot.compute_forward_kinematics(np.zeros(robot.dof))

            def _link_position(link_name: str) -> np.ndarray:
                return robot.get_link_pose(robot.get_link_index(link_name))[:3, 3]

            palm_points = {"wrist": _link_position(f"{side}_base_link")}
            for finger in ("index", "middle", "ring"):
                palm_points[finger] = _link_position(f"{side}_{finger}_tip_link")
            self._robot_palm_basis[side] = _palm_basis(palm_points)
            self._robot_finger_length_m[side] = {
                finger: float(
                    np.linalg.norm(
                        _link_position(f"{side}_{finger}_tip_link")
                        - palm_points["wrist"]
                    )
                )
                for finger in _FINGERS
            }
            self._robot_hand_length_m[side] = self._robot_finger_length_m[side]["middle"]

            limits = robot.joint_limits  # (dof, 2) in pinocchio joint order
            upper_by_name = dict(zip(robot.dof_joint_names, limits[:, 1]))
            self._slot_upper_limits[side] = np.array(
                [upper_by_name[name] for name in slot_joints]
            )

    # ── First-frame human hand size → scale ─────────────────────────────────

    def _human_finger_length_m(
        self, world_pos: np.ndarray, side: str, finger: str
    ) -> float:
        """Wrist→fingertip length accumulated along the bone segments.

        Pose independent, unlike the straight-line distance.  The tip itself is
        not a BVH joint, so the chain is closed with the same estimated distal
        phalanx :func:`_estimate_fingertip` uses.
        """
        chain = _finger_chain(side, finger)
        points = [world_pos[_PALM_JOINTS[side]["wrist"]]]
        points += [world_pos[i] for i in chain]
        length_cm = sum(
            float(np.linalg.norm(b - a)) for a, b in zip(points[:-1], points[1:])
        )
        length_cm += _DISTAL_TO_MIDDLE_PHALANX_RATIO * float(
            np.linalg.norm(points[-1] - points[-2])
        )
        return length_cm * _CM_TO_M

    def _lock_scale(self, world_pos: np.ndarray) -> None:
        """Measure the human hand length and lock the human→robot scale."""
        self._scale = {}
        for side in _SIDES:
            human_len_m = max(
                self._human_finger_length_m(world_pos, side, "middle"),
                _MIN_HUMAN_HAND_LENGTH_M,
            )
            self._scale[side] = (
                self._robot_hand_length_m[side] / human_len_m
            ) * self.scale_multiplier
            if self.dex_type in ("dexpilot", "vector"):
                self._retargetings[side].optimizer.scaling = self._scale[side]
            print(
                f"[hand_retarget] {side}: dex scale={self._scale[side]:.3f} "
                f"(robot {self._robot_hand_length_m[side] * 100:.1f}cm / "
                f"human {human_len_m * 100:.1f}cm × {self.scale_multiplier:.2f})"
            )
            self._lock_finger_corrections(side, human_len_m, {
                finger: self._human_finger_length_m(world_pos, side, finger)
                for finger in _PER_FINGER_SCALE_FINGERS
            })

    def _lock_finger_corrections(
        self,
        side: str,
        human_middle_len_m: float,
        human_finger_len_m: dict[str, float],
    ) -> None:
        """Build the per-finger correction to the middle-derived global scale.

        ``_lock_scale`` calibrates the scale so the MIDDLE finger matches; the
        other fingers inherit it, which is only right while the human and the
        robot share the same inter-finger proportions.  The correction is each
        finger's own human→robot ratio divided by the middle finger's, so the
        middle finger is 1.0 by construction and a finger the robot has
        proportionally longer than the human gets a factor above 1.

        It is applied ONLY to the wrist→fingertip reference rows.  The
        finger-to-finger rows are left alone on purpose: DexPilot derives its
        pinch-projection trigger distances from them (unscaled), so touching
        them would silently move the projection thresholds.
        """
        robot = self._robot_finger_length_m[side]
        middle_ratio = robot["middle"] / human_middle_len_m
        correction = {
            finger: (robot[finger] / max(length, _MIN_HUMAN_HAND_LENGTH_M))
            / middle_ratio
            for finger, length in human_finger_len_m.items()
        }

        indices = self._retargetings[side].optimizer.target_link_human_indices
        if self.dex_type == "position":
            rows = np.array(
                [correction.get(_FINGER_BY_TIP_INDEX[i], 1.0) for i in indices]
            )
        else:
            origin_indices, task_indices = indices[0, :], indices[1, :]
            rows = np.ones(origin_indices.shape[0])
            for row in np.flatnonzero(origin_indices == _MEDIAPIPE_WRIST_INDEX):
                rows[row] = correction.get(
                    _FINGER_BY_TIP_INDEX[task_indices[row]], 1.0
                )
        self._ref_row_scale[side] = rows[:, None]
        print(
            f"[hand_retarget] {side}: per-finger scale correction "
            + " ".join(f"{f}={correction[f]:.3f}" for f in _PER_FINGER_SCALE_FINGERS)
        )

    # ── Per-frame keypoints in the robot base frame ──────────────────────────

    def _keypoints(
        self, side: str, world_pos: np.ndarray, world_rot: np.ndarray
    ) -> np.ndarray:
        wrist = world_pos[_PALM_JOINTS[side]["wrist"]]
        human_basis = _palm_basis(
            {name: world_pos[i] for name, i in _PALM_JOINTS[side].items()}
        )
        align = self._robot_palm_basis[side] @ human_basis.T

        # Keypoints stay at human scale (meters); see the scaling note in
        # __init__ — the optimizer applies the human→robot scale itself.
        keypoints = np.zeros((_MEDIAPIPE_NUM_KEYPOINTS, 3))
        for finger in _FINGERS:
            chain = _finger_chain(side, finger)
            tip = _estimate_fingertip(world_pos, world_rot, chain)
            keypoints[_MEDIAPIPE_TIP_INDICES[finger]] = (
                align @ (tip - wrist) * _CM_TO_M
            )
        return keypoints

    def compute(
        self, world_pos: np.ndarray, world_rot: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute hand positions for one frame.

        Args:
            world_pos: (59, 3) BVH world joint positions in cm.
            world_rot: (59, 3, 3) BVH world joint rotation matrices.

        Returns:
            (left_positions[6], right_positions[6]) float32 arrays in [0, 1],
            slot order [thumb_flex, thumb_rot, index, middle, ring, pinky].
        """
        if self._scale is None:
            self._lock_scale(world_pos)

        out = {}
        for side in _SIDES:
            keypoints = self._keypoints(side, world_pos, world_rot)
            retargeting = self._retargetings[side]
            indices = retargeting.optimizer.target_link_human_indices
            if self.dex_type == "position":
                ref_value = keypoints[indices, :] * self._scale[side]
            else:
                origin_indices, task_indices = indices[0, :], indices[1, :]
                ref_value = keypoints[task_indices, :] - keypoints[origin_indices, :]
            ref_value = ref_value * self._ref_row_scale[side]
            qpos = retargeting.retarget(ref_value)

            # ``retarget`` returns the full-DOF pose in pinocchio joint order;
            # pick the six driven joints and normalize by their upper limits.
            robot = retargeting.optimizer.robot
            value_by_name = dict(zip(robot.dof_joint_names, qpos))
            q6 = np.array(
                [value_by_name[name] for name in self._slot_joint_names[side]]
            ) / self._slot_upper_limits[side]
            out[side] = np.clip(q6, 0.0, 1.0).astype(np.float32)
        return out["left"], out["right"]

    def reset(self) -> None:
        """Re-measure the human hand scale on the next frame."""
        self._scale = None
        self._ref_row_scale = {}
