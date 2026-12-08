# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Stand a tracked skeleton on its grounded foot (``--kinematic-global``).

A body tracker reports every joint in *its* world: for PICO that is the
headset's own frame, whose origin is wherever the headset happened to be when
the app started. Across the takes in ``outputs/pico_skeleton`` the floor sits
anywhere from z = -0.96 m to -1.74 m in that frame, and the feet slide while
they are supposedly planted (p90 0.49 m/s while stepping). Everything the
sparse-teleop consumer reads is the H-prime *global* position, so both defects
land on the robot as a pelvis height that depends on where the headset booted
and as walking targets that drift away from the legs' own motion.

This module replaces the skeleton's per-frame *translation* with one derived
from the joints themselves, under the single assumption ``replay_odom.py --z
proprio`` makes for the robot: the lowest foot joint is on the floor, and a
foot on the floor does not move. Per frame ``k`` with ``P_k`` the ``(J, 3)``
joint positions in a z-up frame::

    floor:    floor_k = min_j∈feet P_k[j].z
              t_k.z   = ground_z - floor_k
    no-slip:  c_k     = argmin_j∈feet |P_k[j].xy - P_{k-1}[j].xy|
                        (ties -> the joint lower above its frame's floor)
              t_k.xy  = t_{k-1}.xy - (P_k[c_k].xy - P_{k-1}[c_k].xy),   t_0.xy = 0
    output:   Q_k     = P_k + t_k

The contact joint is the foot joint that moved least over the step, not the
lowest one. Height is a poor witness on this data: PICO's legs are estimated
without leg trackers, and the swinging foot is routinely reported *below* the
planted one (by more than 3 cm in a good share of walking steps), so "the
lower foot" anchors the foot that is in flight and the body lurches. Motion is
unambiguous: in the tracker's world a planted foot is still, a swinging foot
moves at 1-3 m/s, and the two are never confused except at toe-off and
heel-strike, where both are nearly still and either pick subtracts nearly
nothing. The rule is therefore self-limiting -- a wrong pick can only cost the
displacement of a joint that was itself barely moving. Its raw horizontal
displacement over the step is what the tracker says a planted foot did;
subtracting it from every joint makes that foot stand still and moves the
body by exactly the amount the legs account for. The horizontal offset is an
integral of per-step displacements, so it is continuous by construction -- a
contact switch never causes a jump -- and its cost is the usual one of
kinematic odometry: contact-joint jitter accumulates as a slow random walk.
The height is per frame, not integrated, and measured above each frame's own
floor so vertical jitter of the tracker's origin cannot sway the tie-break.

What no rule can fix: steps in which every foot joint moves. On real headset
dumps that is ~11% of walking steps, in isolated single frames (median 11 ms,
never longer than 0.14 s) where the whole lower body glides ~0.4 cm along the
head's direction -- the synthesized legs catching up with the headset. The
least-moving joint is subtracted anyway, which is the pick that alters the raw
motion least; ``report["contact_displacement"]`` lets a caller count how often
it had to.

Only the translation changes. ``Q_k - Q_k[i]`` equals ``P_k - P_k[i]`` for
every joint ``i``, and rotations are not touched, so the relative pose that the
scaler sees is bit-for-bit the recording's.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from deploy.utils.teleop.constants import SMPL_JOINT_NAMES

# The foot joints of a PICO / SMPL-24 body: both ankles and both toe joints.
# The lowest of the four is the contact; standing flat it is a toe joint, at
# heel strike an ankle, and either way it is the part of the foot on the floor.
PICO_FOOT_JOINTS: tuple[int, ...] = tuple(
    SMPL_JOINT_NAMES.index(name)
    for name in ("left_ankle", "right_ankle", "left_foot", "right_foot")
)
assert PICO_FOOT_JOINTS == (7, 8, 10, 11)


def kinematic_global_offsets(
    positions: np.ndarray,
    *,
    contact_joints: Sequence[int],
    ground_z: float = 0.0,
    motion_reference: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Per-frame translations that stand ``positions`` on the grounded foot.

    ``positions`` is ``(n, J, 3)`` in a z-up frame. Returns ``(offsets, report)``
    with ``offsets`` of shape ``(n, 3)`` such that ``positions + offsets[:, None]``
    satisfies the floor and no-slip constraints above, and ``report`` carrying
    the ``(n - 1,)`` contact joint chosen for every step, the ``(n - 1, 2)``
    horizontal displacement removed at each step (``slide_xy``) and its norm
    (``contact_displacement``), and the ``(n,)`` raw height of the lowest foot
    joint (the datum the floor constraint replaced).

    ``motion_reference`` (same shape as ``positions``) is the skeleton whose
    feet witness the contact: the no-slip rule picks the contact joint and
    reads its displacement there, while the floor still comes from
    ``positions``. Use it when ``positions`` is a rebuilt skeleton whose feet
    are not the tracker's -- ``--smpl-fk`` forward-kinematics the feet from
    the pelvis through SMPL bone lengths, so with a shin 4 cm shorter than the
    operator's the FK foot slides along the stance leg's rotation while the
    device's own foot stands still (2 cm/s median on a real dump, 0.23 m of
    pelvis path drift over 93 s). The device feet are the tracker's best
    statement of where the body stood; the rebuilt skeleton only changes bone
    lengths, so it is stood on the ground by its own feet but moved by the
    device's.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[0] < 1 or positions.shape[2] != 3:
        raise ValueError(f"positions must be (n >= 1, J, 3), got {positions.shape}")
    if not np.isfinite(positions).all():
        raise ValueError("positions contain NaN or Inf")
    contact = np.asarray(list(contact_joints), dtype=np.int64)
    if contact.size == 0:
        raise ValueError("contact_joints must name at least one joint")
    if np.any(contact < 0) or np.any(contact >= positions.shape[1]):
        raise ValueError(
            f"contact_joints {contact.tolist()} out of range for {positions.shape[1]} joints"
        )
    if motion_reference is None:
        reference = positions
    else:
        reference = np.asarray(motion_reference, dtype=np.float64)
        if reference.shape != positions.shape:
            raise ValueError(
                f"motion_reference must match positions {positions.shape}, got {reference.shape}"
            )
        if not np.isfinite(reference).all():
            raise ValueError("motion_reference contains NaN or Inf")

    feet_z = positions[:, contact, 2]  # (n, len(contact))
    raw_floor = feet_z.min(axis=1)  # (n,)

    # Contact for step k-1 -> k: the foot joint that moved least horizontally,
    # on the reference skeleton. Ties (exactly equal displacements, e.g. a rig
    # standing still) go to the joint lower above its frame's floor; the
    # clearance is per frame so vertical jitter of the tracker's origin cannot
    # sway that tie-break.
    step_xy = reference[1:, contact, :2] - reference[:-1, contact, :2]  # (n - 1, J, 2)
    displacement = np.linalg.norm(step_xy, axis=-1)  # (n - 1, len(contact))
    reference_z = reference[:, contact, 2]
    clearance = reference_z - reference_z.min(axis=1, keepdims=True)
    step_clearance = np.maximum(clearance[:-1], clearance[1:])
    order = np.lexsort((step_clearance, displacement), axis=-1)  # (n - 1, len(contact))
    pick = order[:, 0]
    contact_per_step = contact[pick]  # (n - 1,)
    rows = np.arange(len(positions) - 1)
    slide = step_xy[rows, pick]

    offsets = np.zeros((len(positions), 3), dtype=np.float64)
    offsets[:, 2] = float(ground_z) - raw_floor
    offsets[1:, :2] = -np.cumsum(slide, axis=0)
    return offsets, {
        "contact_joint": contact_per_step,
        "slide_xy": slide,
        "contact_displacement": displacement[rows, pick],
        "raw_floor_z": raw_floor,
    }


class KinematicGlobalTracker:
    """:func:`kinematic_global_offsets` one frame at a time, for a live stream.

    Feed each new frame to :meth:`update` and add the returned ``(3,)`` offset
    to every joint. The arithmetic is the batch function's, step for step, so
    a stream and a recording of the same frames land on the same offsets;
    frames the tracker never sees (a dropout) are simply treated as adjacent
    to the next one, as the batch function treats a recording with holes.
    """

    def __init__(self, *, contact_joints: Sequence[int], ground_z: float = 0.0) -> None:
        self.contact = np.asarray(list(contact_joints), dtype=np.int64)
        if self.contact.size == 0:
            raise ValueError("contact_joints must name at least one joint")
        self.ground_z = float(ground_z)
        self._previous: np.ndarray | None = None  # the last reference frame's contact joints
        self._offset_xy = np.zeros(2, dtype=np.float64)
        self.steps = 0
        self.last_contact_joint: int | None = None
        self.last_contact_displacement = 0.0

    def update(
        self, positions: np.ndarray, motion_reference: np.ndarray | None = None
    ) -> np.ndarray:
        """Offset ``(3,)`` that stands this frame on its grounded foot."""
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"positions must be (J, 3), got {positions.shape}")
        if not np.isfinite(positions).all():
            raise ValueError("positions contain NaN or Inf")
        if np.any(self.contact >= positions.shape[0]):
            raise ValueError(
                f"contact_joints {self.contact.tolist()} out of range for {positions.shape[0]} joints"
            )
        if motion_reference is None:
            reference = positions
        else:
            reference = np.asarray(motion_reference, dtype=np.float64)
            if reference.shape != positions.shape:
                raise ValueError(
                    f"motion_reference must match positions {positions.shape}, got {reference.shape}"
                )
            if not np.isfinite(reference).all():
                raise ValueError("motion_reference contains NaN or Inf")

        feet = reference[self.contact]  # (len(contact), 3)
        if self._previous is not None:
            step_xy = feet[:, :2] - self._previous[:, :2]
            displacement = np.linalg.norm(step_xy, axis=-1)
            clearance_now = feet[:, 2] - feet[:, 2].min()
            clearance_before = self._previous[:, 2] - self._previous[:, 2].min()
            step_clearance = np.maximum(clearance_before, clearance_now)
            pick = int(np.lexsort((step_clearance, displacement))[0])
            self._offset_xy = self._offset_xy - step_xy[pick]
            self.steps += 1
            self.last_contact_joint = int(self.contact[pick])
            self.last_contact_displacement = float(displacement[pick])
        self._previous = feet.copy()

        floor = positions[self.contact, 2].min()
        return np.array([self._offset_xy[0], self._offset_xy[1], self.ground_z - floor])


def stand_on_grounded_foot(
    positions: np.ndarray,
    *,
    contact_joints: Sequence[int],
    ground_z: float = 0.0,
    motion_reference: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """``positions`` translated per frame onto the grounded foot; see the module doc.

    Returns ``(translated_positions, offsets, report)``.
    """
    offsets, report = kinematic_global_offsets(
        positions,
        contact_joints=contact_joints,
        ground_z=ground_z,
        motion_reference=motion_reference,
    )
    translated = np.asarray(positions, dtype=np.float64) + offsets[:, None, :]
    return translated, offsets, report
