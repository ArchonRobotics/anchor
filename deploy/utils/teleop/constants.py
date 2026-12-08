# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Shared constants for the teleop subsystem."""

from __future__ import annotations

# ── SMPL 24-joint skeleton ──────────────────────────────────────────────────

SMPL_JOINT_NAMES: list[str] = [
    "pelvis",          # 0
    "left_hip",        # 1
    "right_hip",       # 2
    "spine1",          # 3
    "left_knee",       # 4
    "right_knee",      # 5
    "spine2",          # 6
    "left_ankle",      # 7
    "right_ankle",     # 8
    "spine3",          # 9
    "left_foot",       # 10
    "right_foot",      # 11
    "neck",            # 12
    "left_collar",     # 13
    "right_collar",    # 14
    "head",            # 15
    "left_shoulder",   # 16
    "right_shoulder",  # 17
    "left_elbow",      # 18
    "right_elbow",     # 19
    "left_wrist",      # 20
    "right_wrist",     # 21
    "left_thumb_tip",  # 22  (SMPL-X joint 39)
    "right_thumb_tip", # 23  (SMPL-X joint 54)
]

SMPL_NUM_JOINTS: int = len(SMPL_JOINT_NAMES)

SMPL_PARENT_INDICES: list[int] = [
    -1,  # 0  pelvis (root)
     0,  # 1  left_hip       → pelvis
     0,  # 2  right_hip      → pelvis
     0,  # 3  spine1         → pelvis
     1,  # 4  left_knee      → left_hip
     2,  # 5  right_knee     → right_hip
     3,  # 6  spine2         → spine1
     4,  # 7  left_ankle     → left_knee
     5,  # 8  right_ankle    → right_knee
     6,  # 9  spine3         → spine2
     7,  # 10 left_foot      → left_ankle
     8,  # 11 right_foot     → right_ankle
     9,  # 12 neck           → spine3
     9,  # 13 left_collar    → spine3
     9,  # 14 right_collar   → spine3
    12,  # 15 head           → neck
    13,  # 16 left_shoulder  → left_collar
    14,  # 17 right_shoulder → right_collar
    16,  # 18 left_elbow     → left_shoulder
    17,  # 19 right_elbow    → right_shoulder
    18,  # 20 left_wrist     → left_elbow
    19,  # 21 right_wrist    → right_elbow
    20,  # 22 left_hand      → left_wrist
    21,  # 23 right_hand     → right_wrist
]

SMPL_BONES: list[tuple[int, int]] = [
    (i, SMPL_PARENT_INDICES[i])
    for i in range(len(SMPL_PARENT_INDICES))
    if SMPL_PARENT_INDICES[i] >= 0
]

# Limb groups for color coding: group name → (joint indices, RGB color)
SMPL_LIMB_GROUPS: dict[str, tuple[list[int], list[int]]] = {
    "spine":     ([0, 3, 6, 9, 12, 15], [220, 220, 220]),
    "left_leg":  ([1, 4, 7, 10],        [100, 180, 255]),
    "right_leg": ([2, 5, 8, 11],        [255, 100, 100]),
    "left_arm":  ([13, 16, 18, 20, 22], [80, 220, 120]),
    "right_arm": ([14, 17, 19, 21, 23], [255, 180, 50]),
}

SMPL_LOWER_BODY_INDICES: list[int] = [0, 1, 2, 4, 5, 7, 8, 10, 11]


# ── BVH 59-joint mocap skeleton (Noitom / Axis Studio) ────────────────────

BVH_JOINT_NAMES: list[str] = [
    "Hips",              # 0   root
    "RightUpLeg",        # 1
    "RightLeg",          # 2
    "RightFoot",         # 3
    "LeftUpLeg",         # 4
    "LeftLeg",           # 5
    "LeftFoot",          # 6
    "Spine",             # 7
    "Spine1",            # 8
    "Spine2",            # 9
    "Neck",              # 10
    "Neck1",             # 11
    "Head",              # 12
    "RightShoulder",     # 13
    "RightArm",          # 14
    "RightForeArm",      # 15
    "RightHand",         # 16
    "RightHandThumb1",   # 17
    "RightHandThumb2",   # 18
    "RightHandThumb3",   # 19
    "RightInHandIndex",  # 20
    "RightHandIndex1",   # 21
    "RightHandIndex2",   # 22
    "RightHandIndex3",   # 23
    "RightInHandMiddle", # 24
    "RightHandMiddle1",  # 25
    "RightHandMiddle2",  # 26
    "RightHandMiddle3",  # 27
    "RightInHandRing",   # 28
    "RightHandRing1",    # 29
    "RightHandRing2",    # 30
    "RightHandRing3",    # 31
    "RightInHandPinky",  # 32
    "RightHandPinky1",   # 33
    "RightHandPinky2",   # 34
    "RightHandPinky3",   # 35
    "LeftShoulder",      # 36
    "LeftArm",           # 37
    "LeftForeArm",       # 38
    "LeftHand",          # 39
    "LeftHandThumb1",    # 40
    "LeftHandThumb2",    # 41
    "LeftHandThumb3",    # 42
    "LeftInHandIndex",   # 43
    "LeftHandIndex1",    # 44
    "LeftHandIndex2",    # 45
    "LeftHandIndex3",    # 46
    "LeftInHandMiddle",  # 47
    "LeftHandMiddle1",   # 48
    "LeftHandMiddle2",   # 49
    "LeftHandMiddle3",   # 50
    "LeftInHandRing",    # 51
    "LeftHandRing1",     # 52
    "LeftHandRing2",     # 53
    "LeftHandRing3",     # 54
    "LeftInHandPinky",   # 55
    "LeftHandPinky1",    # 56
    "LeftHandPinky2",    # 57
    "LeftHandPinky3",    # 58
]

BVH_NUM_JOINTS: int = len(BVH_JOINT_NAMES)

BVH_PARENT_INDICES: list[int] = [
    -1,  # 0  Hips (root)
     0,  # 1  RightUpLeg       → Hips
     1,  # 2  RightLeg         → RightUpLeg
     2,  # 3  RightFoot        → RightLeg
     0,  # 4  LeftUpLeg        → Hips
     4,  # 5  LeftLeg          → LeftUpLeg
     5,  # 6  LeftFoot         → LeftLeg
     0,  # 7  Spine            → Hips
     7,  # 8  Spine1           → Spine
     8,  # 9  Spine2           → Spine1
     9,  # 10 Neck             → Spine2
    10,  # 11 Neck1            → Neck
    11,  # 12 Head             → Neck1
     9,  # 13 RightShoulder    → Spine2
    13,  # 14 RightArm         → RightShoulder
    14,  # 15 RightForeArm     → RightArm
    15,  # 16 RightHand        → RightForeArm
    16,  # 17 RightHandThumb1  → RightHand
    17,  # 18 RightHandThumb2  → RightHandThumb1
    18,  # 19 RightHandThumb3  → RightHandThumb2
    16,  # 20 RightInHandIndex → RightHand
    20,  # 21 RightHandIndex1  → RightInHandIndex
    21,  # 22 RightHandIndex2  → RightHandIndex1
    22,  # 23 RightHandIndex3  → RightHandIndex2
    16,  # 24 RightInHandMiddle → RightHand
    24,  # 25 RightHandMiddle1 → RightInHandMiddle
    25,  # 26 RightHandMiddle2 → RightHandMiddle1
    26,  # 27 RightHandMiddle3 → RightHandMiddle2
    16,  # 28 RightInHandRing  → RightHand
    28,  # 29 RightHandRing1   → RightInHandRing
    29,  # 30 RightHandRing2   → RightHandRing1
    30,  # 31 RightHandRing3   → RightHandRing2
    16,  # 32 RightInHandPinky → RightHand
    32,  # 33 RightHandPinky1  → RightInHandPinky
    33,  # 34 RightHandPinky2  → RightHandPinky1
    34,  # 35 RightHandPinky3  → RightHandPinky2
     9,  # 36 LeftShoulder     → Spine2
    36,  # 37 LeftArm          → LeftShoulder
    37,  # 38 LeftForeArm      → LeftArm
    38,  # 39 LeftHand         → LeftForeArm
    39,  # 40 LeftHandThumb1   → LeftHand
    40,  # 41 LeftHandThumb2   → LeftHandThumb1
    41,  # 42 LeftHandThumb3   → LeftHandThumb2
    39,  # 43 LeftInHandIndex  → LeftHand
    43,  # 44 LeftHandIndex1   → LeftInHandIndex
    44,  # 45 LeftHandIndex2   → LeftHandIndex1
    45,  # 46 LeftHandIndex3   → LeftHandIndex2
    39,  # 47 LeftInHandMiddle → LeftHand
    47,  # 48 LeftHandMiddle1  → LeftInHandMiddle
    48,  # 49 LeftHandMiddle2  → LeftHandMiddle1
    49,  # 50 LeftHandMiddle3  → LeftHandMiddle2
    39,  # 51 LeftInHandRing   → LeftHand
    51,  # 52 LeftHandRing1    → LeftInHandRing
    52,  # 53 LeftHandRing2    → LeftHandRing1
    53,  # 54 LeftHandRing3    → LeftHandRing2
    39,  # 55 LeftInHandPinky  → LeftHand
    55,  # 56 LeftHandPinky1   → LeftInHandPinky
    56,  # 57 LeftHandPinky2   → LeftHandPinky1
    57,  # 58 LeftHandPinky3   → LeftHandPinky2
]

BVH_BONES: list[tuple[int, int]] = [
    (i, BVH_PARENT_INDICES[i])
    for i in range(len(BVH_PARENT_INDICES))
    if BVH_PARENT_INDICES[i] >= 0
]

BVH_LIMB_GROUPS: dict[str, tuple[list[int], list[int]]] = {
    "spine":      ([0, 7, 8, 9, 10, 11, 12],                                   [220, 220, 220]),
    "left_leg":   ([4, 5, 6],                                                   [100, 180, 255]),
    "right_leg":  ([1, 2, 3],                                                   [255, 100, 100]),
    "left_arm":   ([36, 37, 38, 39],                                            [80, 220, 120]),
    "right_arm":  ([13, 14, 15, 16],                                            [255, 180, 50]),
    "left_hand":  (list(range(40, 59)),                                         [60, 180, 100]),
    "right_hand": (list(range(17, 36)),                                         [220, 150, 40]),
}


# ── BVH → SMPL joint mapping ─────────────────────────────────────────────────
# SMPL 24-joint is the canonical skeleton; this maps each SMPL joint index to
# the corresponding BVH 59-joint index.  Joints without a direct BVH match use
# the closest anatomical proxy (noted inline).

SMPL_TO_BVH_INDICES: dict[int, int] = {
    0:  0,   # pelvis        ← Hips
    1:  4,   # left_hip      ← LeftUpLeg
    2:  1,   # right_hip     ← RightUpLeg
    3:  7,   # spine1        ← Spine
    4:  5,   # left_knee     ← LeftLeg
    5:  2,   # right_knee    ← RightLeg
    6:  8,   # spine2        ← Spine1
    7:  6,   # left_ankle    ← LeftFoot
    8:  3,   # right_ankle   ← RightFoot
    9:  9,   # spine3        ← Spine2
    10: 6,   # left_foot     ← LeftFoot  (no toe joint in BVH 59; reuse ankle)
    11: 3,   # right_foot    ← RightFoot (no toe joint in BVH 59; reuse ankle)
    12: 10,  # neck          ← Neck
    13: 36,  # left_collar   ← LeftShoulder
    14: 13,  # right_collar  ← RightShoulder
    15: 12,  # head          ← Head
    16: 37,  # left_shoulder ← LeftArm
    17: 14,  # right_shoulder← RightArm
    18: 38,  # left_elbow    ← LeftForeArm
    19: 15,  # right_elbow   ← RightForeArm
    20: 39,  # left_wrist    ← LeftHand
    21: 16,  # right_wrist   ← RightHand
    22: 42,  # left_thumb_tip← LeftHandThumb3  (fingertip)
    23: 19,  # right_thumb_tip← RightHandThumb3 (fingertip)
}

BVH_TO_SMPL_INDICES: dict[int, int] = {
    bvh: smpl for smpl, bvh in SMPL_TO_BVH_INDICES.items()
}

SMPL_TO_BVH_NAMES: dict[str, str] = {
    SMPL_JOINT_NAMES[s]: BVH_JOINT_NAMES[b]
    for s, b in SMPL_TO_BVH_INDICES.items()
}
