# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.

"""Validate opt-in torque limits carried by a training-aligned G1 MJCF.

Legacy scenes do not carry these fields and keep the WBC YAML limits. The new
scene names every limit explicitly, so XML actuator order is never confused with
the Unitree motor order. Validation happens before opening a viewer.
"""

import mujoco
import numpy as np
import re

from deploy.data.robot_model.supplemental_info.g1.g1_supplemental_info import (
    G1SupplementalInfo,
)


ALIGNMENT_VERSION = "anchor_training_aligned"
SOFTWARE_LIMITS = "anchor_software_torque_limits"
JOINT_ORDER = "anchor_training_joint_order"
DEFAULT_KEYFRAME = "training_default"


def training_aligned_default_keyframe(model: mujoco.MjModel) -> int:
    """Require a finite, normalized training reset state before opening a viewer."""
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, DEFAULT_KEYFRAME)
    if key_id < 0:
        raise ValueError("Training-aligned model is missing the training_default keyframe")
    if not all(np.all(np.isfinite(values[key_id])) for values in
               (model.key_qpos, model.key_qvel, model.key_ctrl, model.key_act, model.key_time)):
        raise ValueError("Training-aligned training_default keyframe contains a non-finite state")
    if not np.isclose(np.linalg.norm(model.key_qpos[key_id, 3:7]), 1, rtol=0, atol=1e-9):
        raise ValueError("Training-aligned training_default root quaternion must be normalized")
    return key_id


def training_aligned_torque_limits(model: mujoco.MjModel) -> np.ndarray | None:
    """Return validated limits in actuator order, or None for a legacy model.

    Version 1 describes the fixed-hand, floating-base G1 with 29 direct torque
    motors. All three clamping layers must agree: software, actuator ctrl/force,
    and the joint's total actuator force. This function never edits the model.
    """
    version_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, ALIGNMENT_VERSION)
    limits_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, SOFTWARE_LIMITS)
    order_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, JOINT_ORDER)
    expected = {ALIGNMENT_VERSION, SOFTWARE_LIMITS, JOINT_ORDER}
    for kind, count in ((mujoco.mjtObj.mjOBJ_NUMERIC, model.nnumeric),
                        (mujoco.mjtObj.mjOBJ_TEXT, model.ntext)):
        for index in range(count):
            name = mujoco.mj_id2name(model, kind, index) or ""
            if (name.startswith("anchor_") or re.match(r"s\d+_", name)) and name not in expected:
                raise ValueError(f"Unknown or obsolete torque metadata: {name}; migrate the complete XML asset")
    if version_id < 0:
        if (limits_id >= 0 or order_id >= 0
                or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, DEFAULT_KEYFRAME) >= 0):
            raise ValueError("Training-aligned torque metadata has no version marker")
        return None

    version = model.numeric(ALIGNMENT_VERSION).data
    if version.shape != (1,) or version[0] != 1:
        raise ValueError("Unsupported anchor_training_aligned version; expected exactly 1")
    if limits_id < 0 or order_id < 0:
        raise ValueError("Training-aligned model is missing named software torque limits")

    text_start = int(model.text_adr[order_id])
    text_end = text_start + int(model.text_size[order_id])
    names = model.text_data[text_start:text_end].rstrip(b"\0").decode("utf-8").split()
    values = model.numeric(SOFTWARE_LIMITS).data.copy()
    sdk_names = tuple(G1SupplementalInfo().body_actuated_joints)
    if len(names) != 29 or len(set(names)) != 29 or set(names) != set(sdk_names):
        raise ValueError("Training-aligned joint order must name each of the 29 G1 body joints once")
    if values.shape != (29,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Training-aligned software torque limits must contain 29 finite positive values")
    if model.nu != 29 or model.njnt != 30:
        raise ValueError("Training-aligned model requires 29 body motors and one free root")
    if model.joint(0).name != "floating_base_joint" or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Training-aligned model requires floating_base_joint as its first joint")
    # The SDK bridge and PD loop consume body joints in tree order. Do not accept
    # an asset whose tree would silently send commands to the wrong motor.
    actual_order = tuple(model.joint(i).name for i in range(1, model.njnt))
    if actual_order != sdk_names or np.any(model.jnt_type[1:] != mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("Training-aligned body joint tree must follow the Unitree SDK order")

    by_name = dict(zip(names, values))
    result = np.empty(model.nu, dtype=float)
    seen = set()
    for actuator_id in range(model.nu):
        actuator = model.actuator(actuator_id)
        if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError(f"Training-aligned actuator {actuator.name} is not a joint motor")
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        joint_name = model.joint(joint_id).name
        if joint_name not in by_name or joint_name in seen:
            raise ValueError(f"Training-aligned actuator {actuator.name} repeats or has unknown joint {joint_name}")
        seen.add(joint_name)
        limit = by_name[joint_name]
        result[actuator_id] = limit
        if (
            not np.array_equal(model.actuator_gear[actuator_id], [1, 0, 0, 0, 0, 0])
            or model.actuator_dyntype[actuator_id] != mujoco.mjtDyn.mjDYN_NONE
            or model.actuator_gaintype[actuator_id] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_gainprm[actuator_id, 0] != 1
            or model.actuator_biastype[actuator_id] != mujoco.mjtBias.mjBIAS_NONE
        ):
            raise ValueError(f"Training-aligned actuator {actuator.name} must be a direct unit-gear torque motor")
        for label, enabled, actual in (
            ("ctrlrange", model.actuator_ctrllimited[actuator_id], model.actuator_ctrlrange[actuator_id]),
            ("forcerange", model.actuator_forcelimited[actuator_id], model.actuator_forcerange[actuator_id]),
            ("joint actuatorfrcrange", model.jnt_actfrclimited[joint_id], model.jnt_actfrcrange[joint_id]),
        ):
            if not enabled or not np.allclose(actual, [-limit, limit], rtol=0, atol=1e-9):
                raise ValueError(f"Training-aligned {joint_name} {label} disagrees with software limit {limit}")
    return result
