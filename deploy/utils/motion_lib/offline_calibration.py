# Copyright (c) 2026 Archon Robotics.
# License: Apache-2.0; see LICENSE.
"""Offline SOMA source -> calibrated H-prime; never rescale prepared sparse points."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from deploy.scripts.human_scaled_zmq_replay_pico import _resample_track
from deploy.utils.teleop.sparse_human import H_PRIME_LINK_NAMES, HumanToHPrimeMapper, select_h_prime_vr5
from deploy.utils.teleop.sparse_human_calibration import V6_SCALE_MODE


def scale_config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_scale_config(folder, source):
    path = Path(folder).expanduser().resolve() / "scaler_v6.json"
    config = json.loads(path.read_text())
    if (config.get("config_version") != "v6" or config.get("retarget_version") != "v6"
            or config.get("scale_mode") != V6_SCALE_MODE):
        raise ValueError("Offline scale folder requires a pointwise SOMA v6 calibration")
    if not source or config.get("source_skeleton") != source:
        raise ValueError("Scale folder was calibrated for a different source skeleton/model/shape")
    HumanToHPrimeMapper(config)
    return config


def foot_collision_corners():
    """Read the actual deployment foot boxes in ankle-roll local coordinates."""
    import mujoco
    from deploy.utils.mujoco_sim.remote_view import load_view_model
    model = load_view_model()
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = []
    for side in ("left", "right"):
        body = model.body(f"{side}_ankle_roll_link").id
        ids = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
        if len(ids) != 1 or model.geom_type[ids[0]] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError("Offline grounding requires the deployment ankle's single collision box")
        g = ids[0]
        rotation = Rotation.from_quat(model.geom_quat[g, [1, 2, 3, 0]]).as_matrix()
        corners.append((signs * model.geom_size[g]) @ rotation.T + model.geom_pos[g])
    return np.asarray(corners)


def foot_support_points(position, quaternion, corners):
    feet = [H_PRIME_LINK_NAMES.index(name) for name in ("LeftFoot", "RightFoot")]
    rotation = Rotation.from_quat(quaternion[:, feet][:, :, [1, 2, 3, 0]].reshape(-1, 4))
    rotation = rotation.as_matrix().reshape(-1, 2, 3, 3)
    return position[:, feet, None, :] + np.einsum("nfij,fkj->nfki", rotation, corners)


def preprocess_ground(position, quaternion):
    # The ankle origin is not a contact point: a pitched foot needs a different height.
    corners = foot_collision_corners()
    support = foot_support_points(position, quaternion, corners).reshape(len(position), -1, 3)
    floor = support[:, :, 2].min(axis=1)
    clearance = support[:, :, 2] - floor[:, None]
    step_clearance = np.maximum(clearance[1:], clearance[:-1])
    step_xy = np.diff(support[:, :, :2], axis=0)
    displacement = np.linalg.norm(step_xy, axis=-1)
    eligible = step_clearance <= .01
    # An airborne foot must not pin horizontal motion merely because it moves slowly.
    cost = np.where(eligible, displacement, np.inf)
    no_overlap = ~eligible.any(axis=1)
    cost[no_overlap] = step_clearance[no_overlap]
    pick = np.argmin(cost, axis=1)
    slide = step_xy[np.arange(len(pick)), pick]
    offsets = np.zeros((len(position), 3))
    offsets[:, 2] = -floor
    offsets[1:, :2] = -np.cumsum(slide, axis=0)
    grounded = (position + offsets[:, None]).astype(np.float32)
    grounded_floor = foot_support_points(grounded, quaternion, corners)[..., 2].min(axis=(1, 2))
    if np.max(np.abs(grounded_floor)) > 1e-6:
        raise ValueError("Reference has floating or penetrating support feet after grounding")
    relative_error = np.max(np.abs((grounded-grounded[:, :1])-(position-position[:, :1])))
    if relative_error > 2e-6:
        raise ValueError("Grounding changed the relative body pose")
    info = dict(method="oriented_deployment_foot_collision_boxes", supporting_foot_assumed=True,
                foot_collision_corners_local_m=corners.tolist(), contact_band_m=.01,
                raw_lowest_sole_height_range_m=[float(floor.min()), float(floor.max())],
                vertical_offset_range_m=[float(offsets[:, 2].min()), float(offsets[:, 2].max())],
                final_xy_offset_m=offsets[-1, :2].tolist(),
                max_removed_contact_speed_mps=float(np.linalg.norm(slide, axis=-1).max()*50) if len(slide) else 0.,
                contact_transition_steps=int(no_overlap.sum()),
                both_feet_airborne_frames=int((grounded_floor > 1e-6).sum()),
                max_floor_error_m=float(np.abs(grounded_floor).max()),
                relative_pose_max_change_m=float(relative_error), pelvis_pinned=False)
    return grounded, info


def map_source_motion(position, quaternion, fps, config):
    position, quaternion = np.asarray(position), np.asarray(quaternion)
    if (position.ndim != 3 or position.shape[1:] != (14, 3) or len(position) < 2
            or quaternion.shape != (len(position), 14, 4)
            or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
            or not np.allclose(np.linalg.norm(quaternion, axis=-1), 1., atol=1e-5)
            or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Expected finite full SOMA source [N,14,3], WXYZ rotations and positive FPS")
    mapper = HumanToHPrimeMapper(config)
    hp, hq = [], []
    for p, q in zip(position, quaternion):
        mapped_p, mapped_q = mapper.map_global_pose(dict(zip(H_PRIME_LINK_NAMES, p)),
                                                   dict(zip(H_PRIME_LINK_NAMES, q[:, [1, 2, 3, 0]])))
        hp.append(mapped_p)
        hq.append(mapped_q[:, [3, 0, 1, 2]])
    times = np.arange(len(position), dtype=np.float64) / fps
    hp, hq = _resample_track(np.asarray(hp), np.asarray(hq), times, 50.)
    hp, grounding = preprocess_ground(hp, hq)
    hq /= np.linalg.norm(hq, axis=-1, keepdims=True)
    for i in range(1, len(hq)):
        hq[i, np.sum(hq[i-1] * hq[i], axis=-1) < 0] *= -1
    selected = [select_h_prime_vr5(p, q[:, [1, 2, 3, 0]]) for p, q in zip(hp, hq)]
    return dict(position=np.asarray([x[0] for x in selected]),
                quaternion=np.asarray([x[1] for x in selected]), h_prime_position=hp,
                h_prime_quaternion=hq, fps=np.array(50.)), grounding
