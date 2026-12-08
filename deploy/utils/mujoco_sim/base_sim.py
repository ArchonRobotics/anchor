# Inherited from NVIDIA GEAR-SONIC (NVlabs/GR00T-WholeBodyControl).
# Upstream file: gear_sonic/utils/mujoco_sim/base_sim.py
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# Upstream license: Apache-2.0; see LICENSES/Apache-2.0.txt and NOTICE.
# Modified for Anchor; Copyright (c) 2026 Archon Robotics (modifications).
# Archon modifications: Apache-2.0; see LICENSE.

"""MuJoCo simulation environment and loop for the G1 (and H1) humanoid robots.

DefaultEnv owns the MuJoCo model/data, computes PD torques from Unitree SDK
commands, steps physics, and publishes observations back via the SDK bridge.
BaseSimulator wraps DefaultEnv with rate-limiting and viewer/image update loops.
"""

import os
import pathlib
from pathlib import Path
import pickle
import tempfile
from threading import Lock, Thread
import time
from typing import Dict
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from deploy.utils.mujoco_sim.metric_utils import check_contact, check_height
from deploy.utils.mujoco_sim.sim_utils import get_subtree_body_names
from deploy.utils.mujoco_sim.unitree_sdk2py_bridge import ElasticBand, UnitreeSdk2Bridge
from deploy.utils.mujoco_sim.hands import Revo2CommandSubscriber, get_hand_spec
from deploy.utils.mujoco_sim.heads import (
    HEAD_COMMAND_HOST,
    HEAD_COMMAND_PORT,
    HeadCommandSubscriber,
    MujocoGimbalBus,
    get_head_spec,
    resolve_gimbal_config_path,
)
from deploy.utils.mujoco_sim.robot import Robot
from deploy.utils.mujoco_sim.deployment_model import (
    training_aligned_default_keyframe,
    training_aligned_torque_limits,
)

RELEASE_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _set_pelvis_tracking_cam(cam, mj_model) -> None:
    """Frame ``cam`` as a third-person view tracking the robot's pelvis.

    Shared by the onscreen viewer and the offscreen ``scene_view`` recording
    camera so both stay in sync — the eval video matches what the operator sees.
    """
    cam.azimuth = 120
    cam.elevation = -30
    cam.distance = 2.0
    cam.lookat = np.array([0, 0, 0.5])
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mj_model.body("pelvis").id


class DefaultEnv:
    """Base environment class that handles simulation environment setup and step"""

    def __init__(
        self,
        config: Dict[str, any],
        env_name: str = "default",
        camera_configs: Dict[str, any] = {},
        onscreen: bool = False,
        offscreen: bool = False,
        enable_image_publish: bool = False,
    ):
        self.config = config
        self.env_name = env_name
        self.robot = Robot(self.config)
        self.hand_spec = get_hand_spec(self.config.get("HAND", "dex3"))
        self.head_spec = get_head_spec(self.config.get("HEAD", "fixed"))
        self.num_body_dof = self.robot.NUM_JOINTS
        self.num_hand_dof = self.robot.NUM_HAND_JOINTS
        self.num_head_dof = len(self.head_spec.joints)
        self.sim_dt = self.config["SIMULATE_DT"]
        self.obs = None
        self.torques = np.zeros(self.num_body_dof + self.num_hand_dof * 2 + self.num_head_dof)
        self.torque_limit = np.array(self.robot.MOTOR_EFFORT_LIMIT_LIST)
        self.camera_configs = camera_configs

        if not camera_configs and offscreen and enable_image_publish:
            self.camera_configs = {
                "ego_view": {"height": 480, "width": 640, "mjcf_name": "head_camera"},
                # Third-person scene view, used by bvh_zmq_eval to record what the
                # operator watches. A pelvis-tracking camera matching the onscreen
                # viewer's framing; its MjvCamera "params" is filled in below once
                # init_scene() has built mj_model. Rendered portrait (480x640, the
                # exchange of ego_view's 640x480); init_renderers() grows the
                # offscreen framebuffer to fit.
                "scene_view": {"height": 640, "width": 480},
            }

        self.reward_lock = Lock()
        self.unitree_bridge = None
        # Fingers driven over ZMQ (Revo2) rather than by a DDS hand driver (Dex3).
        self.hand_command_subscriber = None
        self.hand_command = np.zeros(self.num_hand_dof * 2)
        # A gimbal head follows the same head_gimbal_command topic the real
        # head bridge does; a fixed head has no joints and stays None.
        self.head_command_subscriber = None
        self.head_command = np.zeros(self.num_head_dof)
        self.head_engaged = True
        # --head-source bridge instead hands the two head motors to a real
        # run_head_bridge over a CAN-frames-on-ZMQ bus; the PD above is then
        # not in the loop at all and the bridge owns the torque. The calibration
        # is resolved *here*, before init_scene: raising once the passive viewer
        # exists orphans its GL thread and the process segfaults in the driver
        # rather than printing why it stopped.
        self.head_bus = None
        self.head_gimbal_config = (
            resolve_gimbal_config_path(self.config.get("HEAD_GIMBAL_CONFIG", ""))
            if self.num_head_dof > 0 and self.config.get("HEAD_SOURCE", "command") == "bridge"
            else None
        )
        self.onscreen = onscreen
        self.sparse_marker_visualizer = None
        self.remote_view = None

        self.init_scene()
        if self.viewer is not None and self.config.get("SHOW_SPARSE_MARKERS", False):
            from deploy.utils.mujoco_sim.sparse_marker_visualizer import (
                SparseMarkerVisualizer,
            )

            self.sparse_marker_visualizer = SparseMarkerVisualizer(
                host=self.config.get("SPARSE_DEBUG_ZMQ_HOST", "localhost"),
                port=int(self.config.get("SPARSE_DEBUG_ZMQ_PORT", 5557)),
            )
            print(
                "[Sparse Markers] Listening for current five-point diagnostics on "
                f"tcp://{self.config.get('SPARSE_DEBUG_ZMQ_HOST', 'localhost')}:"
                f"{self.config.get('SPARSE_DEBUG_ZMQ_PORT', 5557)} (topic: g1_debug)"
            )
        if self.hand_spec.command_source == "zmq" and self.num_hand_dof > 0:
            self.hand_command_subscriber = Revo2CommandSubscriber(
                host=self.config.get("REVO2_ZMQ_HOST", "localhost"),
                port=int(self.config.get("REVO2_ZMQ_PORT", 5558)),
                num_values=self.num_hand_dof * 2,
            )
        if self.head_gimbal_config is not None:
            self.head_bus = self._open_head_bus()
        elif self.head_spec.command_source == "zmq" and self.num_head_dof > 0:
            self.head_command_subscriber = HeadCommandSubscriber(
                host=self.config.get("HEAD_ZMQ_HOST", HEAD_COMMAND_HOST),
                port=int(self.config.get("HEAD_ZMQ_PORT", HEAD_COMMAND_PORT)),
            )
        self.last_reward = 0

        # Build the third-person scene camera now that mj_model exists. Mirrors the
        # onscreen viewer's pelvis-tracking framing (see init_scene) so the recorded
        # eval video matches what the operator sees on screen.
        scene_cfg = self.camera_configs.get("scene_view")
        if scene_cfg is not None and "params" not in scene_cfg:
            scene_cam = mujoco.MjvCamera()
            _set_pelvis_tracking_cam(scene_cam, self.mj_model)
            scene_cfg["params"] = scene_cam

        self.offscreen = offscreen
        if self.offscreen:
            self.init_renderers()
        self.image_dt = self.config.get("IMAGE_DT", 0.033333)
        self.image_publish_process = None

    def start_image_publish_subprocess(self, start_method: str = "spawn", camera_port: int = 5555):
        from deploy.utils.mujoco_sim.image_publish_utils import ImagePublishProcess

        if len(self.camera_configs) == 0:
            print(
                "Warning: No camera configs provided, image publishing subprocess will not be started"
            )
            return
        start_method = self.config.get("MP_START_METHOD", "spawn")
        self.image_publish_process = ImagePublishProcess(
            camera_configs=self.camera_configs,
            image_dt=self.image_dt,
            zmq_port=camera_port,
            start_method=start_method,
            verbose=self.config.get("verbose", False),
        )
        self.image_publish_process.start_process()

    def _get_dof_indices_by_class(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".xml") as f:
            mujoco.mj_saveLastXML(f.name, self.mj_model)
            temp_xml_path = f.name

        try:
            tree = ET.parse(temp_xml_path)
            root = tree.getroot()

            joint_class_map = {}
            for joint_element in root.findall(".//joint[@class]"):
                joint_name = joint_element.get("name")
                joint_class = joint_element.get("class")
                if joint_name and joint_class:
                    joint_id = mujoco.mj_name2id(
                        self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                    )
                    if joint_id != -1:
                        dof_adr = self.mj_model.jnt_dofadr[joint_id]
                        if joint_class not in joint_class_map:
                            joint_class_map[joint_class] = []
                        joint_class_map[joint_class].append(dof_adr)
        finally:
            os.remove(temp_xml_path)

        return joint_class_map

    def _get_default_dof_properties(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".xml") as f:
            mujoco.mj_saveLastXML(f.name, self.mj_model)
            temp_xml_path = f.name

        try:
            tree = ET.parse(temp_xml_path)
            root = tree.getroot()

            default_dof_properties = {}
            for default_element in root.findall(".//default/default[@class]"):
                class_name = default_element.get("class")
                joint_element = default_element.find("joint")
                if class_name and joint_element is not None:
                    properties = {}
                    if "damping" in joint_element.attrib:
                        properties["damping"] = float(joint_element.get("damping"))
                    if "armature" in joint_element.attrib:
                        properties["armature"] = float(joint_element.get("armature"))
                    if "frictionloss" in joint_element.attrib:
                        properties["frictionloss"] = float(joint_element.get("frictionloss"))

                    if properties:
                        default_dof_properties[class_name] = properties
        finally:
            os.remove(temp_xml_path)

        return default_dof_properties

    def init_scene(self):
        """Initialize the default robot scene"""
        xml_path = pathlib.Path(RELEASE_ROOT) / self.config["ROBOT_SCENE"]
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        aligned_limits = training_aligned_torque_limits(self.mj_model)
        self.training_aligned_model = aligned_limits is not None
        self.training_default_keyframe_id = None
        if self.training_aligned_model:
            if self.num_body_dof != 29 or self.num_hand_dof or self.num_head_dof:
                raise ValueError(
                    "Training-aligned G1 scene requires the fixed BrainCo configuration; "
                    "use --mujoco-robot-model brainco with --mujoco-scene"
                )
            if self.robot.USE_SENSOR:
                raise ValueError("Training-aligned G1 scene requires USE_SENSOR=False")
            if not np.isclose(self.sim_dt, self.mj_model.opt.timestep, rtol=0, atol=1e-12):
                raise ValueError(
                    "Training-aligned G1 scene timestep must match SIMULATE_DT; "
                    f"model={self.mj_model.opt.timestep}, runtime={self.sim_dt}. "
                    "Use --sim-frequency 200 for the test113 training model"
                )
            self.torque_limit = aligned_limits
            self.robot.MOTOR_EFFORT_LIMIT_LIST = aligned_limits.tolist()
            self.config["motor_effort_limit_list"] = aligned_limits.tolist()
            self.training_default_keyframe_id = training_aligned_default_keyframe(self.mj_model)
            print("Using training-aligned software torque limits from XML metadata")
        self.mj_data = mujoco.MjData(self.mj_model)
        if self.training_aligned_model:
            self.reset()
        self.mj_model.opt.timestep = self.sim_dt
        self.torso_index = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.root_body = "pelvis"
        self.root_body_id = self.mj_model.body(self.root_body).id

        self.joint_class_map = self._get_dof_indices_by_class()

        self.perform_sysid_search = self.config.get("perform_sysid_search", False)

        # Check for static root link (fixed base)
        self.use_floating_root_link = "floating_base_joint" in [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]
        self.use_constrained_root_link = "constrained_base_joint" in [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]

        # MuJoCo qpos/qvel arrays start with root DOFs before joint DOFs:
        # floating base has 7 qpos (pos + quat) and 6 qvel (lin + ang velocity)
        if self.use_floating_root_link:
            self.qpos_offset = 7
            self.qvel_offset = 6
        else:
            if self.use_constrained_root_link:
                self.qpos_offset = 1
                self.qvel_offset = 1
            else:
                raise ValueError(
                    "No root link found --"
                    "The absolute static root will make the simulation unstable."
                )

        # Enable the elastic band
        self.elastic_band = None
        if self.config["ENABLE_ELASTIC_BAND"] and self.use_floating_root_link:
            self.elastic_band = ElasticBand(
                anchor_height=self.config.get("ELASTIC_BAND_HEIGHT", 1.0)
            )
            print(f"Elastic-band anchor height: {self.elastic_band.point[2]:.3f} m")
            if "g1" in self.config["ROBOT_TYPE"]:
                if self.config["enable_waist"]:
                    self.band_attached_link = self.mj_model.body("pelvis").id
                else:
                    self.band_attached_link = self.mj_model.body("torso_link").id
            elif "h1" in self.config["ROBOT_TYPE"]:
                self.band_attached_link = self.mj_model.body("torso_link").id
            else:
                self.band_attached_link = self.mj_model.body("base_link").id

            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model,
                    self.mj_data,
                    key_callback=self.elastic_band.MujuocoKeyCallback,
                    show_left_ui=False,
                    show_right_ui=False,
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None
        else:
            if self.onscreen:
                self.viewer = mujoco.viewer.launch_passive(
                    self.mj_model, self.mj_data, show_left_ui=False, show_right_ui=False
                )
            else:
                mujoco.mj_forward(self.mj_model, self.mj_data)
                self.viewer = None

        if self.viewer:
            _set_pelvis_tracking_cam(self.viewer.cam, self.mj_model)

        self.body_joint_index = []
        for i in range(self.mj_model.njnt):
            name = self.mj_model.joint(i).name
            if any(
                [
                    part_name in name
                    for part_name in ["hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist"]
                ]
            ):
                self.body_joint_index.append(i)

        # Finger joints are resolved by name rather than by scanning, because a
        # hand's motor slots are not necessarily in joint order -- the BrainCo
        # model interleaves unactuated distal joints between the driven ones, and
        # the Revo2 wire order puts thumb flexion ahead of thumb rotation.
        # NUM_HAND_JOINTS is 0 when the hands are fixed geometry with nothing to
        # drive; anything else has to match the hand, or the slots and the model
        # disagree about which joint a motor moves.
        if self.robot.NUM_HAND_JOINTS not in (0, len(self.hand_spec.slot_joints)):
            raise ValueError(
                f"NUM_HAND_JOINTS is {self.robot.NUM_HAND_JOINTS} but the fitted hand "
                f"has {len(self.hand_spec.slot_joints)} motor slots"
            )
        slots = self.hand_spec.slot_joints[: self.robot.NUM_HAND_JOINTS]
        try:
            self.left_hand_index = [self.mj_model.joint(f"left_{s}").id for s in slots]
            self.right_hand_index = [self.mj_model.joint(f"right_{s}").id for s in slots]
        except KeyError as error:
            raise ValueError(
                f"{self.config['ROBOT_SCENE']} has no such finger joint: {error}. "
                f"It does not appear to be a {self.config.get('HAND', 'dex3')} model."
            ) from error

        assert len(self.body_joint_index) == self.robot.NUM_JOINTS
        assert len(self.left_hand_index) == self.robot.NUM_HAND_JOINTS
        assert len(self.right_hand_index) == self.robot.NUM_HAND_JOINTS

        self.body_joint_index = np.array(self.body_joint_index)
        self.left_hand_index = np.array(self.left_hand_index, dtype=int)
        self.right_hand_index = np.array(self.right_hand_index, dtype=int)

        # Which actuator drives which joint. A model whose joints are all actuated
        # in order (the Dex3 scene) makes this exactly joint_id - 1, but one with
        # unactuated joints (the BrainCo scene's coupled distal phalanges) does
        # not, so the mapping is read off the model instead of assumed.
        joint_to_actuator = np.full(self.mj_model.njnt, -1, dtype=int)
        for actuator in range(self.mj_model.nu):
            if self.mj_model.actuator_trntype[actuator] == mujoco.mjtTrn.mjTRN_JOINT:
                joint_to_actuator[self.mj_model.actuator_trnid[actuator, 0]] = actuator
        self.body_actuator_index = joint_to_actuator[self.body_joint_index]
        self.left_hand_actuator_index = joint_to_actuator[self.left_hand_index]
        self.right_hand_actuator_index = joint_to_actuator[self.right_hand_index]
        try:
            self.head_joint_index = np.array(
                [self.mj_model.joint(name).id for name in self.head_spec.joints], dtype=int
            )
        except KeyError as error:
            raise ValueError(
                f"{self.config['ROBOT_SCENE']} has no such head joint: {error}. "
                f"It does not appear to be a {self.config.get('HEAD', 'fixed')} head model."
            ) from error
        self.head_actuator_index = joint_to_actuator[self.head_joint_index]
        # qpos/qvel addresses rather than joint_id + offset - 1: that shortcut
        # holds only while every joint ahead is single-DoF and in order, which
        # is exactly the assumption the actuator map above refuses to make.
        self.head_qpos_index = self.mj_model.jnt_qposadr[self.head_joint_index]
        self.head_qvel_index = self.mj_model.jnt_dofadr[self.head_joint_index]
        for name, indices in (
            ("body", self.body_actuator_index),
            ("left hand", self.left_hand_actuator_index),
            ("right hand", self.right_hand_actuator_index),
            ("head", self.head_actuator_index),
        ):
            if indices.size and indices.min() < 0:
                raise ValueError(f"{self.config['ROBOT_SCENE']} leaves a {name} joint unactuated")

        assert len(self.torque_limit) == self.mj_model.nu, (
            f"{self.config['ROBOT_SCENE']} has {self.mj_model.nu} actuators but the config "
            f"lists {len(self.torque_limit)} effort limits"
        )
        if self.hand_spec.scene_xml is not None:
            self._relax_body_ctrlrange()
            # A finger limit that stopped matching the model's own ctrlrange would
            # mean the hand's slot order and the model's actuator order have drifted
            # apart -- caught here rather than in a video review.
            finger_actuators = np.concatenate(
                (self.left_hand_actuator_index, self.right_hand_actuator_index)
            )
            assert np.allclose(
                self.torque_limit[finger_actuators],
                self.mj_model.actuator_ctrlrange[finger_actuators, 1],
            ), "finger effort limits do not match the model; check the hand's actuator order"

    def _relax_body_ctrlrange(self) -> None:
        """Let ``torque_limit`` be the single authority on body torque.

        Every actuator is ``ctrllimited``, so MuJoCo clamps ``ctrl`` to the model's
        ``ctrlrange`` on top of our own clip. The hand assets disagree with the
        config about the body -- the BrainCo model caps the ankles and waist roll
        and pitch at 35 N.m where the config the WBC was tuned against allows 50 --
        which would quietly cost the body a third of its ankle authority purely as
        a side effect of changing hands. Widening the model to the config keeps the
        body identical whichever hand is fitted. Fingers are left alone: there the
        model's ceiling is the physical one.
        """
        limit = self.torque_limit[self.body_actuator_index]
        self.mj_model.actuator_ctrlrange[self.body_actuator_index] = np.stack(
            (-limit, limit), axis=-1
        )

    def init_renderers(self):
        self.renderers = {}
        if self.camera_configs:
            # Grow the offscreen framebuffer to the largest configured camera so
            # portrait/oversized cameras (e.g. scene_view 480x640) render — the
            # MJCF default is only 640x480, and mujoco.Renderer errors past it.
            self.mj_model.vis.global_.offheight = max(
                int(self.mj_model.vis.global_.offheight),
                *(c["height"] for c in self.camera_configs.values()),
            )
            self.mj_model.vis.global_.offwidth = max(
                int(self.mj_model.vis.global_.offwidth),
                *(c["width"] for c in self.camera_configs.values()),
            )
        for camera_name, camera_config in self.camera_configs.items():
            renderer = mujoco.Renderer(
                self.mj_model, height=camera_config["height"], width=camera_config["width"]
            )
            self.renderers[camera_name] = renderer

    def compute_body_torques(self) -> np.ndarray:
        # PD control: tau = tau_ff + kp * (q_des - q) + kd * (dq_des - dq)
        body_torques = np.zeros(self.num_body_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_body_motor):
                if self.unitree_bridge.use_sensor:
                    body_torques[i] = (
                        self.unitree_bridge.low_cmd.motor_cmd[i].tau
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kp
                        * (self.unitree_bridge.low_cmd.motor_cmd[i].q - self.mj_data.sensordata[i])
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kd
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].dq
                            - self.mj_data.sensordata[i + self.unitree_bridge.num_body_motor]
                        )
                    )
                else:
                    body_torques[i] = (
                        self.unitree_bridge.low_cmd.motor_cmd[i].tau
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kp
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].q
                            - self.mj_data.qpos[self.body_joint_index[i] + self.qpos_offset - 1]
                        )
                        + self.unitree_bridge.low_cmd.motor_cmd[i].kd
                        * (
                            self.unitree_bridge.low_cmd.motor_cmd[i].dq
                            - self.mj_data.qvel[self.body_joint_index[i] + self.qvel_offset - 1]
                        )
                    )
        return body_torques

    def get_head_pose(self) -> np.ndarray:
        root_pos = self.mj_data.body("torso_link").xpos.copy()
        # Reorder quaternion from MuJoCo [w,x,y,z] to scipy [x,y,z,w]
        root_quat = self.mj_data.body("torso_link").xquat.copy()[[1, 2, 3, 0]]
        head_pos = root_pos + Rotation.from_quat(root_quat).apply(np.array([0.0, 0.0, -0.044]))
        return np.concatenate((head_pos, root_quat))

    def get_root_vel(self) -> np.ndarray:
        return self.mj_data.qvel[:6]

    def poll_hand_command(self) -> None:
        """Refresh the ZMQ finger command, holding the last one when none arrives.

        Holding rather than zeroing matters: the bridge publishes at its own rate,
        so a dry socket means "nothing new", not "open the hand".
        """
        if self.hand_command_subscriber is None:
            return
        command = self.hand_command_subscriber.latest()
        if command is not None:
            # np.clip leaves NaN as NaN; sanitize commands before they can
            # propagate into ctrl and corrupt the MuJoCo state.
            self.hand_command = np.clip(np.nan_to_num(command, nan=0.0), 0.0, 1.0)

    def compute_zmq_hand_torques(self) -> np.ndarray:
        """PD the fingers towards a normalized [0, 1] command from the Revo2 bridge.

        0 is the open pose and 1 the joint's upper limit, the same normalization
        scripts/replay_odom.py replays recorded revo2_state with. Unlike the DDS
        path there are no per-motor gains on the wire, so they come from the config.
        """
        torques = np.zeros(self.num_hand_dof * 2)
        kp = self.robot.HAND_MOTOR_KP
        kd = self.robot.HAND_MOTOR_KD
        for hand, joint_index in enumerate((self.left_hand_index, self.right_hand_index)):
            for slot in range(self.num_hand_dof):
                joint = joint_index[slot]
                target = self.hand_command[hand * self.num_hand_dof + slot] * float(
                    self.mj_model.jnt_range[joint][1]
                )
                position = self.mj_data.qpos[joint + self.qpos_offset - 1]
                velocity = self.mj_data.qvel[joint + self.qvel_offset - 1]
                torques[hand * self.num_hand_dof + slot] = kp * (target - position) - kd * velocity
        return torques

    def compute_hand_torques(self) -> np.ndarray:
        if self.hand_command_subscriber is not None:
            self.poll_hand_command()
            return self.compute_zmq_hand_torques()

        left_hand_torques = np.zeros(self.num_hand_dof)
        right_hand_torques = np.zeros(self.num_hand_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_hand_motor):
                left_hand_torques[i] = (
                    self.unitree_bridge.left_hand_cmd.motor_cmd[i].tau
                    + self.unitree_bridge.left_hand_cmd.motor_cmd[i].kp
                    * (
                        self.unitree_bridge.left_hand_cmd.motor_cmd[i].q
                        - self.mj_data.qpos[self.left_hand_index[i] + self.qpos_offset - 1]
                    )
                    + self.unitree_bridge.left_hand_cmd.motor_cmd[i].kd
                    * (
                        self.unitree_bridge.left_hand_cmd.motor_cmd[i].dq
                        - self.mj_data.qvel[self.left_hand_index[i] + self.qvel_offset - 1]
                    )
                )
                right_hand_torques[i] = (
                    self.unitree_bridge.right_hand_cmd.motor_cmd[i].tau
                    + self.unitree_bridge.right_hand_cmd.motor_cmd[i].kp
                    * (
                        self.unitree_bridge.right_hand_cmd.motor_cmd[i].q
                        - self.mj_data.qpos[self.right_hand_index[i] + self.qpos_offset - 1]
                    )
                    + self.unitree_bridge.right_hand_cmd.motor_cmd[i].kd
                    * (
                        self.unitree_bridge.right_hand_cmd.motor_cmd[i].dq
                        - self.mj_data.qvel[self.right_hand_index[i] + self.qvel_offset - 1]
                    )
                )
        return np.concatenate((left_hand_torques, right_hand_torques))

    def _open_head_bus(self) -> MujocoGimbalBus:
        """Serve the head's CAN bus, built from the robot's own calibration."""
        from deploy.head.gimbal import load_gimbal_config

        return MujocoGimbalBus(
            load_gimbal_config(self.head_gimbal_config),
            axis_names=self.head_spec.axis_names,
            port=int(self.config.get("HEAD_CAN_PORT", 5566)),
        )

    def compute_head_torques(self) -> np.ndarray:
        """PD the gimbal head towards the newest ``head_gimbal_command`` target.

        Holding the last target rather than zeroing matters for the same reason
        it does for the fingers: a dry socket means "nothing new", not "look
        straight ahead". With no publisher at all the target stays the neutral
        zero it started at, which is what keeps an unattended head up instead of
        hanging off its pitch stop.

        ``engage=False`` is honoured by going limp, because that is what the real
        mechanism does when its motors are released -- see HeadGimbal in
        deploy/head/gimbal.py, where a released head comes to rest against a
        hard stop outside its own soft limit.
        """
        if self.num_head_dof == 0:
            return np.zeros(0)
        if self.head_bus is not None:
            # The bridge owns the control law; the mechanism only reports where
            # it is and applies whatever the last MIT frame asked for.
            self.head_bus.update_state(
                self.mj_data.qpos[self.head_qpos_index],
                self.mj_data.qvel[self.head_qvel_index],
            )
            self.head_bus.service()
            return self.head_bus.torques()
        if self.head_command_subscriber is not None:
            command = self.head_command_subscriber.latest()
            if command is not None:
                target, self.head_engaged = command
                # np.clip leaves NaN as NaN, which would reach ctrl and turn the
                # whole MuJoCo state to NaN permanently; unpack_head_command
                # already rejects non-finite targets, but ctrl is not the place
                # to rely on that.
                self.head_command = np.clip(
                    np.nan_to_num(target, nan=0.0),
                    self.mj_model.jnt_range[self.head_joint_index][:, 0],
                    self.mj_model.jnt_range[self.head_joint_index][:, 1],
                )
        if not self.head_engaged:
            return np.zeros(self.num_head_dof)
        position = self.mj_data.qpos[self.head_qpos_index]
        velocity = self.mj_data.qvel[self.head_qvel_index]
        kp = self.config.get("HEAD_MOTOR_KP", 0.0)
        kd = self.config.get("HEAD_MOTOR_KD", 0.0)
        return kp * (self.head_command - position) - kd * velocity

    def compute_body_qpos(self) -> np.ndarray:
        body_qpos = np.zeros(self.num_body_dof)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_body_motor):
                body_qpos[i] = self.unitree_bridge.low_cmd.motor_cmd[i].q
        return body_qpos

    def compute_hand_qpos(self) -> np.ndarray:
        hand_qpos = np.zeros(self.num_hand_dof * 2)
        if self.unitree_bridge is not None and self.unitree_bridge.low_cmd:
            for i in range(self.unitree_bridge.num_hand_motor):
                hand_qpos[i] = self.unitree_bridge.left_hand_cmd.motor_cmd[i].q
                hand_qpos[i + self.num_hand_dof] = self.unitree_bridge.right_hand_cmd.motor_cmd[i].q
        return hand_qpos

    def prepare_obs(self) -> Dict[str, any]:
        obs = {}
        if self.use_floating_root_link:
            obs["floating_base_pose"] = self.mj_data.qpos[:7]
            obs["floating_base_vel"] = self.mj_data.qvel[:6]
            obs["floating_base_acc"] = self.mj_data.qacc[:6]
        else:
            obs["floating_base_pose"] = np.zeros(7)
            obs["floating_base_vel"] = np.zeros(6)
            obs["floating_base_acc"] = np.zeros(6)

        obs["secondary_imu_quat"] = self.mj_data.xquat[self.torso_index]

        pose = np.zeros(13)
        torso_link = self.mj_model.body("torso_link").id
        # mj_objectVelocity returns [ang_vel, lin_vel]; swap to [lin_vel, ang_vel]
        mujoco.mj_objectVelocity(
            self.mj_model, self.mj_data, mujoco.mjtObj.mjOBJ_BODY, torso_link, pose[7:13], 1
        )
        pose[7:10], pose[10:13] = (
            pose[10:13],
            pose[7:10].copy(),
        )
        obs["secondary_imu_vel"] = pose[7:13]

        obs["body_q"] = self.mj_data.qpos[self.body_joint_index + 7 - 1]
        obs["body_dq"] = self.mj_data.qvel[self.body_joint_index + 6 - 1]
        obs["body_ddq"] = self.mj_data.qacc[self.body_joint_index + 6 - 1]
        obs["body_tau_est"] = self.mj_data.actuator_force[self.body_actuator_index]
        if self.num_hand_dof > 0:
            obs["left_hand_q"] = self.mj_data.qpos[self.left_hand_index + self.qpos_offset - 1]
            obs["left_hand_dq"] = self.mj_data.qvel[self.left_hand_index + self.qvel_offset - 1]
            obs["left_hand_ddq"] = self.mj_data.qacc[self.left_hand_index + self.qvel_offset - 1]
            obs["left_hand_tau_est"] = self.mj_data.actuator_force[self.left_hand_actuator_index]
            obs["right_hand_q"] = self.mj_data.qpos[self.right_hand_index + self.qpos_offset - 1]
            obs["right_hand_dq"] = self.mj_data.qvel[self.right_hand_index + self.qvel_offset - 1]
            obs["right_hand_ddq"] = self.mj_data.qacc[self.right_hand_index + self.qvel_offset - 1]
            obs["right_hand_tau_est"] = self.mj_data.actuator_force[self.right_hand_actuator_index]
        obs["time"] = self.mj_data.time
        return obs

    def sim_step(self):
        self.obs = self.prepare_obs()
        self.unitree_bridge.PublishLowState(self.obs)
        if self.unitree_bridge.joystick:
            self.unitree_bridge.PublishWirelessController()
        if self.elastic_band:
            if self.elastic_band.enable and self.use_floating_root_link:
                pose = np.concatenate(
                    [
                        self.mj_data.xpos[self.band_attached_link],
                        self.mj_data.xquat[self.band_attached_link],
                        np.zeros(6),
                    ]
                )
                mujoco.mj_objectVelocity(
                    self.mj_model,
                    self.mj_data,
                    mujoco.mjtObj.mjOBJ_BODY,
                    self.band_attached_link,
                    pose[7:13],
                    0,
                )
                pose[7:10], pose[10:13] = pose[10:13], pose[7:10].copy()
                self.mj_data.xfrc_applied[self.band_attached_link] = self.elastic_band.Advance(pose)
            else:
                self.mj_data.xfrc_applied[self.band_attached_link] = np.zeros(6)
        body_torques = self.compute_body_torques()
        hand_torques = self.compute_hand_torques()
        self.torques[self.body_actuator_index] = body_torques
        if self.num_hand_dof > 0:
            self.torques[self.left_hand_actuator_index] = hand_torques[: self.num_hand_dof]
            self.torques[self.right_hand_actuator_index] = hand_torques[self.num_hand_dof :]
        if self.num_head_dof > 0:
            self.torques[self.head_actuator_index] = self.compute_head_torques()

        self.torques = np.clip(self.torques, -self.torque_limit, self.torque_limit)

        if self.config["FREE_BASE"]:
            # Prepend 6 zeros for the floating-base root DOF actuators
            self.mj_data.ctrl = np.concatenate((np.zeros(6), self.torques))
        else:
            self.mj_data.ctrl = self.torques
        mujoco.mj_step(self.mj_model, self.mj_data)
        # Low root height is valid for floor motions; reset only on an explicit request.

    def apply_perturbation(self, key):
        perturbation_x_body = 0.0
        perturbation_y_body = 0.0
        if key == "up":
            perturbation_x_body = 1.0
        elif key == "down":
            perturbation_x_body = -1.0
        elif key == "left":
            perturbation_y_body = 1.0
        elif key == "right":
            perturbation_y_body = -1.0

        vel_body = np.array([perturbation_x_body, perturbation_y_body, 0.0])
        vel_world = np.zeros(3)
        base_quat = self.mj_data.qpos[3:7]
        mujoco.mju_rotVecQuat(vel_world, vel_body, base_quat)

        self.mj_data.qvel[0] += vel_world[0]
        self.mj_data.qvel[1] += vel_world[1]
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def update_viewer(self):
        if self.remote_view is not None:
            self.remote_view.poll(self.mj_data, self.elastic_band)
        if self.viewer is not None:
            if self.sparse_marker_visualizer is not None:
                self.sparse_marker_visualizer.update(
                    self.viewer, self.mj_data.body("pelvis").xpos.copy()
                )
            self.viewer.sync()

    def close(self):
        if self.remote_view is not None:
            self.remote_view.close()
            self.remote_view = None
        if self.sparse_marker_visualizer is not None:
            self.sparse_marker_visualizer.close()
            self.sparse_marker_visualizer = None
        if self.hand_command_subscriber is not None:
            self.hand_command_subscriber.close()
            self.hand_command_subscriber = None
        if self.head_command_subscriber is not None:
            self.head_command_subscriber.close()
            self.head_command_subscriber = None
        if self.head_bus is not None:
            self.head_bus.close()
            self.head_bus = None

    def update_viewer_camera(self):
        if self.viewer is not None:
            if self.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING:
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            else:
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING

    def update_reward(self):
        with self.reward_lock:
            self.last_reward = 0

    def get_reward(self):
        with self.reward_lock:
            return self.last_reward

    def set_unitree_bridge(self, unitree_bridge):
        self.unitree_bridge = unitree_bridge

    def get_privileged_obs(self):
        return {}

    def update_render_caches(self):
        render_caches = {}
        for camera_name, camera_config in self.camera_configs.items():
            renderer = self.renderers[camera_name]
            if "params" in camera_config:
                renderer.update_scene(self.mj_data, camera=camera_config["params"])
            elif "mjcf_name" in camera_config:
                renderer.update_scene(self.mj_data, camera=camera_config["mjcf_name"])
            else:
                renderer.update_scene(self.mj_data, camera=camera_name)
            render_caches[camera_name + "_image"] = renderer.render()

        if self.image_publish_process is not None:
            self.image_publish_process.update_shared_memory(render_caches)

        return render_caches

    def handle_keyboard_button(self, key):
        if self.elastic_band:
            self.elastic_band.handle_keyboard_button(key)

        if key == "backspace":
            self.reset()
        if key == "v":
            self.update_viewer_camera()
        if key in ["up", "down", "left", "right"]:
            self.apply_perturbation(key)

    def check_self_collision(self):
        robot_bodies = get_subtree_body_names(self.mj_model, self.mj_model.body(self.root_body).id)
        self_collision, contact_bodies = check_contact(
            self.mj_model, self.mj_data, robot_bodies, robot_bodies, return_all_contact_bodies=True
        )
        if self_collision:
            print(f"Warning: Self-collision detected: {contact_bodies}")
        return self_collision

    def reset(self):
        if self.training_aligned_model:
            mujoco.mj_resetDataKeyframe(
                self.mj_model, self.mj_data, self.training_default_keyframe_id
            )
            # Observations and the elastic band read derived body poses before
            # mj_step; refresh them immediately after resetting qpos/qvel.
            mujoco.mj_forward(self.mj_model, self.mj_data)
        else:
            mujoco.mj_resetData(self.mj_model, self.mj_data)


class BaseSimulator:
    """Base simulator class that handles initialization and running of simulations"""

    def __init__(
        self, config: Dict[str, any], env_name: str = "default", redis_client=None, **kwargs
    ):
        self.config = config
        self.env_name = env_name
        self.redis_client = redis_client
        if self.redis_client is not None:
            self.redis_client.set("push_left_hand", "false")
            self.redis_client.set("push_right_hand", "false")
            self.redis_client.set("push_torso", "false")

        # Create rate objects
        self.sim_dt = self.config["SIMULATE_DT"]
        self.reward_dt = self.config.get("REWARD_DT", 0.02)
        self.image_dt = self.config.get("IMAGE_DT", 0.033333)
        self.viewer_dt = self.config.get("VIEWER_DT", 0.02)
        self._running = True

        self.robot = Robot(self.config)

        # Create the environment
        if env_name == "default":
            self.sim_env = DefaultEnv(config, env_name, **kwargs)
        else:
            raise ValueError(
                f"Invalid environment name: {env_name}. "
                f"Only 'default' is supported in this minimal build."
            )

        try:
            if self.config.get("INTERFACE", None):
                ChannelFactoryInitialize(self.config["DOMAIN_ID"], self.config["INTERFACE"])
            else:
                ChannelFactoryInitialize(self.config["DOMAIN_ID"])
        except Exception as e:
            print(f"Note: Channel factory initialization attempt: {e}")

        self.init_unitree_bridge()
        self.sim_env.set_unitree_bridge(self.unitree_bridge)

        self.init_subscriber()
        self.init_publisher()

        self.sim_thread = None

    def start_as_thread(self):
        self.sim_thread = Thread(target=self.start)
        self.sim_thread.start()

    def start_image_publish_subprocess(self, start_method: str = "spawn", camera_port: int = 5555):
        self.sim_env.start_image_publish_subprocess(start_method, camera_port)

    def init_subscriber(self):
        pass

    def init_publisher(self):
        pass

    def init_unitree_bridge(self):
        self.unitree_bridge = UnitreeSdk2Bridge(self.config)
        if self.config["USE_JOYSTICK"]:
            self.unitree_bridge.SetupJoystick(
                device_id=self.config["JOYSTICK_DEVICE"], js_type=self.config["JOYSTICK_TYPE"]
            )

    def start(self):
        """Main simulation loop"""
        sim_cnt = 0
        ts = time.time()
        next_step = time.monotonic()

        try:
            while self._running and (
                (self.sim_env.viewer and self.sim_env.viewer.is_running())
                or (self.sim_env.viewer is None)
            ):
                self.sim_env.sim_step()
                now = time.time()
                if now - ts > 1 / 10.0 and self.redis_client is not None:
                    head_pose = self.sim_env.get_head_pose()
                    self.redis_client.set("head_pos", pickle.dumps(head_pose[:3]))
                    self.redis_client.set("head_quat", pickle.dumps(head_pose[3:]))
                    ts = now

                if sim_cnt % int(self.viewer_dt / self.sim_dt) == 0:
                    self.sim_env.update_viewer()

                if sim_cnt % int(self.reward_dt / self.sim_dt) == 0:
                    self.sim_env.update_reward()

                if sim_cnt % int(self.image_dt / self.sim_dt) == 0:
                    self.sim_env.update_render_caches()

                next_step += self.sim_dt
                now = time.monotonic()
                # Recover short delays without accumulating a burst after a long pause.
                if now - next_step > 4 * self.sim_dt:
                    next_step = now
                sleep_time = next_step - now
                if sleep_time > 0:
                    time.sleep(sleep_time)

                sim_cnt += 1
        except KeyboardInterrupt:
            print("Simulator interrupted by user.")
        finally:
            self.close()

    def __del__(self):
        self.close()

    def reset(self):
        self.sim_env.reset()

    def close(self):
        self._running = False
        try:
            if self.sim_env.image_publish_process is not None:
                self.sim_env.image_publish_process.stop()
            self.sim_env.close()
            if self.sim_env.viewer is not None:
                self.sim_env.viewer.close()
        except Exception as e:
            print(f"Warning during close: {e}")

    def get_privileged_obs(self):
        return self.sim_env.get_privileged_obs()

    def handle_keyboard_button(self, key):
        self.sim_env.handle_keyboard_button(key)
